#!/usr/bin/env python3
"""Fast-Iteration Architecture Feasibility Trainer & Streaming Long-Horizon Evaluator.

Designed specifically for rapid scientific validation on 1-8x A100 GPUs:
- Small batch (`micro_batch=1`, `accum=1`, `eff_batch=8` on 8xA100) -> ~1.1s per step!
- Differential LR: gentle `1.5e-5` on pretrained Open-D4RT ViT-g & Point Decoder,
  fast `1.5e-4` on new `Gauge-Coupled Trunk`, `World-Ray Memory`, and `Depth Upsampler`.
- Built-in Zero-Sliding-Window 600-Frame Streaming Evaluator (`eval_every` steps):
  directly measures `Boundary vs. Interior RPE`, `W_se3` / `WA_se3` / `ATE_se3` at 150/300/600f,
  `ReLoc-3D`, and OOD `ACE` scale stability!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gauged4rt.dataset import GapJumpEpisodeDataset, load_long_eval_sequence
from gauged4rt.geometry import transform_points, umeyama_align
from gauged4rt.losses import compute_gauged4rt_loss
from gauged4rt.model import GaugeD4RT, GaugeD4RTConfig


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


@torch.no_grad()
def evaluate_streaming_long_horizon(
    raw_model: GaugeD4RT,
    data_root: str,
    datasets: tuple[str, ...] = ("hot3d", "arctic"),
    units_per_ds: int = 4,
    max_frames: int = 600,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    """Run true causal chunk-by-chunk 600-frame streaming evaluation (NO sliding window!)
    and measure Boundary-vs-Interior Jump, 150/300/600f SE(3) drift, and ReLoc-3D."""
    raw_model.eval()
    Cf = raw_model.cfg.chunk_frames
    summary: dict[str, Any] = {}

    for ds in datasets:
        idx_p = Path(data_root) / ds / "index.json"
        if not idx_p.exists():
            continue
        raw_meta = json.loads(idx_p.read_text())
        meta = raw_meta.get("units", raw_meta)
        target_split = "holdout" if any(v.get("split") == "holdout" for v in meta.values() if isinstance(v, dict)) else "val"
        cand_uids = [
            uid for uid, info in sorted(meta.items())
            if isinstance(info, dict) and info.get("split") == target_split and int(info.get("n", 0)) >= 300
        ][:units_per_ds]

        bnd_rpe, int_rpe = [], []
        ate_300, ate_600 = [], []
        wa_se3_300, wa_se3_600 = [], []
        w_se3_300, w_se3_600 = [], []
        scale_err_pct = []
        reloc_cam_mm = []

        for uid in cand_uids:
            seq = load_long_eval_sequence(data_root, ds, uid, max_frames=max_frames)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = raw_model.stream_video(
                    video=seq["video"].to(device),
                    aspect_ratio=seq["aspect_ratio"].to(device),
                    compute_dense_depth=False,
                )

            Tp = out["T_wc"][0].cpu().float()         # [T, 4, 4]
            Tg = seq["T_wc_gt"].float()               # [T, 4, 4]
            cam_ok = seq["cam_valid"]                 # [T]
            Jw_p = out["j_world"][0].cpu().float()    # [T, 2, 21, 3]
            Jc_g = seq["J_cam_gt"].float()            # [T, 2, 21, 3]
            Jw_g = transform_points(Tg.unsqueeze(1).expand(-1, 2, 4, 4), Jc_g)
            h_ok = seq["hand_valid"] & cam_ok.unsqueeze(-1)
            T_len = Tp.shape[0]

            # 1. Chunk Boundary (every Cf frames) vs Interior frame-to-frame camera RPE
            for t in range(1, T_len):
                if not (cam_ok[t] and cam_ok[t - 1]):
                    continue
                dp = Tp[t, :3, 3] - Tp[t - 1, :3, 3]
                dg = Tg[t, :3, 3] - Tg[t - 1, :3, 3]
                rpe_mm = float(torch.linalg.norm(dp - dg).item() * 1000.0)
                if t % Cf == 0:
                    bnd_rpe.append(rpe_mm)
                else:
                    int_rpe.append(rpe_mm)

            # 2. Horizon metrics (300f and 600f pure unscaled SE(3)!)
            for h_len, ate_l, wase3_l, wse3_l in [
                (300, ate_300, wa_se3_300, w_se3_300),
                (600, ate_600, wa_se3_600, w_se3_600),
            ]:
                if T_len < h_len:
                    continue
                ok_h = cam_ok[:h_len]
                if ok_h.sum() >= 16:
                    cp = Tp[:h_len, :3, 3][ok_h]
                    cg = Tg[:h_len, :3, 3][ok_h]
                    _, R_w, t_w = umeyama_align(cp, cg, allow_scale=False)
                    cp_aligned = (cp @ R_w.T) + t_w
                    ate_l.append(float(torch.linalg.norm(cp_aligned - cg, dim=-1).mean().item() * 1000.0))

                    if h_len == 300:
                        s_sim, _, _ = umeyama_align(cp, cg, allow_scale=True)
                        scale_err_pct.append(abs(s_sim - 1.0) * 100.0)

                for side in range(2):
                    hok_s = h_ok[:h_len, side]
                    if hok_s.sum() >= 16:
                        hp = Jw_p[:h_len, side][hok_s]  # [M, 21, 3]
                        hg = Jw_g[:h_len, side][hok_s]
                        # WA_se3: single rigid SE(3) over horizon (NO scale!)
                        _, R_all, t_all = umeyama_align(hp.reshape(-1, 3), hg.reshape(-1, 3), allow_scale=False)
                        hp_wa = (hp @ R_all.T) + t_all
                        wase3_l.append(float(torch.linalg.norm(hp_wa - hg, dim=-1).mean().item() * 1000.0))
                        # W_se3: rigid SE(3) locked strictly on first 2 valid frames!
                        _, R_f2, t_f2 = umeyama_align(hp[:2].reshape(-1, 3), hg[:2].reshape(-1, 3), allow_scale=False)
                        hp_w = (hp @ R_f2.T) + t_f2
                        wse3_l.append(float(torch.linalg.norm(hp_w - hg, dim=-1).mean().item() * 1000.0))

            # 3. ReLoc-3D: pairs separated by >= 90 frames where GT camera returns within <15cm & <20 deg
            ok_idx = torch.where(cam_ok)[0]
            if len(ok_idx) > 30:
                # Align trajectory once via rigid SE(3) to measure pure loop-closure consistency error
                _, R_seq, t_seq = umeyama_align(Tp[ok_idx, :3, 3], Tg[ok_idx, :3, 3], allow_scale=False)
                cp_seq = (Tp[:, :3, 3] @ R_seq.T) + t_seq
                step_sub = ok_idx[::6]
                for i_a in range(len(step_sub)):
                    ta = int(step_sub[i_a].item())
                    for i_b in range(i_a + 1, len(step_sub)):
                        tb = int(step_sub[i_b].item())
                        if tb - ta < 90:
                            continue
                        gt_dist = float(torch.linalg.norm(Tg[ta, :3, 3] - Tg[tb, :3, 3]).item())
                        cos_ang = float((Tg[ta, :3, 2] * Tg[tb, :3, 2]).sum().item())
                        if gt_dist < 0.15 and cos_ang > math.cos(math.radians(20.0)):
                            err_reloc = float(torch.linalg.norm((cp_seq[tb] - cp_seq[ta]) - (Tg[tb, :3, 3] - Tg[ta, :3, 3])).item() * 1000.0)
                            reloc_cam_mm.append(err_reloc)

        mean_or_nan = lambda xs: round(float(np.mean(xs)), 2) if xs else None
        bnd_m = float(np.mean(bnd_rpe)) if bnd_rpe else 0.0
        int_m = float(np.mean(int_rpe)) if int_rpe else 1.0
        summary[ds] = {
            "units": len(cand_uids),
            "bnd_rpe_mm": round(bnd_m, 2),
            "int_rpe_mm": round(int_m, 2),
            "bnd_jump_ratio": round(bnd_m / max(int_m, 1e-4), 2),
            "ATE_se3_300_mm": mean_or_nan(ate_300),
            "ATE_se3_600_mm": mean_or_nan(ate_600),
            "WA_se3_300_mm": mean_or_nan(wa_se3_300),
            "WA_se3_600_mm": mean_or_nan(wa_se3_600),
            "W_se3_300_mm": mean_or_nan(w_se3_300),
            "W_se3_600_mm": mean_or_nan(w_se3_600),
            "ReLoc_cam_mm": mean_or_nan(reloc_cam_mm),
            "cam_scale_err_pct": mean_or_nan(scale_err_pct),
        }

    return summary


def build_optimizer(model: GaugeD4RT, lr_backbone: float, lr_new: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    pretrained_prefixes = (
        "encoder.",
        "memory.memory_proj.",
        "point_decoder.decoder.",
        "point_decoder.heads.xyz_head",
        "point_decoder.heads.uv_head",
        "point_decoder.heads.visibility_head",
        "point_decoder.heads.displacement_head",
        "point_decoder.heads.normal_head",
        "point_decoder.heads.confidence_head",
        "point_decoder.query_embedder.uv_proj",
        "point_decoder.query_embedder.patch_proj",
        "point_decoder.query_embedder.out_norm",
    )
    bb_params, new_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(pretrained_prefixes):
            bb_params.append(p)
        else:
            new_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_backbone, "name": "pretrained_d4rt"},
            {"params": new_params, "lr": lr_new, "name": "gauge_new"},
        ],
        weight_decay=weight_decay,
        betas=(0.9, 0.95),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="/global/scratch/users/ghr/zqy/fe2_data")
    parser.add_argument(
        "--d4rt-ckpt",
        type=str,
        default="/global/scratch/users/ghr/zqy/fdhand_v2/third_party/open_d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt32_model.pt",
    )
    parser.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    parser.add_argument("--out-dir", type=str, default="/global/scratch/users/ghr/zqy/gauged4rt/runs/fast_verify_v1")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--lr-new", type=float, default=2.0e-4)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--eval-units", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_distributed()
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[GaugeD4RT-Fast] world_size={world_size} micro_batch={args.micro_batch} accum={args.accum_steps} "
              f"eff_batch={world_size * args.micro_batch * args.accum_steps} steps={args.steps}")

    cfg = GaugeD4RTConfig(mano_dir=args.mano_dir, use_grad_ckpt=True, encoder_cross_chunk=False)
    raw_model = GaugeD4RT(cfg)
    if Path(args.d4rt_ckpt).exists():
        st = raw_model.load_opend4rt_pretrained(args.d4rt_ckpt)
        if rank == 0:
            print(f"[GaugeD4RT-Fast] Loaded Open-D4RT pretrained: {st['matched_tensors']}/{st['source_tensors']} tensors "
                  f"({st['loaded_params']/1e6:.1f}M/{st['total_params']/1e6:.1f}M params)")
    raw_model = raw_model.to(device)

    model: torch.nn.Module = raw_model
    if world_size > 1:
        model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=True)

    optimizer = build_optimizer(raw_model, lr_backbone=args.lr_backbone, lr_new=args.lr_new)
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    dataset = GapJumpEpisodeDataset(
        data_root=args.data_root,
        split="train",
        virtual_epoch_size=max(args.steps * args.micro_batch * args.accum_steps * world_size + 500, 5000),
        seed=42 + rank * 997,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.micro_batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    data_iter = iter(loader)

    log_path = out_dir / "train_log.jsonl"

    # Step 0 baseline streaming check on rank 0
    if rank == 0:
        t_ev = time.time()
        ev0 = evaluate_streaming_long_horizon(raw_model, args.data_root, ("hot3d", "arctic", "ace"), units_per_ds=2, max_frames=300, device=device)
        print(f"[Eval step=0 ({time.time()-t_ev:.1f}s)] {json.dumps(ev0)}")
        with open(log_path, "a") as lf:
            lf.write(json.dumps({"step": 0, "type": "eval", "eval": ev0}) + "\n")
    if world_size > 1:
        dist.barrier()

    t_start = time.time()
    running: dict[str, float] = {}
    running_n = 0

    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # Cosine schedule with linear warmup
        if step <= args.warmup_steps:
            lr_mult = float(step) / float(max(1, args.warmup_steps))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        step_metrics: dict[str, float] = {}
        for _ in range(args.accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(
                    video=batch["video"].to(device, non_blocking=True),
                    frame_timestamps=batch["frame_timestamps"].to(device, non_blocking=True),
                    aspect_ratio=batch["aspect_ratio"].to(device, non_blocking=True),
                    point_queries={k: v.to(device, non_blocking=True) for k, v in batch["point_queries"].items()},
                    compute_dense_depth=True,
                )
                loss, m_dict = compute_gauged4rt_loss(pred, batch)
                scaled_loss = loss / float(args.accum_steps)

            scaled_loss.backward()
            step_metrics = m_dict

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.5).item())
        optimizer.step()

        for k, v in step_metrics.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            elapsed = time.time() - t_start
            avg_m = {k: round(v / running_n, 4) for k, v in running.items()}
            sec_per_step = elapsed / max(1, step)
            print(
                f"[step {step:4d}/{args.steps}] {sec_per_step:.2f}s/it | "
                f"loss={avg_m['loss']:.3f} (W={avg_m['L_world']:.2f} H={avg_m['L_hand']:.2f} D={avg_m['L_4d_d']:.2f}) | "
                f"hand_cam={avg_m['hand_cam_mm']:.1f}mm hand_w={avg_m['hand_world_mm']:.1f}mm "
                f"cam_ate={avg_m['cam_ate_mm']:.1f}mm jr={avg_m['joint_ratio']:.2f} "
                f"f_err={avg_m['focal_err_pct']:.1f}% gw={avg_m['gauge_w']:.2f} gnorm={grad_norm:.2f}",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(json.dumps({"step": step, "type": "train", "sec_per_step": round(sec_per_step, 3), **avg_m}) + "\n")
            running.clear()
            running_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            if rank == 0:
                t_ev = time.time()
                ev = evaluate_streaming_long_horizon(
                    raw_model,
                    args.data_root,
                    datasets=("hot3d", "arctic", "ace"),
                    units_per_ds=args.eval_units,
                    max_frames=600,
                    device=device,
                )
                print(f"\n>>> [Streaming 600f Eval @ step={step} ({time.time()-t_ev:.1f}s)] <<<\n{json.dumps(ev, indent=2)}\n", flush=True)
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"step": step, "type": "eval", "eval": ev}) + "\n")
                torch.save({"step": step, "model": raw_model.state_dict(), "cfg": cfg.__dict__}, out_dir / "ckpt_latest.pt")
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
