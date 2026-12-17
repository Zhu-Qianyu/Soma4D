#!/usr/bin/env python3
"""8xA100 Distributed Training & Multi-Dataset Evaluation for Pure Version 1 HandD4RT (10,000 Steps)."""

from __future__ import annotations

import argparse
import copy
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

from hand_d4rt.dataset import HandD4RTClipDataset
from hand_d4rt.hand_d4rt import HandD4RT, HandD4RTConfig
from hand_d4rt.losses import compute_hand_d4rt_loss


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    msd = model.state_dict()
    for k, v in ema_model.state_dict().items():
        src = msd[k]
        if v.dtype.is_floating_point:
            v.mul_(decay).add_(src.to(v.dtype), alpha=1.0 - decay)
        else:
            v.copy_(src)


@torch.no_grad()
def evaluate_datasets(
    model: HandD4RT,
    data_root: str | Path,
    datasets: tuple[str, ...] = ("h2o", "hot3d", "arctic", "ace"),
    clips_per_ds: int = 16,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    """Evaluate 2D pixel accuracy, partial/out-of-frame accuracy, camera-space & ref-camera 3D accuracy,
    PA-MPJPE, and static-point fitted camera ATE across in-domain holdout and zero-shot OOD (`ace`)."""
    model.eval()
    results: dict[str, Any] = {}

    eval_keys = (
        "q_2d_px", "mano_2d_px", "off_2d_px",
        "q_cam_mm", "q_ref_mm", "mano_rr_mm",
        "mano_cam_mm", "mano_world_mm", "part_3d_mm",
        "cam_ate_mm", "s_metric", "f_err_pct",
    )

    for ds in datasets:
        if not (Path(data_root) / ds / "index.json").exists():
            continue
        sp = "holdout" if ds in ("h2o", "hot3d", "arctic") else "val"
        try:
            eval_ds = HandD4RTClipDataset(
                data_root=data_root,
                split=sp,
                virtual_size=clips_per_ds,
                datasets_weights={ds: 1.0},
                fov_aug=False,
                seed=777,
            )
        except RuntimeError:
            continue

        agg: dict[str, list[float]] = {}
        pa_list: list[float] = []

        for idx in range(clips_per_ds):
            batch = torch.utils.data.default_collate([eval_ds[idx]])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(
                    video=batch["video"].to(device),
                    aspect_ratio=batch["aspect_ratio"].to(device),
                    ref_cam_idx=0,
                )
                _, m_dict = compute_hand_d4rt_loss(pred, batch, ref_cam_idx=0)

            for k in eval_keys:
                if m_dict[k] > 0.0 or k in ("s_metric", "f_err_pct"):
                    agg.setdefault(k, []).append(m_dict[k])

            hv = batch["hand_valid"][0]  # [T, 2]
            if hv.any():
                jp = pred["mano_xyz_cam"][0].cpu().float()[hv]  # [M, 21, 3]
                jg = batch["J_cam_gt"][0].float()[hv]           # [M, 21, 3]
                p_c = jp - jp.mean(dim=1, keepdim=True)
                g_c = jg - jg.mean(dim=1, keepdim=True)
                cov = torch.einsum("mji,mjk->mik", p_c, g_c) / 21.0
                U, S_v, Vh = torch.linalg.svd(cov)
                det = torch.linalg.det(Vh.transpose(-1, -2) @ U.transpose(-1, -2))
                S_mat = torch.eye(3).unsqueeze(0).repeat(len(jp), 1, 1)
                S_mat[:, 2, 2] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
                R_pa = Vh.transpose(-1, -2) @ S_mat @ U.transpose(-1, -2)
                var_p = (p_c ** 2).sum(dim=(1, 2)) / 21.0
                sc = (S_v[:, 0] + S_v[:, 1] + S_v[:, 2] * S_mat[:, 2, 2]) / var_p.clamp(min=1e-10)
                p_aligned = sc.view(-1, 1, 1) * (p_c @ R_pa.transpose(-1, -2))
                pa_mm = float((p_aligned - g_c).norm(dim=-1).mean().item() * 1000.0)
                pa_list.append(pa_mm)

        res_ds = {k: round(float(np.mean(vs)), 2) for k, vs in agg.items() if vs}
        if pa_list:
            res_ds["PA_mm"] = round(float(np.mean(pa_list)), 2)
        results[ds] = res_ds

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="/global/scratch/users/ghr/zqy/fe2_data")
    parser.add_argument(
        "--d4rt-ckpt",
        type=str,
        default="/global/scratch/users/ghr/zqy/fdhand_v2/third_party/open_d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt32_model.pt",
    )
    parser.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    parser.add_argument("--out-dir", type=str, default="/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp3_v1_10k")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--lr-d4rt", type=float, default=2.0e-5)
    parser.add_argument("--lr-hand", type=float, default=2.5e-4)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-clips", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_distributed()
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[HandD4RT-V1-10k] world_size={world_size} micro_batch={args.micro_batch} accum={args.accum_steps} "
            f"eff_batch={world_size * args.micro_batch * args.accum_steps} steps={args.steps}",
            flush=True,
        )

    cfg = HandD4RTConfig(mano_dir=args.mano_dir, use_grad_ckpt=True)
    raw_model = HandD4RT(cfg)
    d4rt_param_ids = {id(p) for p in raw_model.d4rt.parameters()}
    if Path(args.d4rt_ckpt).exists():
        st = raw_model.load_opend4rt_pretrained(args.d4rt_ckpt)
        if rank == 0:
            n_tot = sum(p.numel() for p in raw_model.parameters()) / 1e6
            n_new = sum(p.numel() for p in raw_model.parameters() if id(p) not in d4rt_param_ids) / 1e6
            print(
                f"[HandD4RT-V1-10k] Loaded Open-D4RT strict=True ({st['loaded_tensors']} tensors, missing={st['missing']}) | "
                f"Total={n_tot:.2f}M params, New HandQuery+MANO={n_new:.2f}M params!",
                flush=True,
            )

    raw_model = raw_model.to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    model: torch.nn.Module = raw_model
    if world_size > 1:
        model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False)

    d4rt_params = [p for p in raw_model.d4rt.parameters() if p.requires_grad]
    hand_params = [p for p in raw_model.parameters() if p.requires_grad and id(p) not in d4rt_param_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": d4rt_params, "lr": args.lr_d4rt},
            {"params": hand_params, "lr": args.lr_hand},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    train_ds = HandD4RTClipDataset(
        data_root=args.data_root,
        split="train",
        virtual_size=max(args.steps * args.micro_batch * args.accum_steps * world_size + 1000, 20000),
        fov_aug=False,
        seed=42 + rank * 1009,
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    data_iter = iter(loader)
    log_path = out_dir / "train_log.jsonl"

    if rank == 0:
        t0 = time.time()
        ev0 = evaluate_datasets(raw_model, args.data_root, clips_per_ds=args.eval_clips, device=device)
        print(f"[Eval step=0 ({time.time()-t0:.1f}s)] {json.dumps(ev0)}", flush=True)
        with open(log_path, "a") as lf:
            lf.write(json.dumps({"step": 0, "type": "eval", "eval": ev0}) + "\n")
    if world_size > 1:
        dist.barrier()

    t_start = time.time()
    running: dict[str, float] = {}
    running_n = 0
    rng_ref = np.random.default_rng(1234 + rank)
    best_score = float("inf")

    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        if step <= args.warmup_steps:
            lr_mult = float(step) / float(max(1, args.warmup_steps))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        ref_cam_idx = 0 if (step % 2 == 1) else int(rng_ref.integers(0, 32))

        step_m: dict[str, float] = {}
        for _ in range(args.accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(
                    video=batch["video"].to(device, non_blocking=True),
                    aspect_ratio=batch["aspect_ratio"].to(device, non_blocking=True),
                    ref_cam_idx=ref_cam_idx,
                    extra_scene_queries={k: v.to(device, non_blocking=True) for k, v in batch["scene_queries"].items()},
                )
                loss, m_dict = compute_hand_d4rt_loss(pred, batch, ref_cam_idx=ref_cam_idx)
                scaled_loss = loss / float(args.accum_steps)

            scaled_loss.backward()
            step_m = m_dict

        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.5).item())
        optimizer.step()
        update_ema(ema_model, raw_model, decay=args.ema_decay)

        for k, v in step_m.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            avg = {k: round(v / running_n, 4) for k, v in running.items()}
            sec_it = (time.time() - t_start) / max(1, step)
            print(
                f"[step {step:5d}/{args.steps}] {sec_it:.2f}s/it | "
                f"loss={avg['loss']:.3f} (Q={avg['L_q']:.2f} M={avg['L_mano']:.2f} C={avg['L_cam']:.2f}) | "
                f"2D(q/m/off)={avg['q_2d_px']:.1f}/{avg['mano_2d_px']:.1f}/{avg['off_2d_px']:.1f}px | "
                f"3D_cam={avg['mano_cam_mm']:.1f}mm part3D={avg['part_3d_mm']:.1f}mm "
                f"3D_ref={avg['mano_world_mm']:.1f}mm RR={avg['mano_rr_mm']:.1f}mm | "
                f"cam_ATE={avg['cam_ate_mm']:.1f}mm s={avg['s_metric']:.2f} f_err={avg['f_err_pct']:.1f}% gn={gnorm:.1f}",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(json.dumps({"step": step, "type": "train", "sec_per_step": round(sec_it, 3), **avg}) + "\n")
            running.clear()
            running_n = 0

        if step % args.eval_every == 0 or step in (200, 2000) or step == args.steps:
            if rank == 0:
                t_ev = time.time()
                ev_ema = evaluate_datasets(ema_model, args.data_root, clips_per_ds=args.eval_clips, device=device)
                ev_raw = evaluate_datasets(raw_model, args.data_root, clips_per_ds=args.eval_clips, device=device)
                print(
                    f"\n>>> [Eval @ step={step} ({time.time()-t_ev:.1f}s)] <<<\n"
                    f"EMA: {json.dumps(ev_ema)}\n"
                    f"RAW: {json.dumps(ev_raw)}\n",
                    flush=True,
                )
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"step": step, "type": "eval", "ema": ev_ema, "raw": ev_raw}) + "\n")

                payload = {
                    "step": step,
                    "model": raw_model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "cfg": cfg.__dict__,
                }
                torch.save(payload, out_dir / "ckpt_latest.pt")
                if step in (2000, 5000, 10000):
                    torch.save(payload, out_dir / f"ckpt_step{step:05d}.pt")

                holdout_w = [ev_ema[d]["mano_world_mm"] for d in ("h2o", "hot3d", "arctic") if d in ev_ema and "mano_world_mm" in ev_ema[d]]
                if holdout_w:
                    sc_now = float(np.mean(holdout_w))
                    if sc_now < best_score:
                        best_score = sc_now
                        torch.save(payload, out_dir / "ckpt_best.pt")
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
