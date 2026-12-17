#!/usr/bin/env python3
"""Train Block-Causal KV-Cacheable HandD4RT with Multi-Minute Recurring Static-Point Anchoring."""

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
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_streaming_long_anchor import compute_long_horizon_metrics, load_long_holdout_sequences
from hand_d4rt.dataset_streaming import HandD4RTStreamingAnchorDataset
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.losses_ucpe import _masked_smooth_l1, compute_hand_d4rt_ucpe_loss
from hand_d4rt.streaming_anchor import CausalStreamingHandD4RT, PersistentStaticAnchorStream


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


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.996) -> None:
    with torch.no_grad():
        src = model.module if isinstance(model, DDP) else model
        for p_ema, p_src in zip(ema_model.parameters(), src.parameters()):
            p_ema.data.mul_(decay).add_(p_src.data.detach().to(p_ema.device), alpha=1.0 - decay)


def swap_weights_cpu_gpu_(gpu_model: torch.nn.Module, cpu_model: torch.nn.Module) -> None:
    with torch.no_grad():
        for p_g, p_c in zip(gpu_model.parameters(), cpu_model.parameters()):
            tmp = p_g.data.detach().cpu().clone()
            p_g.data.copy_(p_c.data.to(p_g.device))
            p_c.data.copy_(tmp)


def compute_causal_streaming_loss(
    pred: dict[str, Any],
    batch: dict[str, Any],
    ref_cam_idx: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    base_loss, metrics = compute_hand_d4rt_ucpe_loss(pred, batch, ref_cam_idx=ref_cam_idx, raw_gauge_weight=0.0)
    device = pred["T_wc"].device

    cam_T_raw = batch["cam_T_raw"].to(device).float()
    cam_valid = batch["cam_valid"].to(device)
    B, T = cam_valid.shape

    # 1. Short-Horizon Causal Predecessor (`t -> t_prev = max(0, t-2)`) Static Odometry Loss
    t_prev = pred["t_prev_idx"]  # [B, T]
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T)
    T_prev_gt = cam_T_raw[b_idx, t_prev]  # [B, T, 4, 4]
    R_p_inv = T_prev_gt[..., :3, :3].transpose(-1, -2)
    t_p_inv = -(R_p_inv @ T_prev_gt[..., :3, 3].unsqueeze(-1)).squeeze(-1)
    T_p_inv = torch.zeros_like(T_prev_gt)
    T_p_inv[..., :3, :3] = R_p_inv
    T_p_inv[..., :3, 3] = t_p_inv
    T_p_inv[..., 3, 3] = 1.0

    T_prev_from_t_gt = T_p_inv @ cam_T_raw
    prev_pair_valid = cam_valid & cam_valid[b_idx, t_prev]

    T_prev_pred = pred["T_prev_c"].float()
    loss_prev_t = _masked_smooth_l1(T_prev_pred[..., :3, 3], T_prev_from_t_gt[..., :3, 3], prev_pair_valid, beta=0.02)
    loss_prev_R = _masked_smooth_l1(T_prev_pred[..., :3, :3], T_prev_from_t_gt[..., :3, :3], prev_pair_valid, beta=0.02)

    P_self = pred["static_pts_self"]
    P_prev = pred["static_pts_prev"]
    w_prev = pred["static_weights_prev"] * prev_pair_valid.unsqueeze(-1).float()
    P_self_in_prev_gt = (P_self @ T_prev_from_t_gt[:, :, :3, :3].transpose(-1, -2)) + T_prev_from_t_gt[:, :, :3, 3].unsqueeze(2)
    rig_prev = F.smooth_l1_loss(P_self_in_prev_gt, P_prev, reduction="none", beta=0.03).mean(dim=-1)
    loss_prev_rig = (rig_prev * w_prev).sum() / w_prev.sum().clamp(min=1.0)

    # 2. Self-Calibrated Long-Horizon Anchor Confidence Loss (teaches D4RT when a recurring anchor is reliable!)
    T_ref = cam_T_raw[:, ref_cam_idx]
    R_r_inv = T_ref[:, :3, :3].transpose(-1, -2)
    t_r_inv = -(R_r_inv @ T_ref[:, :3, 3].unsqueeze(-1)).squeeze(-1)
    T_r_inv = torch.zeros_like(T_ref)
    T_r_inv[:, :3, :3], T_r_inv[:, :3, 3], T_r_inv[:, 3, 3] = R_r_inv, t_r_inv, 1.0
    T_ref_from_t_gt = T_r_inv.unsqueeze(1) @ cam_T_raw
    ref_valid = (cam_valid & cam_valid[:, ref_cam_idx : ref_cam_idx + 1]).unsqueeze(-1).float()

    P_ref = pred["static_pts_ref"]
    P_self_in_ref_gt = (P_self @ T_ref_from_t_gt[:, :, :3, :3].transpose(-1, -2)) + T_ref_from_t_gt[:, :, :3, 3].unsqueeze(2)
    err_m = (P_self_in_ref_gt - P_ref).detach().norm(dim=-1)  # [B, T, Ng] meters
    target_conf = torch.exp(-err_m / 0.06).clamp(0.0, 1.0)
    bce_conf = F.binary_cross_entropy_with_logits(pred["static_conf_ref_logits"].float(), target_conf, reduction="none")
    loss_anc_conf = (bce_conf * ref_valid).sum() / ref_valid.sum().clamp(min=1.0)

    L_stream_extra = 2.0 * loss_prev_t + 1.5 * loss_prev_R + 1.5 * loss_prev_rig + 0.35 * loss_anc_conf
    total = base_loss + L_stream_extra

    with torch.no_grad():
        prev_ate_mm = 0.0
        if prev_pair_valid.any():
            prev_ate_mm = float(((T_prev_pred[..., :3, 3] - T_prev_from_t_gt[..., :3, 3]).norm(dim=-1) * 1000.0)[prev_pair_valid].mean().item())
    metrics["loss"] = float(total.item())
    metrics["prev_ate_mm"] = prev_ate_mm
    metrics["L_anc_conf"] = float(loss_anc_conf.item())
    return total, metrics


@torch.no_grad()
def evaluate_long_streaming_kv(
    model: CausalStreamingHandD4RT,
    long_seqs_cache: dict[str, list[dict[str, Any]]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    res: dict[str, Any] = {}
    for ds_name, seqs in long_seqs_cache.items():
        if not seqs:
            continue
        no_list, an_list = [], []
        for seq in seqs:
            r_no = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=False, device=device)
            m_no = compute_long_horizon_metrics(r_no.run_sequence(seq["video"], aspect_ratio=seq["aspect"]), seq)
            r_an = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=True, device=device)
            m_an = compute_long_horizon_metrics(r_an.run_sequence(seq["video"], aspect_ratio=seq["aspect"]), seq)
            no_list.append(m_no)
            an_list.append(m_an)
        keys = ["ate_all_mm", "ate_late_mm", "mano_cam_mm", "mano_world_all_mm", "mano_world_late_mm", "fps"]
        res[ds_name] = {
            "kv_no_anchor": {k: round(float(np.mean([x[k] for x in no_list])), 2) for k in keys},
            "kv_static_anchor": {k: round(float(np.mean([x[k] for x in an_list])), 2) for k in keys},
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="/global/scratch/users/ghr/zqy/fe2_data")
    parser.add_argument("--init-ckpt", type=str, default="/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp3_v1_10k/ckpt_step10000.pt")
    parser.add_argument(
        "--d4rt-ckpt",
        type=str,
        default="/global/scratch/users/ghr/zqy/fdhand_v2/third_party/open_d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt32_model.pt",
    )
    parser.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    parser.add_argument("--out-dir", type=str, default="/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp5_causal_stream_anchor")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--lr-d4rt", type=float, default=1.5e-5)
    parser.add_argument("--lr-hand", type=float, default=1.5e-4)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--eval-frames", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--skip-step0-eval", action="store_true")
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_distributed()
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[HandD4RT-CausalStream] world_size={world_size} micro={args.micro_batch} accum={args.accum_steps} "
            f"eff_batch={world_size * args.micro_batch * args.accum_steps} steps={args.steps}",
            flush=True,
        )

    cfg = HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=True)
    raw_model = CausalStreamingHandD4RT(cfg, num_anchor_tubelets=6)
    d4rt_ids = {id(p) for p in raw_model.d4rt.parameters()}

    if Path(args.init_ckpt).exists():
        payload = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd = payload.get("ema", payload.get("model", payload))
        clean_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items() if torch.is_tensor(v)}
        missing, unexpected = raw_model.load_state_dict(clean_sd, strict=False)
        if rank == 0:
            print(f"[HandD4RT-CausalStream] Warm-started from {args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    elif Path(args.d4rt_ckpt).exists():
        raw_model.load_opend4rt_pretrained(args.d4rt_ckpt)

    # Freeze intra-tubelet spatial-only layers (patch_embed + 20 even encoder blocks, which have zero cross-time attention
    # and were already fine-tuned for 10k steps in exp3_v1_10k), keeping all 20 odd spatiotemporal causal blocks,
    # memory_proj, 8 decoder blocks, query_embedder, heads, UCPE, and MANO 100% trainable (~610M params, ~15.5 GB VRAM on 24GB A5000!).
    raw_model.d4rt.encoder.patch_embed.requires_grad_(False)
    for blk_idx, blk in enumerate(raw_model.d4rt.encoder.blocks):
        if blk_idx % 2 == 0:
            blk.requires_grad_(False)

    ema_model = copy.deepcopy(raw_model).cpu().eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    raw_model = raw_model.to(device)
    model: torch.nn.Module = raw_model
    if world_size > 1:
        model = DDP(
            raw_model,
            device_ids=[local_rank],
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )

    d4rt_params = [p for p in raw_model.d4rt.parameters() if p.requires_grad]
    hand_params = [p for p in raw_model.parameters() if p.requires_grad and id(p) not in d4rt_ids]
    optimizer = torch.optim.AdamW(
        [{"params": d4rt_params, "lr": args.lr_d4rt}, {"params": hand_params, "lr": args.lr_hand}],
        weight_decay=0.01,
        betas=(0.9, 0.95),
        foreach=False,
    )
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    train_ds = HandD4RTStreamingAnchorDataset(
        data_root=args.data_root,
        split="train",
        num_anchor_tubelets=6,
        virtual_size=max(args.steps * args.micro_batch * args.accum_steps * world_size + 500, 10000),
        optical_aug=True,
        seed=101 + rank * 1009,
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

    long_eval_cache: dict[str, list[dict[str, Any]]] = {}
    if rank == 0:
        for ds_n in ("h2o", "arctic", "hot3d"):
            if (Path(args.data_root) / ds_n / "index.json").exists():
                long_eval_cache[ds_n] = load_long_holdout_sequences(Path(args.data_root), ds_n, max_seqs=1, max_frames=args.eval_frames)
        if not args.skip_step0_eval:
            t0 = time.time()
            ev0 = evaluate_long_streaming_kv(raw_model, long_eval_cache, device=device)
            torch.cuda.empty_cache()
            print(f"[KV-Stream Eval step=0 ({time.time() - t0:.1f}s)] {json.dumps(ev0)}", flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps({"step": 0, "type": "eval_kv_stream", "raw": ev0}) + "\n")
    if world_size > 1:
        dist.barrier()

    best_score = float("inf")
    t_loop = time.time()

    for step in range(1, args.steps + 1):
        model.train()
        if step <= args.warmup_steps:
            lr_mult = step / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        optimizer.zero_grad(set_to_none=True)
        step_metrics: dict[str, float] = {}

        for acc_i in range(args.accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            # Pick one of the 6 historical anchor slots `{0, 2, 4, 6, 8, 10}` as the long-horizon reference camera!
            ref_cam = int(2 * ((step * 7 + acc_i * 3) % 6))
            sync_ctx = model.no_sync() if (isinstance(model, DDP) and acc_i < args.accum_steps - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    # Filter extra_scene_queries to strictly causal (`idx_src <= idx_cam` or anchor slot < 12)
                    sq_in = {k: v.to(device, non_blocking=True) for k, v in batch["scene_queries"].items()}
                    pred = model(
                        video=batch["video"].to(device, non_blocking=True),
                        aspect_ratio=batch["aspect_ratio"].to(device, non_blocking=True),
                        ref_cam_idx=ref_cam,
                        known_cam_params=None,
                        extra_scene_queries=sq_in,
                    )
                    loss, m_dict = compute_causal_streaming_loss(pred, batch, ref_cam_idx=ref_cam)
                    loss_scaled = loss / args.accum_steps
                loss_scaled.backward()

            for k, v in m_dict.items():
                step_metrics[k] = step_metrics.get(k, 0.0) + v / args.accum_steps

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        update_ema(ema_model, model, decay=args.ema_decay)

        if rank == 0 and (step == 1 or step % args.log_every == 0):
            dt = (time.time() - t_loop) / step
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            print(
                f"[step {step:4d}/{args.steps}] {dt:.2f}s/it | loss={step_metrics['loss']:.3f} | "
                f"2D(q/m)={step_metrics['q_2d_px']:.1f}/{step_metrics['mano_2d_px']:.1f}px | "
                f"3D_cam={step_metrics['mano_cam_mm']:.1f}mm anc_ATE={step_metrics['cam_ate_mm']:.1f}mm "
                f"prev_ATE={step_metrics['prev_ate_mm']:.1f}mm | s={step_metrics['s_metric']:.2f} "
                f"f_err={step_metrics['f_err_pct']:.1f}% c_err={step_metrics['c_err_px']:.1f}px gn={grad_norm:.1f} vram={vram_gb:.2f}G",
                flush=True,
            )
            with log_path.open("a") as f:
                f.write(json.dumps({"step": step, "type": "train", "gn": round(grad_norm, 2), **{k: round(v, 4) for k, v in step_metrics.items()}}) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            if rank == 0:
                t_ev = time.time()
                ev_raw = evaluate_long_streaming_kv(raw_model, long_eval_cache, device=device)
                swap_weights_cpu_gpu_(raw_model, ema_model)
                ev_ema = evaluate_long_streaming_kv(raw_model, long_eval_cache, device=device)
                swap_weights_cpu_gpu_(raw_model, ema_model)
                torch.cuda.empty_cache()
                dt_ev = time.time() - t_ev
                print(f"\n>>> [KV-Stream Long Eval @ step={step} ({dt_ev:.1f}s)] <<<", flush=True)
                print(f"EMA: {json.dumps(ev_ema)}", flush=True)
                print(f"RAW: {json.dumps(ev_raw)}\n", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps({"step": step, "type": "eval_kv_stream", "ema": ev_ema, "raw": ev_raw}) + "\n")

                ckpt_obj = {"step": step, "model": raw_model.state_dict(), "ema": ema_model.state_dict(), "eval_ema": ev_ema}
                torch.save(ckpt_obj, out_dir / "ckpt_latest.pt")
                score = float(np.mean([v["kv_static_anchor"]["mano_world_all_mm"] for v in ev_ema.values()]))
                if score < best_score:
                    best_score = score
                    torch.save(ckpt_obj, out_dir / "ckpt_best.pt")
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
