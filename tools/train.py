#!/usr/bin/env python3
"""Multi-GPU Distributed (DDP) Training Entrypoint for Soma4D-0.

Example (8x A100 / H100):
    torchrun --nproc_per_node=8 tools/train.py \
        --data-root /path/to/soma4d_data \
        --mano-dir /path/to/mano \
        --opend4rt-ckpt /path/to/opend4rt_pretrained.pt \
        --out-dir runs/soma4d_final \
        --steps 5000 --batch-size 4 --grad-accum 2 --lr 1.5e-5
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from soma4d import Soma4DConfig, Soma4DModel, compute_soma4d_loss, load_soma4d_checkpoint
from soma4d.data import Soma4DStreamingDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Soma4D-0 end-to-end with DDP + EMA")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--mano-dir", type=Path, default=None)
    p.add_argument("--opend4rt-ckpt", type=Path, default=None, help="Pretrained Open-D4RT backbone checkpoint")
    p.add_argument("--resume", type=Path, default=None, help="Resume from Soma4D-0 checkpoint")
    p.add_argument("--out-dir", type=Path, default=Path("runs/soma4d_final"))
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=4, help="Per-GPU micro-batch size")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _init_ddp() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


@torch.no_grad()
def _update_ema(ema_model: Soma4DModel, model: Soma4DModel, decay: float) -> None:
    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p_cur.data, alpha=1.0 - decay)


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank, device = _init_ddp()
    is_main = rank == 0
    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed + rank)
    cfg = Soma4DConfig.final(mano_dir=str(args.mano_dir) if args.mano_dir else None, use_grad_ckpt=True)
    model = Soma4DModel(cfg).to(device)

    start_step = 0
    if args.resume is not None and args.resume.exists():
        load_soma4d_checkpoint(model, args.resume, use_ema=False, strict=False)
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(payload.get("step", 0)) if isinstance(payload, dict) else 0
        if is_main:
            print(f"[Train] Resumed weights from {args.resume} at step {start_step}")
    elif args.opend4rt_ckpt is not None and args.opend4rt_ckpt.exists():
        info = model.load_opend4rt_pretrained(args.opend4rt_ckpt)
        if is_main:
            print(f"[Train] Loaded Open-D4RT backbone: {info}")

    ema_model = copy.deepcopy(model).eval() if is_main else None
    if world_size > 1:
        ddp_model: torch.nn.Module = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    else:
        ddp_model = model

    train_ds = Soma4DStreamingDataset(
        data_root=args.data_root,
        split="train",
        num_anchor_tubelets=cfg.num_anchor_tubelets,
        virtual_size=args.steps * args.batch_size * args.grad_accum + 1000,
        optical_aug=True,
        color_aug=True,
        seed=args.seed + rank * 97,
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    data_iter = iter(loader)

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / max(1, args.warmup_steps)
        prog = float(step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    ddp_model.train()
    t0 = time.perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        cur_lr = lr_at(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)

        metrics_acc: dict[str, float] = {}
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            video = batch["video"].to(device, non_blocking=True)
            aspect = batch["aspect_ratio"].to(device, non_blocking=True)
            frame_idx = batch["frame_indices"].to(device, non_blocking=True)
            sq = {k: v.to(device, non_blocking=True) for k, v in batch["scene_queries"].items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = ddp_model(video, aspect_ratio=aspect, extra_scene_queries=sq, frame_indices=frame_idx)
                loss, metrics = compute_soma4d_loss(
                    pred, batch, image_hw=cfg.image_hw, require_causal_covis=True, temporal_vel_weight=cfg.temporal_vel_weight
                )
            (loss / float(args.grad_accum)).backward()
            for k, v in metrics.items():
                metrics_acc[k] = metrics_acc.get(k, 0.0) + v / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
        optimizer.step()
        if ema_model is not None:
            _update_ema(ema_model, model, args.ema_decay)

        if is_main and (step % args.log_every == 0 or step == 1):
            dt = time.perf_counter() - t0
            print(
                f"[Step {step:05d}/{args.steps}] lr={cur_lr:.2e} loss={metrics_acc['loss']:.3f} "
                f"cam={metrics_acc['mano_cam_mm']:.1f}mm rr={metrics_acc['mano_rr_mm']:.1f}mm "
                f"world={metrics_acc['mano_world_mm']:.1f}mm ate={metrics_acc['cam_ate_mm']:.1f}mm "
                f"2d={metrics_acc['mano_2d_px']:.2f}px s={metrics_acc['s_metric']:.3f} ({dt:.1f}s)",
                flush=True,
            )
            t0 = time.perf_counter()

        if is_main and (step % args.save_every == 0 or step == args.steps):
            assert ema_model is not None
            ckpt = {
                "step": step,
                "model": model.state_dict(),
                "ema": ema_model.state_dict(),
                "config": cfg.__dict__,
            }
            ckpt_path = args.out_dir / f"ckpt_step{step:05d}.pt"
            torch.save(ckpt, ckpt_path)
            torch.save(ckpt, args.out_dir / "ckpt_latest.pt")
            print(f"[Train] Saved checkpoint -> {ckpt_path}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
