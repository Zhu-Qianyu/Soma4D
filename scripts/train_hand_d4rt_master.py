#!/usr/bin/env python3
"""Master Unified 30,000-Step Trainer for HandD4RT (Universal Camera UCPE + 100 FPS Causal KV-Cache Static-Anchor Loop Closure).

Features:
- Single-stage end-to-end training from Pretrained Open-D4RT (`strict=True`, `627/627` tensors).
- Synchronous GPU-resident EMA on 80GB A100 (zero async host-copy hazard, automatic synchronous CPU fallback on <=24GB GPUs).
- Atomic checkpoint writes (`tmp -> os.replace`) + `--auto-resume` (restores model, EMA, AdamW state, step, best_score)
  + synchronized DDP graceful exit (`--max-wall-hours`) before Slurm walltime for zero-loss multi-job chaining.
- Evaluates BOTH the 9-suite Universal Camera Clip Benchmark (identical `seed=777` clips to V1/UCPE) AND
  3-dataset uncut long-sequence `101 FPS` KV-Cache Streaming Loop-Closure (`no_anchor` vs `static_anchor`).
"""

from __future__ import annotations

import argparse
import copy
import datetime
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

from eval_streaming_long_anchor import compute_long_horizon_metrics, load_long_holdout_sequences
from hand_d4rt.dataset_streaming import HandD4RTStreamingAnchorDataset
from hand_d4rt.dataset_ucpe import HandD4RTUCPEClipDataset
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, compute_master_loss, load_soma4d_state_dict
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_anchor import PersistentStaticAnchorStream


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world_size, local_rank, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def atomic_torch_save(payload: Any, target_path: Path) -> None:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, raw_model: torch.nn.Module, decay: float) -> None:
    """100% synchronous EMA update (never uses `non_blocking=True` across devices)."""
    msd = raw_model.state_dict()
    for k, v in ema_model.state_dict().items():
        src = msd[k].detach().to(device=v.device, dtype=v.dtype)  # blocking=True guaranteed!
        if v.dtype.is_floating_point:
            v.mul_(decay).add_(src, alpha=1.0 - decay)
        else:
            v.copy_(src)


@torch.no_grad()
def _eval_single_clip_suite(
    model: HandD4RTMaster,
    eval_ds: HandD4RTUCPEClipDataset,
    clips_per_ds: int,
    use_calib: bool,
    device: torch.device,
) -> dict[str, float]:
    eval_keys = (
        "q_2d_px", "mano_2d_px", "off_2d_px",
        "q_cam_mm", "q_ref_mm", "mano_rr_mm",
        "mano_cam_mm", "mano_world_mm", "part_3d_mm",
        "cam_ate_mm", "prev_ate_mm", "s_metric", "f_err_pct", "c_err_px", "a_err",
    )
    agg: dict[str, list[float]] = {}
    pa_list: list[float] = []

    for idx in range(clips_per_ds):
        batch = torch.utils.data.default_collate([eval_ds[idx]])
        known_cp = batch["cam_params_gt"].to(device) if use_calib else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred = model(
                video=batch["video"].to(device),
                aspect_ratio=batch["aspect_ratio"].to(device),
                ref_cam_idx=0,
                known_cam_params=known_cp,
            )
            _, m_dict = compute_master_loss(pred, batch, ref_cam_idx=0, require_causal_covis=False)

        for k in eval_keys:
            if m_dict[k] > 0.0 or k in ("s_metric", "f_err_pct", "c_err_px", "a_err"):
                agg.setdefault(k, []).append(m_dict[k])

        hv = batch["hand_valid"][0]
        if hv.any():
            jp = pred["mano_xyz_cam"][0].cpu().float()[hv]
            jg = batch["J_cam_gt"][0].float()[hv]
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
            pa_list.append(float((p_aligned - g_c).norm(dim=-1).mean().item() * 1000.0))

    res = {k: round(float(np.mean(vs)), 2) for k, vs in agg.items() if vs}
    if pa_list:
        res["PA_mm"] = round(float(np.mean(pa_list)), 2)
    return res


@torch.no_grad()
def evaluate_clip_suites(
    model: HandD4RTMaster,
    data_root: str | Path,
    clips_per_ds: int = 16,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    model.eval()
    results: dict[str, Any] = {}
    for ds in ("h2o", "hot3d", "arctic", "ace"):
        if not (Path(data_root) / ds / "index.json").exists():
            continue
        sp = "holdout" if ds in ("h2o", "hot3d", "arctic") else "val"
        eval_ds = HandD4RTUCPEClipDataset(
            data_root=data_root, split=sp, virtual_size=clips_per_ds,
            datasets_weights={ds: 1.0}, optical_aug=False, eval_fisheye=False, seed=777,
        )
        results[ds] = _eval_single_clip_suite(model, eval_ds, clips_per_ds, use_calib=False, device=device)
        if ds == "ace":
            results["ace_cal"] = _eval_single_clip_suite(model, eval_ds, clips_per_ds, use_calib=True, device=device)

    for ds in ("hot3d", "arctic"):
        if not (Path(data_root) / ds / "index.json").exists():
            continue
        fish_ds = HandD4RTUCPEClipDataset(
            data_root=data_root, split="holdout", virtual_size=clips_per_ds,
            datasets_weights={ds: 1.0}, optical_aug=False, eval_fisheye=True, seed=777,
        )
        results[f"{ds}_fish"] = _eval_single_clip_suite(model, fish_ds, clips_per_ds, use_calib=False, device=device)
        results[f"{ds}_fish_cal"] = _eval_single_clip_suite(model, fish_ds, clips_per_ds, use_calib=True, device=device)
    return results


@torch.no_grad()
def evaluate_long_streaming_kv(
    model: HandD4RTMaster,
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
        keys = ["ate_all_mm", "ate_late_mm", "rot_late_deg", "mano_cam_mm", "mano_world_all_mm", "mano_world_late_mm", "fps"]
        res[ds_name] = {
            "kv_no_anchor": {k: round(float(np.mean([x[k] for x in no_list])), 2) for k in keys},
            "kv_static_anchor": {k: round(float(np.mean([x[k] for x in an_list])), 2) for k in keys},
        }
    return res


def run_eval_with_model(
    eval_target_model: HandD4RTMaster,
    raw_gpu_model: HandD4RTMaster,
    ema_is_on_gpu: bool,
    fn,
    *args,
    **kwargs,
):
    """Run evaluation directly on `eval_target_model` if on GPU; otherwise swap cleanly into `raw_gpu_model`."""
    if ema_is_on_gpu or eval_target_model is raw_gpu_model:
        return fn(eval_target_model, *args, **kwargs)
    backup = {k: v.detach().cpu() for k, v in raw_gpu_model.state_dict().items()}
    raw_gpu_model.load_state_dict(eval_target_model.state_dict(), strict=True)
    out = fn(raw_gpu_model, *args, **kwargs)
    raw_gpu_model.load_state_dict(backup, strict=True)
    del backup
    return out


def main() -> None:
    t_job_start = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="/global/scratch/users/ghr/zqy/fe2_data")
    parser.add_argument(
        "--d4rt-ckpt",
        type=str,
        default="/global/scratch/users/ghr/zqy/fdhand_v2/third_party/open_d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt32_model.pt",
    )
    parser.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    parser.add_argument("--out-dir", type=str, default="/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--lr-d4rt", type=float, default=2.0e-5)
    parser.add_argument("--lr-hand", type=float, default=2.5e-4)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--stream-eval-every", type=int, default=2000)
    parser.add_argument("--eval-clips", type=int, default=16)
    parser.add_argument("--stream-eval-frames", type=int, default=600)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-scene-queries", type=int, default=1024)
    parser.add_argument("--data-mix", type=str, default="v2_clean", choices=["v1_core", "v2_clean", "v3_pure_ego_100h"])
    parser.add_argument("--color-aug", action="store_true")
    parser.add_argument("--head-warmup-steps", type=int, default=0, help="Keep lr_d4rt=0 for first N steps to shield pretrained Open-D4RT from random-head shock")
    parser.add_argument("--s-max", type=float, default=1.25)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--max-wall-hours", type=float, default=11.35)
    parser.add_argument("--freeze-even-spatial", action="store_true")
    parser.add_argument("--no-pass2-patch", action="store_true")
    parser.add_argument("--no-ucpe-rays", action="store_true")
    parser.add_argument("--pinhole-only-cam", action="store_true")
    parser.add_argument("--direct-mano-reg", action="store_true")
    parser.add_argument("--final-soma4d", action="store_true", help="Preset: Zero-MLP Swing-IK + All-32f Block-Causal Decoder + Native Temporal UV Prop (0.35) + Rollover/Temporal Continuity")
    parser.add_argument("--hard-solve-ik", action="store_true")
    parser.add_argument("--use-causal-decoder", action="store_true")
    parser.add_argument("--temporal-uv-prop-prob", type=float, default=0.0)
    parser.add_argument("--rollover-aug-prob", type=float, default=0.0)
    parser.add_argument("--temporal-vel-weight", type=float, default=0.0)
    parser.add_argument("--eval-step0", action="store_true")
    parser.add_argument("--init-from-ckpt", type=str, default="")
    args = parser.parse_args()

    if args.final_soma4d:
        args.hard_solve_ik = True
        args.use_causal_decoder = True
        if args.temporal_uv_prop_prob <= 0.0:
            args.temporal_uv_prop_prob = 0.35
        if args.rollover_aug_prob <= 0.0:
            args.rollover_aug_prob = 0.50
        if args.temporal_vel_weight <= 0.0:
            args.temporal_vel_weight = 1.0

    rank, world_size, local_rank, device = setup_distributed()
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    tot_vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 80.0
    )
    ema_on_gpu = (device.type == "cuda") and (tot_vram_gb >= 45.0)

    cfg = HandD4RTUCPEConfig(
        mano_dir=args.mano_dir,
        use_grad_ckpt=True,
        refine_hand_with_rgb_patch=(not args.no_pass2_patch),
        use_ucpe_rays=(not args.no_ucpe_rays),
        pinhole_only_cam=bool(args.pinhole_only_cam),
        direct_mano_reg=bool(args.direct_mano_reg),
        hard_solve_ik=bool(args.hard_solve_ik),
        s_max=float(args.s_max),
        use_causal_decoder=bool(args.use_causal_decoder),
        temporal_uv_prop_prob=float(args.temporal_uv_prop_prob),
        rollover_aug_prob=float(args.rollover_aug_prob),
        temporal_vel_weight=float(args.temporal_vel_weight),
    )
    raw_model = HandD4RTMaster(cfg, num_anchor_tubelets=6)
    d4rt_param_ids = {id(p) for p in raw_model.d4rt.parameters()}

    ckpt_latest_path = out_dir / "ckpt_latest.pt"
    resume_payload: dict[str, Any] | None = None
    start_step = 1
    best_score = float("inf")

    if args.auto_resume and ckpt_latest_path.exists():
        resume_payload = torch.load(ckpt_latest_path, map_location="cpu", weights_only=False)
        load_soma4d_state_dict(raw_model, resume_payload["model"], strict=True)
        start_step = int(resume_payload["step"]) + 1
        best_score = float(resume_payload.get("best_score", float("inf")))
        if rank == 0:
            print(
                f"[Soma4D] Resumed from {ckpt_latest_path} at step={start_step - 1} (best_score={best_score:.2f} mm) | "
                f"rollover_aug={cfg.rollover_aug_prob:.2f} temp_vel_w={cfg.temporal_vel_weight:.2f} uv_prop={cfg.temporal_uv_prop_prob:.2f}",
                flush=True,
            )
    elif args.init_from_ckpt and Path(args.init_from_ckpt).exists():
        ck_init = torch.load(args.init_from_ckpt, map_location="cpu", weights_only=False)
        sd_init = ck_init.get("ema", ck_init.get("model", ck_init))
        missing_k, unexpected_k = load_soma4d_state_dict(raw_model, sd_init, strict=False)
        init_step = int(ck_init.get("step", -1))
        del ck_init, sd_init
        if rank == 0:
            n_tot = sum(p.numel() for p in raw_model.parameters() if p.requires_grad) / 1e6
            n_new = sum(p.numel() for p in raw_model.parameters() if p.requires_grad and id(p) not in d4rt_param_ids) / 1e6
            print(
                f"[Soma4D] Initialized fine-tune from {args.init_from_ckpt} (src_step={init_step}) | "
                f"hard_solve_ik={cfg.hard_solve_ik} causal_dec={cfg.use_causal_decoder} uv_prop={cfg.temporal_uv_prop_prob} | "
                f"missing={len(missing_k)} unexpected={len(unexpected_k)} | Trainable={n_tot:.2f}M (New={n_new:.2f}M)",
                flush=True,
            )
    elif Path(args.d4rt_ckpt).exists():
        st = raw_model.load_opend4rt_pretrained(args.d4rt_ckpt)
        if rank == 0:
            n_tot = sum(p.numel() for p in raw_model.parameters()) / 1e6
            n_new = sum(p.numel() for p in raw_model.parameters() if id(p) not in d4rt_param_ids) / 1e6
            print(
                f"[Master-30k] Loaded Pretrained Open-D4RT strict=True ({st['loaded_tensors']}/627) | "
                f"Total={n_tot:.2f}M, New={n_new:.2f}M | ema_on_gpu={ema_on_gpu} ({tot_vram_gb:.1f}GB VRAM)",
                flush=True,
            )

    if start_step > args.steps:
        if rank == 0:
            print(f"[Master-30k] Already reached target steps ({start_step - 1} >= {args.steps}). Done.", flush=True)
        if world_size > 1:
            dist.destroy_process_group()
        return

    if args.freeze_even_spatial:
        raw_model.d4rt.encoder.patch_embed.requires_grad_(False)
        for blk_idx, blk in enumerate(raw_model.d4rt.encoder.blocks):
            if blk_idx % 2 == 0:
                blk.requires_grad_(False)

    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    if resume_payload is not None and "ema" in resume_payload:
        load_soma4d_state_dict(ema_model, resume_payload["ema"], strict=True)
    ema_model = ema_model.to(device if ema_on_gpu else torch.device("cpu"))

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
    hand_params = [p for p in raw_model.parameters() if p.requires_grad and id(p) not in d4rt_param_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": d4rt_params, "lr": args.lr_d4rt},
            {"params": hand_params, "lr": args.lr_hand},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.95),
        foreach=False,
    )
    if resume_payload is not None and "optimizer" in resume_payload:
        optimizer.load_state_dict(resume_payload["optimizer"])
    del resume_payload
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_lrs = [float(args.lr_d4rt), float(args.lr_hand)]
    if rank == 0:
        print(
            f"[Master-30k] world_size={world_size} micro_batch={args.micro_batch} accum={args.accum_steps} "
            f"eff_batch={world_size * args.micro_batch * args.accum_steps} steps={start_step}..{args.steps}",
            flush=True,
        )

    remaining_steps = args.steps - start_step + 1
    train_ds = HandD4RTStreamingAnchorDataset(
        data_root=args.data_root,
        split="train",
        num_anchor_tubelets=6,
        num_scene_queries=args.num_scene_queries,
        virtual_size=max(remaining_steps * args.micro_batch * args.accum_steps * world_size + 1000, 20000),
        data_mix=args.data_mix,
        optical_aug=True,
        color_aug=bool(args.color_aug),
        seed=2026 + rank * 1009 + start_step * 7919,
    )
    if rank == 0:
        mix_str = ", ".join(
            f"{n}:{p*100:.1f}%({len(train_ds.ds_units[n])}u)"
            for n, p in zip(train_ds.ds_names, train_ds.ds_probs)
        )
        print(
            f"[Master-30k] data_mix={args.data_mix} s_max={args.s_max:.2f} scene_q={args.num_scene_queries} | {mix_str}",
            flush=True,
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
    if rank == 0 and args.stream_eval_frames > 0:
        for ds_n in ("h2o", "arctic", "hot3d"):
            if (Path(args.data_root) / ds_n / "index.json").exists():
                long_eval_cache[ds_n] = load_long_holdout_sequences(
                    Path(args.data_root), ds_n, max_seqs=1, max_frames=args.stream_eval_frames
                )
    if world_size > 1:
        dist.barrier()

    if args.eval_step0 and start_step == 1:
        if rank == 0:
            t_ev0 = time.time()
            ev0_clip = run_eval_with_model(
                ema_model, raw_model, ema_on_gpu, evaluate_clip_suites, args.data_root,
                clips_per_ds=args.eval_clips, device=device,
            )
            ev0_stream = (
                run_eval_with_model(ema_model, raw_model, ema_on_gpu, evaluate_long_streaming_kv, long_eval_cache, device=device)
                if long_eval_cache
                else {}
            )
            print(
                f"\n>>> [Master Eval @ step=0 BASELINE ({time.time() - t_ev0:.1f}s)] <<<\n"
                f"EMA_CLIP: {json.dumps(ev0_clip)}\n"
                f"EMA_KV_STREAM: {json.dumps(ev0_stream)}\n",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(json.dumps({"step": 0, "type": "eval", "ema": ev0_clip, "kv_stream": ev0_stream}) + "\n")
        if world_size > 1:
            dist.barrier()

    running: dict[str, float] = {}
    running_n = 0
    roll_err_sum = 0.0
    roll_err_n = 0
    t_loop_start = time.time()

    for step in range(start_step, args.steps + 1):
        model.train()
        if step <= args.warmup_steps:
            lr_mult = float(step) / float(max(1, args.warmup_steps))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        if start_step > 1 and (step - start_step) < 150:
            lr_mult *= 0.25 + 0.75 * (float(step - start_step + 1) / 150.0)
        for gi, (pg, blr) in enumerate(zip(optimizer.param_groups, base_lrs)):
            if gi == 0 and args.head_warmup_steps > 0:
                if step <= args.head_warmup_steps:
                    pg["lr"] = 0.0
                elif step <= args.head_warmup_steps + args.warmup_steps:
                    ramp = float(step - args.head_warmup_steps) / float(max(1, args.warmup_steps))
                    pg["lr"] = blr * ramp
                else:
                    pg["lr"] = blr * lr_mult
            else:
                pg["lr"] = blr * lr_mult

        optimizer.zero_grad(set_to_none=True)
        step_avg: dict[str, float] = {}

        for acc_i in range(args.accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            # Sample reference camera across the 6 persistent anchor slots `{0, 2, 4, 6, 8, 10}` (biasing 40% to origin slot 0)
            slot_pick = 0 if ((step + acc_i) % 5 in (0, 1)) else int(2 * (((step * 7 + acc_i * 3) % 5) + 1))
            # 15% calibrated headset mode training ONLY on samples that genuinely have calibrated `has_cam_params_gt=True`
            use_cal = ((step * 11 + acc_i) % 7 == 0)
            known_cp = batch["cam_params_gt"].to(device, non_blocking=True) if use_cal else None
            known_cm = batch["has_cam_params_gt"].to(device, non_blocking=True) if (use_cal and "has_cam_params_gt" in batch) else None

            sync_ctx = (
                model.no_sync()
                if (isinstance(model, DDP) and acc_i < args.accum_steps - 1)
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = model(
                        video=batch["video"].to(device, non_blocking=True),
                        aspect_ratio=batch["aspect_ratio"].to(device, non_blocking=True),
                        ref_cam_idx=slot_pick,
                        known_cam_params=known_cp,
                        known_cam_mask=known_cm,
                        extra_scene_queries={k: v.to(device, non_blocking=True) for k, v in batch["scene_queries"].items()},
                        frame_indices=batch["frame_indices"].to(device, non_blocking=True) if "frame_indices" in batch else None,
                    )
                    loss, m_dict = compute_master_loss(
                        pred,
                        batch,
                        ref_cam_idx=slot_pick,
                        require_causal_covis=True,
                        temporal_vel_weight=args.temporal_vel_weight,
                    )
                    scaled_loss = loss / float(args.accum_steps)
                scaled_loss.backward()

            for k, v in m_dict.items():
                step_avg[k] = step_avg.get(k, 0.0) + v / float(args.accum_steps)

        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.5).item())
        optimizer.step()
        # Use faster EMA warmup early (`min(decay, (1+step)/(10+step))`) so EMA never lags at step 0 values!
        eff_ema_decay = min(args.ema_decay, float(1 + step) / float(10 + step))
        update_ema(ema_model, raw_model, decay=eff_ema_decay)

        for k, v in step_avg.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1
        if step_avg.get("vel_roll_mm", 0.0) > 0.0:
            roll_err_sum += step_avg["vel_roll_mm"]
            roll_err_n += 1

        if rank == 0 and (step == start_step or step % args.log_every == 0):
            avg = {k: round(v / running_n, 4) for k, v in running.items()}
            avg["vel_roll_mm"] = round(roll_err_sum / roll_err_n, 4) if roll_err_n > 0 else 0.0
            sec_it = (time.time() - t_loop_start) / float(max(1, step - start_step + 1))
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            print(
                f"[step {step:5d}/{args.steps}] {sec_it:.2f}s/it | "
                f"loss={avg['loss']:.3f} (Q={avg['L_q']:.2f} M={avg['L_mano']:.2f} C={avg['L_cam']:.2f} T={avg.get('L_temp', 0.0):.3f}) | "
                f"vel(in/x/rl)={avg.get('vel_intra_mm', 0.0):.1f}/{avg.get('vel_inter_mm', 0.0):.1f}/{avg.get('vel_roll_mm', 0.0):.1f}mm | "
                f"2D(q/m/off)={avg['q_2d_px']:.1f}/{avg['mano_2d_px']:.1f}/{avg['off_2d_px']:.1f}px | "
                f"3D_cam={avg['mano_cam_mm']:.1f}mm part3D={avg['part_3d_mm']:.1f}mm RR={avg['mano_rr_mm']:.1f}mm | "
                f"anc_ATE={avg['cam_ate_mm']:.1f}mm prev_ATE={avg['prev_ate_mm']:.1f}mm covis={avg['covis_pct']:.0f}% | "
                f"s={avg['s_metric']:.2f} f={avg['f_err_pct']:.1f}% c={avg['c_err_px']:.1f}px a={avg['a_err']:.2f} "
                f"gn={gnorm:.1f} vram={vram_gb:.1f}G",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(json.dumps({"step": step, "type": "train", "sec_per_step": round(sec_it, 3), "gn": round(gnorm, 2), **avg}) + "\n")
            running.clear()
            running_n = 0
            roll_err_sum = 0.0
            roll_err_n = 0

        # Synchronized DDP wall-clock check every 25 steps so we exit cleanly BEFORE Slurm timeout!
        stop_for_wall = False
        if step % 25 == 0 and step < args.steps:
            flag = torch.tensor(
                [1 if (rank == 0 and (time.time() - t_job_start) >= args.max_wall_hours * 3600.0) else 0],
                device=device,
                dtype=torch.long,
            )
            if world_size > 1:
                dist.broadcast(flag, src=0)
            stop_for_wall = bool(flag.item() == 1)

        do_eval = (step == 200) or (step % args.eval_every == 0) or (step == args.steps) or stop_for_wall
        if do_eval:
            if rank == 0:
                t_ev = time.time()
                milestone = (step % 5000 == 0) or (step == args.steps)
                c_ev = args.eval_clips if milestone else min(8, args.eval_clips)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                ev_raw = evaluate_clip_suites(
                    raw_model, args.data_root, clips_per_ds=min(8, args.eval_clips), device=device
                )
                ev_ema = run_eval_with_model(
                    ema_model, raw_model, ema_on_gpu, evaluate_clip_suites, args.data_root,
                    clips_per_ds=c_ev, device=device,
                )

                ev_stream: dict[str, Any] = {}
                if long_eval_cache and (step == 200 or step % args.stream_eval_every == 0 or step == args.steps or stop_for_wall):
                    ev_stream = run_eval_with_model(
                        ema_model, raw_model, ema_on_gpu, evaluate_long_streaming_kv, long_eval_cache, device=device
                    )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                print(
                    f"\n>>> [Master Eval @ step={step} ({time.time() - t_ev:.1f}s)] <<<\n"
                    f"EMA_CLIP: {json.dumps(ev_ema)}\n"
                    f"RAW_CLIP: {json.dumps(ev_raw)}",
                    flush=True,
                )
                if ev_stream:
                    print(f"EMA_KV_STREAM: {json.dumps(ev_stream)}", flush=True)
                print("", flush=True)

                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"step": step, "type": "eval", "ema": ev_ema, "raw": ev_raw, "kv_stream": ev_stream}) + "\n")

                holdout_c = [ev_ema[d]["mano_cam_mm"] for d in ("h2o", "hot3d", "arctic") if d in ev_ema]
                cur_score = float(np.mean(holdout_c)) if holdout_c else float("inf")
                is_best = cur_score < best_score
                if is_best:
                    best_score = cur_score

                ckpt_payload = {
                    "step": step,
                    "model": raw_model.state_dict(),
                    "ema": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_score": best_score,
                    "cfg": cfg.__dict__,
                }
                atomic_torch_save(ckpt_payload, ckpt_latest_path)
                if is_best:
                    atomic_torch_save(ckpt_payload, out_dir / "ckpt_best.pt")
                if milestone:
                    # Save lightweight model+ema milestone checkpoint for paper ablations
                    atomic_torch_save(
                        {"step": step, "model": raw_model.state_dict(), "ema": ema_model.state_dict(), "best_score": best_score, "cfg": cfg.__dict__},
                        out_dir / f"ckpt_step{step:05d}.pt",
                    )
                del ckpt_payload
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if world_size > 1:
                dist.barrier()

            if stop_for_wall:
                if rank == 0:
                    print(
                        f"[Master-30k] Reached max_wall_hours={args.max_wall_hours}h at step={step}. "
                        f"Saved atomic ckpt_latest.pt for chained Slurm continuation!",
                        flush=True,
                    )
                break

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
