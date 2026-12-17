#!/usr/bin/env python3
"""Fast (<12s) Exact Post-AdamW + GPU-EMA VRAM Probe to Pack Maximum Safe micro_batch on 80GB A100."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.hand_d4rt_master import HandD4RTMaster, compute_master_loss
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig


def _make_dummy_batch(bsz: int, device: torch.device, nq: int = 256) -> dict:
    eye = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(bsz, 32, 1, 1)
    eye[:, :, 0, 3] = torch.linspace(0.0, 0.15, 32, device=device).view(1, 32)
    k_gt = torch.zeros((bsz, 3, 3), device=device)
    k_gt[:, 0, 0] = 180.0
    k_gt[:, 1, 1] = 180.0
    k_gt[:, 0, 2] = 128.0
    k_gt[:, 1, 2] = 128.0
    k_gt[:, 2, 2] = 1.0
    j_gt = torch.zeros((bsz, 32, 2, 21, 3), device=device)
    j_gt[..., 2] = 0.45
    j_gt[..., 0] = torch.linspace(-0.04, 0.04, 21, device=device)
    return {
        "video": torch.rand((bsz, 32, 3, 256, 256), device=device),
        "aspect_ratio": torch.ones((bsz,), device=device),
        "cam_T_raw": eye,
        "cam_valid": torch.ones((bsz, 32), dtype=torch.bool, device=device),
        "J_cam_gt": j_gt,
        "hand_valid": torch.ones((bsz, 32, 2), dtype=torch.bool, device=device),
        "K_gt": k_gt,
        "cam_params_gt": torch.tensor([[180.0, 180.0, 128.0, 128.0, 1.0, 0.0]], device=device).repeat(bsz, 1),
        "exist_known": torch.ones((bsz, 32, 2), dtype=torch.bool, device=device),
        "exists_gt": torch.ones((bsz, 32, 2), device=device),
        "has_beta_gt": torch.ones((bsz, 2), dtype=torch.bool, device=device),
        "betas_gt": torch.zeros((bsz, 2, 10), device=device),
        "scene_queries": {
            "u": torch.rand((bsz, nq), device=device),
            "v": torch.rand((bsz, nq), device=device),
            "idx_src": torch.randint(0, 32, (bsz, nq), device=device),
            "idx_tgt": torch.randint(0, 32, (bsz, nq), device=device),
            "idx_cam": torch.randint(0, 32, (bsz, nq), device=device),
            "xyz_gt": torch.tensor([0.0, 0.0, 0.8], device=device).view(1, 1, 3).repeat(bsz, nq, 1),
            "valid": torch.ones((bsz, nq), dtype=torch.bool, device=device),
        },
    }


def main() -> None:
    device = torch.device("cuda")
    tot_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    # Leave >= 5.8 GB headroom out of 79.2 GB for 8-GPU NCCL communicators & DDP bucket views
    safe_cap_gb = tot_gb - 5.8

    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    raw_model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=mano_dir, use_grad_ckpt=True), num_anchor_tubelets=6).to(device)
    ema_model = copy.deepcopy(raw_model).eval().to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=1e-5, foreach=False)

    # Materialize exact 9.32 GB AdamW states via 1 B=1 step
    raw_model.train()
    b1 = _make_dummy_batch(1, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        p1 = raw_model(video=b1["video"], aspect_ratio=b1["aspect_ratio"], ref_cam_idx=0, extra_scene_queries=b1["scene_queries"])
        l1, _ = compute_master_loss(p1, b1, ref_cam_idx=0, require_causal_covis=True)
    l1.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    del b1, p1, l1
    torch.cuda.empty_cache()

    chosen = 4
    for cand in (16, 14, 12, 10, 8, 6, 4):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            bc = _make_dummy_batch(cand, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pc = raw_model(video=bc["video"], aspect_ratio=bc["aspect_ratio"], ref_cam_idx=0, extra_scene_queries=bc["scene_queries"])
                lc, _ = compute_master_loss(pc, bc, ref_cam_idx=0, require_causal_covis=True)
            lc.backward()
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            optimizer.zero_grad(set_to_none=True)
            del bc, pc, lc
            torch.cuda.empty_cache()
            print(f"[AutoPack] Tested B={cand:2d} -> post-AdamW+EMA peak={peak_gb:.2f}GB / {tot_gb:.1f}GB (cap={safe_cap_gb:.1f}GB)", file=sys.stderr, flush=True)
            if peak_gb <= safe_cap_gb:
                chosen = cand
                break
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"[AutoPack] Tested B={cand:2d} -> OOM, stepping down...", file=sys.stderr, flush=True)

    print(chosen, flush=True)


if __name__ == "__main__":
    main()
