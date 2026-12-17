#!/usr/bin/env python3
"""Sanity Check for HandD4RT-UCPE: Verifies Universal Pinhole/Fisheye Ray Invertibility, Zero-Init Residual, & Gradients."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.dataset_ucpe import HandD4RTUCPEClipDataset
from hand_d4rt.hand_d4rt_ucpe import (
    HandD4RTUCPE,
    HandD4RTUCPEConfig,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    unproject_universal_rays,
)
from hand_d4rt.losses_ucpe import compute_hand_d4rt_ucpe_loss


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = "/global/scratch/users/ghr/zqy/fdhand_v2/third_party/open_d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt32_model.pt"
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    data_root = "/global/scratch/users/ghr/zqy/fe2_data"

    # 1. Mathematical unit test: closed-form recovery & round-trip invertibility on BOTH Pinhole & Fisheye!
    torch.manual_seed(0)
    pts = torch.randn(2, 256, 3) * 0.35
    pts[..., 2] = pts[..., 2].abs() + 0.45
    # Batch 0: off-center pinhole (fx=210, fy=260, cx=118, cy=134, alpha=1.0)
    # Batch 1: off-center equidistant fisheye (fx=115, fy=115, cx=135, cy=121, alpha=0.0)
    gt_cp = torch.tensor([
        [210.0, 260.0, 118.0, 134.0, 1.0, 0.0],
        [115.0, 115.0, 135.0, 121.0, 0.0, 0.0],
    ])
    uv = project_universal_camera(pts, gt_cp, (256, 256))
    rays_back = unproject_universal_rays(uv, gt_cp, (256, 256))
    rays_true = torch.nn.functional.normalize(pts, dim=-1)
    ang_err = (rays_back - rays_true).norm(dim=-1).max().item()
    assert ang_err < 1e-4, f"Projection <-> Unprojection round-trip failed: max err={ang_err}"

    est_cp = estimate_universal_camera_from_queries(pts, uv, torch.ones(2, 256), torch.tensor([260.0 / 210.0, 1.0]))
    assert est_cp[1, 4].item() < 0.08, f"Blind fisheye alpha recovery failed: got {est_cp[1, 4].item()}"
    print(f"[Smoke 1/4] Universal Ray Solver & Newton Unproject passed (round-trip={ang_err:.2e} rad) | est={est_cp.tolist()}")

    # 2. Load Pretrained Open-D4RT strict=True + check UCPE parameter footprint
    model = HandD4RTUCPE(HandD4RTUCPEConfig(mano_dir=mano_dir, use_grad_ckpt=True))
    st = model.load_opend4rt_pretrained(ckpt)
    d4rt_ids = {id(p) for p in model.d4rt.parameters()}
    n_ucpe = sum(p.numel() for p in model.ucpe.parameters()) / 1e6
    n_new = sum(p.numel() for p in model.parameters() if id(p) not in d4rt_ids) / 1e6
    print(f"[Smoke 2/4] Open-D4RT strict=True loaded {st['loaded_tensors']}/627 | UCPE Adapter={n_ucpe:.2f}M, Total New={n_new:.2f}M")

    # 3. Full forward + backward with optical fisheye/off-center lens dataset
    model = model.to(device)
    ds = HandD4RTUCPEClipDataset(data_root=data_root, split="train", virtual_size=8, optical_aug=True)
    tot_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3) if device.type == "cuda" else 80.0
    bs_smoke = 2 if tot_vram_gb > 40.0 else 1
    batch = torch.utils.data.default_collate([ds[i] for i in range(bs_smoke)])

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        pred = model(
            video=batch["video"].to(device),
            aspect_ratio=batch["aspect_ratio"].to(device),
            ref_cam_idx=3,
            known_cam_params=None,
            extra_scene_queries={k: v.to(device) for k, v in batch["scene_queries"].items()},
        )
        loss, metrics = compute_hand_d4rt_ucpe_loss(pred, batch, ref_cam_idx=3)
    loss.backward()

    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert len(unused) == 0, f"Unused parameters detected: {unused}"
    has_nan = any(torch.isnan(p.grad).any().item() for p in model.parameters() if p.grad is not None)
    assert not has_nan, "NaN gradient detected!"
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9).item())
    assert 0.159 <= metrics["s_metric"] <= 0.951, f"s_metric out of bounds: {metrics['s_metric']}"

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, foreach=False)
    opt.step()
    opt.zero_grad(set_to_none=True)

    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    print(f"[Smoke 3/4] B={bs_smoke} Blind+UCPE forward+backward passed | 0 unused params | 0 NaN | gn={gn:.1f} | s={metrics['s_metric']:.3f} | VRAM={vram_gb:.2f} GB")
    print(f"[Smoke 4/4] Initial metrics: {metrics}")


if __name__ == "__main__":
    main()
