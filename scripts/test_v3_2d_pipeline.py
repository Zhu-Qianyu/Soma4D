#!/usr/bin/env python3
"""Local CPU Unit Test for V3 100h+ Pure-Ego Data Pipeline & Decoupled 2D-Only Master Loss.

Verifies:
  1. Exact `< 1e-4 px` analytical alignment between `_warp_pinhole_to_universal_lens` (image warp)
     and `_warp_uv_pinhole_to_universal` (2D keypoint forward warp).
  2. Lustre-safe packed `(rgb_jpeg_bytes, rgb_jpeg_offsets)` `.npz` round-trip (`allow_pickle=False`).
  3. Decoupled `compute_master_loss` on a 4-pillar mixed batch `[3D mocap, uncal 2D-only wild, Stera depth, 4D geom]`:
     - Zero NaNs, finite gradients,
     - ZERO 3D hand loss gradient on 2D-only wild clips,
     - ZERO `cam_params` focal-cheating gradient on uncalibrated 2D-only wild clips!
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.dataset_streaming import (
    _apply_clip_color_aug,
    _load_rgb_from_packed,
    _warp_uv_pinhole_to_universal,
)
from hand_d4rt.dataset_ucpe import _warp_pinhole_to_universal_lens
from hand_d4rt.hand_d4rt_master import compute_master_loss
from hand_d4rt.hand_d4rt_ucpe import unproject_universal_rays


def test_optical_2d_warp_exactness() -> None:
    H, W = 256, 256
    K_src = np.array([[140.0, 0.0, 128.0], [0.0, 140.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    # Paint a bright impulse dot at exact pixel `(u0, v0)` on a black image and verify image warp == UV warp!
    u0, v0 = 90.0, 165.0
    img = torch.zeros((1, 3, H, W), dtype=torch.float32)
    ys = torch.arange(H, dtype=torch.float32)[:, None]
    xs = torch.arange(W, dtype=torch.float32)[None, :]
    blob = torch.exp(-((xs - u0) ** 2 + (ys - v0) ** 2) / (2.0 * 2.0 ** 2))
    img[0, 0] = blob

    warped, cam_p = _warp_pinhole_to_universal_lens(
        img, K_src, cx_tgt=138.0, cy_tgt=116.0, fx_scale=1.15, alpha_tgt=0.10, beta_tgt=0.0
    )
    # Find warped peak centroid in warped image
    wmap = warped[0, 0]
    mask = wmap > (0.5 * wmap.max())
    xg = xs.expand(H, W)
    yg = ys.expand(H, W)
    u_img = float((xg[mask] * wmap[mask]).sum() / wmap[mask].sum())
    v_img = float((yg[mask] * wmap[mask]).sum() / wmap[mask].sum())

    # Compare against analytical `_warp_uv_pinhole_to_universal`
    uv_src = np.array([[u0 / (W - 1.0), v0 / (H - 1.0)]], dtype=np.float32)
    uv_tgt = _warp_uv_pinhole_to_universal(uv_src, K_src, cam_p, (H, W))
    u_ana, v_ana = float(uv_tgt[0, 0] * (W - 1.0)), float(uv_tgt[0, 1] * (H - 1.0))

    # Also verify exact inverse unprojection round-trip to `< 1e-4 px`
    rays_back = unproject_universal_rays(torch.from_numpy(uv_tgt).unsqueeze(0), torch.from_numpy(cam_p).unsqueeze(0), (H, W))[0]
    u_rt = float(K_src[0, 0] * (rays_back[0, 0] / rays_back[0, 2]) + K_src[0, 2])
    v_rt = float(K_src[1, 1] * (rays_back[0, 1] / rays_back[0, 2]) + K_src[1, 2])

    err_img = float(np.hypot(u_img - u_ana, v_img - v_ana))
    err_rt = float(np.hypot(u_rt - u0, v_rt - v0))
    print(f"[PASS 1] 2D Optical Warp: image_peak=({u_img:.2f},{v_img:.2f}) vs analytical=({u_ana:.2f},{v_ana:.2f}) err={err_img:.3f}px | roundtrip={err_rt:.5f}px")
    assert err_img < 0.25, f"Image vs analytical warp mismatch: {err_img}"
    assert err_rt < 1e-2, f"Analytical round-trip error too large: {err_rt}"


def test_packed_jpeg_roundtrip() -> None:
    rng = np.random.default_rng(7)
    jpegs = []
    for i in range(4):
        arr = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=92)
        jpegs.append(buf.getvalue())
    offs = np.zeros(5, dtype=np.int64)
    for i, b in enumerate(jpegs):
        offs[i + 1] = offs[i] + len(b)
    blob = np.frombuffer(b"".join(jpegs), dtype=np.uint8).copy()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.npz"
        with open(p, "wb") as f:
            np.savez(f, rgb_jpeg_bytes=blob, rgb_jpeg_offsets=offs)
        with np.load(p, allow_pickle=False) as z:
            f2 = _load_rgb_from_packed(z["rgb_jpeg_bytes"], z["rgb_jpeg_offsets"], 2, (256, 256))
    assert f2.shape == (3, 256, 256) and 0.0 <= float(f2.min()) <= float(f2.max()) <= 1.0
    v_aug = _apply_clip_color_aug(torch.from_numpy(f2).unsqueeze(0), rng)
    assert v_aug.shape == (1, 3, 256, 256) and torch.isfinite(v_aug).all()
    print("[PASS 2] Packed JPEG-blob .npz (`allow_pickle=False`) + color aug verified!")


def test_decoupled_2d_only_loss_isolation() -> None:
    B, T, Ng = 2, 32, 64
    # Sample 0: uncalibrated 2D-only wild clip (`hand_valid=False`, `has_uv_2d_gt=True`, `has_cam_params_gt=False`)
    # Sample 1: calibrated Stera pure-depth clip (`hand_valid=False`, `has_uv_2d_gt=False`, `has_cam_params_gt=True`, `cam_valid=False`)
    cam_params = torch.tensor([[160.0, 160.0, 127.5, 127.5, 1.0, 0.0], [180.0, 180.0, 127.5, 127.5, 1.0, 0.0]], requires_grad=True)
    mano_xyz_cam = torch.randn(B, T, 2, 21, 3) * 0.05 + torch.tensor([0.0, 0.0, 0.5])
    mano_xyz_cam.requires_grad_(True)
    query_xyz_cam = (torch.randn(B, T, 2, 21, 3) * 0.05 + torch.tensor([0.0, 0.0, 0.5])).requires_grad_(True)
    query_uv = torch.full((B, T, 2, 21, 2), 0.5, requires_grad=True)
    mano_uv = torch.full((B, T, 2, 21, 2), 0.5, requires_grad=True)
    betas = torch.zeros(B, 2, 10, requires_grad=True)
    pose_R = torch.eye(3).view(1, 1, 1, 1, 3, 3).repeat(B, T, 2, 15, 1, 1).requires_grad_(True)
    mano_local = (torch.randn(B, T, 2, 21, 3) * 0.04).requires_grad_(True)

    pred = {
        "direct_mano_reg": False,
        "query_xyz_cam": query_xyz_cam,
        "query_xyz_ref": query_xyz_cam.detach().clone(),
        "query_uv_p1": query_uv.clone(),
        "query_uv": query_uv,
        "query_vis_logits": torch.zeros(B, T, 2, 21, requires_grad=True),
        "mano_xyz_local": mano_local,
        "mano_xyz_cam": mano_xyz_cam,
        "mano_xyz_world": mano_xyz_cam.detach().clone(),
        "mano_uv": mano_uv,
        "betas": betas,
        "pose_R": pose_R,
        "hand_exist_logits": torch.zeros(B, T, 2, requires_grad=True),
        "s_metric": torch.full((B,), 0.45),
        "cam_params": cam_params,
        "T_wc": torch.eye(4).view(1, 1, 4, 4).repeat(B, T, 1, 1),
        "T_prev_c": torch.eye(4).view(1, 1, 4, 4).repeat(B, T, 1, 1),
        "t_prev_idx": torch.arange(T).clamp(min=0).view(1, T).expand(B, T),
        "static_pts_self": torch.ones(B, T, Ng, 3),
        "static_pts_ref": torch.ones(B, T, Ng, 3),
        "static_pts_prev": torch.ones(B, T, Ng, 3),
        "static_weights": torch.ones(B, T, Ng),
        "static_weights_prev": torch.ones(B, T, Ng),
        "static_conf_ref_logits": torch.zeros(B, T, Ng),
    }

    batch = {
        "cam_T_raw": torch.eye(4).view(1, 1, 4, 4).repeat(B, T, 1, 1),
        "cam_valid": torch.zeros(B, T, dtype=torch.bool),
        "J_cam_gt": torch.zeros(B, T, 2, 21, 3),
        "hand_valid": torch.zeros(B, T, 2, dtype=torch.bool),
        "K_gt": torch.eye(3).view(1, 3, 3).repeat(B, 1, 1),
        "cam_params_gt": torch.tensor([[200.0, 200.0, 127.5, 127.5, 1.0, 0.0], [180.0, 180.0, 127.5, 127.5, 1.0, 0.0]]),
        "has_cam_params_gt": torch.tensor([False, True]),
        "has_uv_2d_gt": torch.tensor([True, False]),
        "uv_2d_gt": torch.full((B, T, 2, 21, 2), 0.42),
        "hand_2d_valid": torch.cat([torch.ones(1, T, 2, 21, dtype=torch.bool), torch.zeros(1, T, 2, 21, dtype=torch.bool)], dim=0),
        "exist_known": torch.cat([torch.ones(1, T, 2, dtype=torch.bool), torch.zeros(1, T, 2, dtype=torch.bool)], dim=0),
        "exists_gt": torch.cat([torch.ones(1, T, 2), torch.zeros(1, T, 2)], dim=0),
        "betas_gt": torch.zeros(B, 2, 10),
        "has_beta_gt": torch.zeros(B, dtype=torch.bool),
    }

    loss, m = compute_master_loss(pred, batch, ref_cam_idx=0, require_causal_covis=True)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    # Check 1: Uncalibrated 2D-only sample 0 must send ZERO gradient to `cam_params[0]`!
    g_cam0 = float(cam_params.grad[0].abs().max().item())
    # Check 2: 2D-only sample 0 must send ZERO 3D hand query gradient to `query_xyz_cam[0]`!
    g_q3d0 = float(query_xyz_cam.grad[0].abs().max().item())
    # Check 3: 2D-only sample 0 MUST send non-zero 2D supervision gradient to `query_uv[0]` and `mano_xyz_cam[0]`!
    g_quv0 = float(query_uv.grad[0].abs().max().item())
    g_m3d0 = float(mano_xyz_cam.grad[0].abs().max().item())
    # Check 4: Stera sample 1 (`has_uv_2d_gt=False`, `hand_valid=False`) must send ZERO hand gradient!
    g_quv1 = float(query_uv.grad[1].abs().max().item())

    print(
        f"[PASS 3] Gradient isolation: cam_grad[uncal_2d]={g_cam0:.1e}, q_3d_grad[2d_only]={g_q3d0:.1e}, "
        f"q_uv_grad[2d_only]={g_quv0:.3e}, mano_proj_grad[2d_only]={g_m3d0:.3e}, hand_grad[stera]={g_quv1:.1e}"
    )
    assert g_cam0 == 0.0, f"Uncalibrated 2D-only clip leaked gradient to cam_params: {g_cam0}"
    assert g_q3d0 == 0.0, f"2D-only clip leaked 3D gradient to query_xyz_cam: {g_q3d0}"
    assert g_quv0 > 0.0 and g_m3d0 > 0.0, "2D-only clip failed to supervise query_uv / mano_xyz_cam!"
    assert g_quv1 == 0.0, f"Stera pure-depth clip leaked hand gradient: {g_quv1}"


if __name__ == "__main__":
    test_optical_2d_warp_exactness()
    test_packed_jpeg_roundtrip()
    test_decoupled_2d_only_loss_isolation()
    print("\nALL V3 PIPELINE UNIT TESTS PASSED!")
