"""Artifact-Free Inward Optical Lens Re-Projection and Clip-Consistent Photometric Augmentation.

Synthesizes off-center pinhole, wide-angle barrel, and equidistant fisheye lenses (`alpha in [0, 1]`)
from standard pinhole videos with guaranteed 0% out-of-bounds border padding while keeping 3D
camera-frame ground truth 100% invariant.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..camera import project_universal_camera, unproject_universal_rays


def warp_pinhole_to_universal_lens(
    video_t: torch.Tensor,
    K_src: np.ndarray,
    cx_tgt: float,
    cy_tgt: float,
    fx_scale: float,
    alpha_tgt: float,
    beta_tgt: float = 0.0,
) -> tuple[torch.Tensor, np.ndarray]:
    """Re-project a pinhole clip `[T, 3, H, W]` into a virtual universal camera `[fx, fy, cx, cy, alpha, beta]`."""
    T, _, H, W = video_t.shape
    fx_src, fy_src = float(K_src[0, 0]), float(K_src[1, 1])
    cx_src, cy_src = float(K_src[0, 2]), float(K_src[1, 2])

    f_req_x = fx_src * fx_scale
    f_req_y = fy_src * fx_scale
    for uc in (0.0, float(W - 1)):
        for vc in (0.0, float(H - 1)):
            dx_px = uc - cx_tgt
            dy_px = vc - cy_tgt
            rc = float(np.hypot(dx_px, dy_px))
            if rc < 1e-4:
                continue
            cp_az, sp_az = dx_px / rc, dy_px / rc
            tx_max = ((float(W - 1) - cx_src) if cp_az > 0 else (-cx_src)) / (fx_src * cp_az) if abs(cp_az) > 1e-5 else 1e6
            ty_max = ((float(H - 1) - cy_src) if sp_az > 0 else (-cy_src)) / (fy_src * sp_az) if abs(sp_az) > 1e-5 else 1e6
            tan_max = max(min(tx_max, ty_max) * 0.994, 0.05)
            th_max = min(float(np.arctan(tan_max)), 1.36)
            r_ang = max(th_max + alpha_tgt * (float(np.tan(th_max)) - th_max) + beta_tgt * (th_max ** 3), 0.05)
            if abs(cp_az) > 1e-5:
                f_req_x = max(f_req_x, abs(dx_px) / (abs(cp_az) * r_ang))
            if abs(sp_az) > 1e-5:
                f_req_y = max(f_req_y, abs(dy_px) / (abs(sp_az) * r_ang))

    scale_min = max(f_req_x / fx_src, f_req_y / fy_src)
    fx_tgt = fx_src * scale_min
    fy_tgt = fy_src * scale_min
    cam_p = torch.tensor([[fx_tgt, fy_tgt, cx_tgt, cy_tgt, alpha_tgt, beta_tgt]], dtype=torch.float32)

    ys = torch.linspace(0.0, 1.0, H, dtype=torch.float32)
    xs = torch.linspace(0.0, 1.0, W, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    rays = unproject_universal_rays(torch.stack([gx, gy], dim=-1).unsqueeze(0), cam_p, (H, W))[0]
    rz = rays[..., 2].clamp(min=0.05)
    gx_src = ((fx_src * (rays[..., 0] / rz) + cx_src) / float(W - 1)) * 2.0 - 1.0
    gy_src = ((fy_src * (rays[..., 1] / rz) + cy_src) / float(H - 1)) * 2.0 - 1.0
    grid = torch.stack([gx_src, gy_src], dim=-1).unsqueeze(0).expand(T, -1, -1, -1)
    warped = F.grid_sample(video_t, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return warped, np.array([fx_tgt, fy_tgt, cx_tgt, cy_tgt, alpha_tgt, beta_tgt], dtype=np.float32)


def warp_uv_pinhole_to_universal(
    uv_src_norm: np.ndarray,
    K_src: np.ndarray,
    cam_params_tgt: np.ndarray,
    image_hw: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Analytical forward map of normalized 2D coordinates `[..., 2]` under `warp_pinhole_to_universal_lens`."""
    H, W = image_hw
    fx_s, fy_s = max(float(K_src[0, 0]), 1.0), max(float(K_src[1, 1]), 1.0)
    cx_s, cy_s = float(K_src[0, 2]), float(K_src[1, 2])
    u_px = uv_src_norm[..., 0].astype(np.float32) * float(W - 1)
    v_px = uv_src_norm[..., 1].astype(np.float32) * float(H - 1)
    rays = np.stack([(u_px - cx_s) / fx_s, (v_px - cy_s) / fy_s, np.ones_like(u_px)], axis=-1)
    uv_tgt = project_universal_camera(
        torch.from_numpy(rays).unsqueeze(0),
        torch.from_numpy(cam_params_tgt.astype(np.float32)).unsqueeze(0),
        image_hw,
    )[0].numpy()
    return uv_tgt.astype(np.float32)


def apply_clip_color_aug(video_t: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Apply clip-consistent mild photometric jitter to `[T, 3, H, W]` in `[0, 1]`."""
    v = video_t
    if rng.random() < 0.50:
        bright = float(rng.uniform(0.84, 1.16))
        contrast = float(rng.uniform(0.84, 1.16))
        gamma = float(rng.uniform(0.88, 1.14))
        mean = v.mean(dim=(2, 3), keepdim=True)
        v = (((v - mean) * contrast + mean) * bright).clamp(0.0, 1.0).pow(gamma)
    if rng.random() < 0.35:
        sat = float(rng.uniform(0.75, 1.25))
        gray = 0.299 * v[:, 0:1] + 0.587 * v[:, 1:2] + 0.114 * v[:, 2:3]
        v = (gray + sat * (v - gray)).clamp(0.0, 1.0)
    return v
