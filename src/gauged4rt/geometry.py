"""Core differentiable 3D/4D geometric operators for GaugeD4RT.

Includes:
- Continuous 6D rotation <-> SO(3) and SE(3) composition / inversion
- 6D World-Space Plücker ray parameterization for camera patch grids
- Closed-form differentiable In-Loop Bone-Ray Gauge PnP solver
- Log-compressed relative temporal Fourier & 1D-RoPE helpers
- Umeyama SE(3) / Sim(3) trajectory alignment for fast online validation
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# OpenPose-21 kinematic tree parent indices (0 = wrist)
OPENPOSE21_PARENTS: tuple[int, ...] = (
    0,
    0, 1, 2, 3,       # Thumb
    0, 5, 6, 7,       # Index
    0, 9, 10, 11,     # Middle
    0, 13, 14, 15,    # Ring
    0, 17, 18, 19,    # Pinky
)

# 5 rigid metacarpal bones + 3 palm arch spans (invariant to finger flexion)
RIGID_PALM_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
    (5, 9), (9, 13), (13, 17),
)


def rot6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D continuous rotation [..., 6] to SO(3) matrix [..., 3, 3]."""
    orig_dtype = d6.dtype
    x = d6.float()
    a1, a2 = x[..., :3], x[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-7)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-7)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    R = torch.stack([b1, b2, b3], dim=-1)
    return R.to(orig_dtype)


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Convert SO(3) matrix [..., 3, 3] to 6D representation [..., 6]."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def make_se3(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Pack R [..., 3, 3] and t [..., 3] into homogeneous T [..., 4, 4]."""
    shape = R.shape[:-2]
    T = torch.zeros((*shape, 4, 4), dtype=R.dtype, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Closed-form SE(3) inverse for T [..., 4, 4]."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    t_inv = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    return make_se3(Rt, t_inv)


def transform_points(T: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Apply SE(3) [..., 4, 4] to 3D points [..., N, 3]."""
    R = T[..., :3, :3]
    t = T[..., :3, 3].unsqueeze(-2)
    return pts @ R.transpose(-1, -2) + t


def build_intrinsics_from_focal(
    focal_xy: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
) -> torch.Tensor:
    """Construct pixel intrinsics K [..., 3, 3] from focal_xy [..., 2] in pixel units."""
    H, W = image_hw
    shape = focal_xy.shape[:-1]
    K = torch.zeros((*shape, 3, 3), dtype=focal_xy.dtype, device=focal_xy.device)
    K[..., 0, 0] = focal_xy[..., 0]
    K[..., 1, 1] = focal_xy[..., 1]
    K[..., 0, 2] = (W - 1.0) * 0.5
    K[..., 1, 2] = (H - 1.0) * 0.5
    K[..., 2, 2] = 1.0
    return K


def compute_world_plucker_rays(
    T_wc: torch.Tensor,
    K_px: torch.Tensor,
    grid_hw: tuple[int, int] = (16, 16),
    image_hw: tuple[int, int] = (256, 256),
) -> torch.Tensor:
    """Compute 6D World-Space Plücker rays (m, d) for each patch center.

    Args:
        T_wc: [B, T, 4, 4] camera-to-world SE(3) in meters.
        K_px: [B, 3, 3] or [B, T, 3, 3] pixel intrinsics for image_hw.
        grid_hw: spatial patch grid (Hp, Wp), e.g., (16, 16).
        image_hw: input pixel resolution (H, W), e.g., (256, 256).

    Returns:
        plucker: [B, T, Hp * Wp, 6] float tensor where d is unit world direction
                 and m = o x d is moment vector (clamped for numerical stability).
    """
    orig_dtype = T_wc.dtype
    T_wc_f = T_wc.float()
    B, T = T_wc_f.shape[:2]
    Hp, Wp = grid_hw
    H, W = image_hw
    device = T_wc.device

    if K_px.ndim == 3:
        K_f = K_px.float().unsqueeze(1).expand(B, T, 3, 3)
    else:
        K_f = K_px.float()

    ys = (torch.arange(Hp, device=device, dtype=torch.float32) + 0.5) * (H / float(Hp)) - 0.5
    xs = (torch.arange(Wp, device=device, dtype=torch.float32) + 0.5) * (W / float(Wp)) - 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    uv_px = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [N, 2], N = Hp*Wp

    fx = K_f[..., 0, 0].clamp(min=20.0).unsqueeze(-1)  # [B, T, 1]
    fy = K_f[..., 1, 1].clamp(min=20.0).unsqueeze(-1)
    cx = K_f[..., 0, 2].unsqueeze(-1)
    cy = K_f[..., 1, 2].unsqueeze(-1)

    rx = (uv_px[:, 0].view(1, 1, -1) - cx) / fx
    ry = (uv_px[:, 1].view(1, 1, -1) - cy) / fy
    rz = torch.ones_like(rx)
    d_cam = F.normalize(torch.stack([rx, ry, rz], dim=-1), dim=-1, eps=1e-7)  # [B, T, N, 3]

    R_wc = T_wc_f[..., :3, :3]  # [B, T, 3, 3]
    o_w = T_wc_f[..., :3, 3].unsqueeze(-2)  # [B, T, 1, 3]
    d_w = d_cam @ R_wc.transpose(-1, -2)  # [B, T, N, 3]
    d_w = F.normalize(d_w, dim=-1, eps=1e-7)
    # Soft-squash camera origin magnitude so multi-meter walks never blow up moments
    o_scaled = torch.tanh(o_w / 5.0) * 5.0
    m_w = torch.linalg.cross(o_scaled.expand_as(d_w), d_w, dim=-1)
    plucker = torch.cat([d_w, m_w], dim=-1)
    return plucker.to(orig_dtype)


def bone_ray_gauge_solve(
    j_local_m: torch.Tensor,
    uv_norm: torch.Tensor,
    K_px: torch.Tensor,
    hand_conf: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
    damping: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form differentiable In-Loop Bone-Ray Gauge PnP solver.

    Given articulated local 3D hand joints `j_local_m` (root-centered at wrist,
    in physical meters, carrying constant anatomical bone lengths beta) and
    predicted 2D normalized image coordinates `uv_norm` in [0, 1]^2, solves the
    exact 3x3 linear least-squares ray system for metric wrist translation t_cam:
        (t_x + J_x) - r_x * (t_z + J_z) = 0
        (t_y + J_y) - r_y * (t_z + J_z) = 0

    Args:
        j_local_m: [..., 21, 3] root-relative 3D hand joints in meters (wrist = 0).
        uv_norm:   [..., 21, 2] normalized 2D joint coordinates in [0, 1].
        K_px:      [..., 3, 3] pixel intrinsics for `image_hw`.
        hand_conf: [...] scalar hand visibility confidence in [0, 1].
        image_hw:  (H, W) pixel size corresponding to K_px.
        damping:   Tikhonov regularization for well-conditioned 3x3 solve.

    Returns:
        t_wrist_gauge: [..., 3] metric wrist position in camera coordinates (meters).
        gauge_weight:  [...] continuous geometric reliability gate in [0, 1],
                       combining hand visibility, in-frame bounds, and ray angular spread.
    """
    orig_dtype = j_local_m.dtype
    J = j_local_m.float()
    uv = uv_norm.float()
    K = K_px.float()
    conf = hand_conf.float()
    H, W = image_hw

    u_px = uv[..., 0] * float(W - 1)
    v_px = uv[..., 1] * float(H - 1)
    fx = K[..., 0, 0].clamp(min=30.0).unsqueeze(-1)
    fy = K[..., 1, 1].clamp(min=30.0).unsqueeze(-1)
    cx = K[..., 0, 2].unsqueeze(-1)
    cy = K[..., 1, 2].unsqueeze(-1)

    rx = ((u_px - cx) / fx).clamp(-2.5, 2.5)  # [..., 21]
    ry = ((v_px - cy) / fy).clamp(-2.5, 2.5)  # [..., 21]

    # Per-joint in-frustum soft weight (downweight joints projected far off-screen)
    in_x = torch.sigmoid(12.0 * (uv[..., 0] + 0.05)) * torch.sigmoid(12.0 * (1.05 - uv[..., 0]))
    in_y = torch.sigmoid(12.0 * (uv[..., 1] + 0.05)) * torch.sigmoid(12.0 * (1.05 - uv[..., 1]))
    w_j = (in_x * in_y).clamp(min=1e-4)  # [..., 21]

    # Build 2*21 = 42 linear equations A @ t = b in closed form:
    # Row_x: [1, 0, -rx] @ t = rx * J_z - J_x
    # Row_y: [0, 1, -ry] @ t = ry * J_z - J_y
    ones = torch.ones_like(rx)
    zeros = torch.zeros_like(rx)
    Ax = torch.stack([ones, zeros, -rx], dim=-1)  # [..., 21, 3]
    Ay = torch.stack([zeros, ones, -ry], dim=-1)  # [..., 21, 3]
    bx = rx * J[..., 2] - J[..., 0]               # [..., 21]
    by = ry * J[..., 2] - J[..., 1]               # [..., 21]

    A = torch.cat([Ax, Ay], dim=-2)               # [..., 42, 3]
    b = torch.cat([bx, by], dim=-1)               # [..., 42]
    w = torch.cat([w_j, w_j], dim=-1).unsqueeze(-1)  # [..., 42, 1]

    Aw = A * w
    AtWA = A.transpose(-1, -2) @ Aw               # [..., 3, 3]
    AtWb = (Aw.transpose(-1, -2) @ b.unsqueeze(-1)).squeeze(-1)  # [..., 3]

    # Measure ray spread conditioning along depth axis (variance of rx, ry weighted by w_j)
    w_sum = w_j.sum(dim=-1, keepdim=True).clamp(min=1e-4)
    rx_mean = (rx * w_j).sum(dim=-1, keepdim=True) / w_sum
    ry_mean = (ry * w_j).sum(dim=-1, keepdim=True) / w_sum
    ray_spread = (((rx - rx_mean) ** 2 + (ry - ry_mean) ** 2) * w_j).sum(dim=-1) / w_sum.squeeze(-1)

    eye = torch.eye(3, device=J.device, dtype=torch.float32).expand_as(AtWA)
    # Prior anchor towards reasonable tabletop depth (0, 0, 0.45m) only through tiny damping
    prior_t = torch.tensor([0.0, 0.0, 0.45], device=J.device, dtype=torch.float32)
    t_sol = torch.linalg.solve(AtWA + damping * eye, AtWb + damping * prior_t)

    # Physical depth sanity clamp [0.10m, 2.50m]
    tz = t_sol[..., 2].clamp(0.10, 2.50)
    tx = t_sol[..., 0].clamp(-2.0, 2.0)
    ty = t_sol[..., 1].clamp(-2.0, 2.0)
    t_wrist = torch.stack([tx, ty, tz], dim=-1)

    # Gate: requires visible hand, >=6 joints inside frustum, and sufficient angular spread
    in_frame_gate = ((w_j.sum(dim=-1) - 5.0) / 8.0).clamp(0.0, 1.0)
    spread_gate = (ray_spread / 0.008).clamp(0.0, 1.0)
    depth_valid_gate = ((t_sol[..., 2] > 0.12) & (t_sol[..., 2] < 2.20)).float()
    gauge_weight = (conf * in_frame_gate * spread_gate * depth_valid_gate).clamp(0.0, 1.0)

    return t_wrist.to(orig_dtype), gauge_weight.to(orig_dtype)


def log_time_offset(delta_frames: torch.Tensor, tau0: float = 8.0) -> torch.Tensor:
    """Continuous log-compressed signed temporal offset: sign(dt) * ln(1 + |dt|/tau0)."""
    dt = delta_frames.float()
    return torch.sign(dt) * torch.log1p(dt.abs() / tau0)


def apply_1d_temporal_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    t_q: torch.Tensor,
    t_k: torch.Tensor,
    rope_fraction: float = 0.25,
    base: float = 1000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply continuous log-time 1D Rotary Position Embedding to a fraction of head_dim.

    Args:
        q: [B, H, Nq, D]
        k: [B, H, Nk, D]
        t_q: [B, Nq] continuous log-compressed or raw frame timestamps
        t_k: [B, Nk] continuous log-compressed or raw frame timestamps
        rope_fraction: fraction of head channels rotated by temporal RoPE (keeps spatial channels intact!)
    """
    orig_dtype = q.dtype
    D = q.shape[-1]
    rot_dim = max(2, int(round(D * rope_fraction)) // 2 * 2)
    half = rot_dim // 2

    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    ang_q = t_q.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [B, Nq, half]
    ang_k = t_k.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [B, Nk, half]

    cos_q = torch.cos(ang_q).unsqueeze(1)  # [B, 1, Nq, half]
    sin_q = torch.sin(ang_q).unsqueeze(1)
    cos_k = torch.cos(ang_k).unsqueeze(1)
    sin_k = torch.sin(ang_k).unsqueeze(1)

    def _rot(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        x_rot = x[..., :rot_dim].float()
        x_pass = x[..., rot_dim:]
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        out_rot = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(orig_dtype)
        return torch.cat([out_rot, x_pass], dim=-1)

    return _rot(q, cos_q, sin_q), _rot(k, cos_k, sin_k)


@torch.no_grad()
def umeyama_align(
    pred: torch.Tensor,
    gt: torch.Tensor,
    allow_scale: bool = False,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Umeyama alignment mapping pred [M, 3] -> gt [M, 3] via SE(3) or Sim(3)."""
    A = pred.float()
    B = gt.float()
    mu_a = A.mean(dim=0)
    mu_b = B.mean(dim=0)
    a = A - mu_a
    b = B - mu_b
    cov = (a.T @ b) / max(len(A), 1)
    U, S_vals, Vh = torch.linalg.svd(cov)
    S_mat = torch.eye(3, device=A.device, dtype=torch.float32)
    if torch.linalg.det(U) * torch.linalg.det(Vh) < 0:
        S_mat[2, 2] = -1.0
    R = Vh.T @ S_mat @ U.T
    if allow_scale:
        var_a = (a ** 2).sum() / max(len(A), 1)
        scale = float((S_vals * torch.diag(S_mat)).sum() / var_a.clamp(min=1e-12))
    else:
        scale = 1.0
    t = mu_b - scale * (R @ mu_a)
    return scale, R, t
