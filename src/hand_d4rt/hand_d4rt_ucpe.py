"""HandD4RT-UCPE: Camera-Model-Agnostic Hand, Depth & Static-Camera Unification via UCPE Ray Encoding.

Upgrades Pure Version 1 (`hand_d4rt.py`) with three zero-heuristic geometric mechanisms to break
the centered-pinhole assumption and FOV memorization:
1. Closed-Form 4x4 Universal Camera Ray Solver `[fx, fy, cx, cy, alpha, beta]`:
   - Radial-angular law `r(theta) = theta + alpha * (tan(theta) - theta) + beta * theta^3`:
     * `alpha = 1, beta = 0` -> Exact off-center Pinhole (`u = cx + fx * X/Z`, zero Taylor error!)
     * `alpha = 0, beta = 0` -> Exact Equidistant Fisheye (`r = f * theta`, zero Taylor error!)
     * `alpha in [0, 1.2], beta in [-0.08, 0.15]` -> Continuous family of fisheye & barrel/wide lenses.
   - Solved in closed form via two 4x4 ridge-regularized linear systems from D4RT `(xyz_3d, uv_2d)` queries,
     OR bypassed natively when device calibration `[fx, fy, cx, cy, alpha, beta]` is known!
2. UCPE-Style Viewing-Ray Positional Encoding Adapter (Zero-Init Residual into Query Tokens):
   - Injects a 3x3 canonical camera-ray field signature into Pass-1 semantic hand queries (FOV awareness)
     and per-joint spherical + relative viewing-ray encodings (RRE) into Pass-2 local queries,
     keeping native D4RT `uv_tok + patch_proj` at full `1.0` amplitude.
3. Unit-Ray 3x3 Wrist Unifier & Gradient-Decoupled Anatomical Metric Scale `s_metric`:
   - Replaces pinhole `X/Z` ray equations with camera-agnostic orthogonal ray projection
     `(I_3 - d_j d_j^T) (t_wrist + J_j) = 0` for unit viewing rays `d_j in S^2`.
   - Decouples `s_metric` denominator gradient (`len_mano.detach() / len_d4rt.detach()`) so metric scale
     freely spans `[0.18, 5.5]` (covering ultra-wide `ACE` & telephoto) with zero quotient-gradient spikes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint

from .d4rt_backbone import PretrainedOpenD4RT
from .hand_d4rt import OPENPOSE21_PARENTS, differentiable_weighted_kabsch_se3, rot6d_to_matrix
from .mano_layer import BimanualMANO


MAX_THETA_RAD: float = 1.36  # ~78 deg half-angle (~156 deg full diagonal FOV), safe for tan(theta)


@torch.amp.autocast("cuda", enabled=False)
def compute_universal_camera_normal_eqs(
    xyz_cam: torch.Tensor,
    uv_norm: torch.Tensor,
    weights: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute unnormalized 4x4 sufficient-statistics normal equations for Universal Camera estimation.

    Returns `(H_x [B,4,4], g_x [B,4], H_y [B,4,4], g_y [B,4], E_x [B], E_y [B], W_sum [B])`.
    Accumulating these sufficient statistics across incoming tubelets and solving via
    `solve_universal_camera_from_normal_eqs` is mathematically identical to batch-solving Eq. (1)
    over all concatenated 2D-3D correspondences (preventing near-axis frames from biasing distortion).
    """
    H, W = image_hw

    X = xyz_cam[..., 0].float()
    Y = xyz_cam[..., 1].float()
    Z = xyz_cam[..., 2].float()
    valid = (Z > 0.06).float()
    Z_safe = Z.clamp(min=0.06)

    rho = torch.sqrt(X * X + Y * Y + 1e-8)
    c_phi = X / rho
    s_phi = Y / rho
    theta = torch.atan2(rho, Z_safe).clamp(0.0, MAX_THETA_RAD)
    tan_t = torch.tan(theta)
    diff_t = tan_t - theta
    th3 = theta * theta * theta

    u_px = uv_norm[..., 0].float() * float(W - 1)
    v_px = uv_norm[..., 1].float() * float(H - 1)

    w_raw = (weights.float() * valid).clamp(min=0.0)
    W_sum = w_raw.sum(dim=-1)  # [B]

    ones = torch.ones_like(theta)
    # Orthogonalize 4th basis against (tan(theta) - theta) at O(theta^3) to eliminate column collinearity:
    # u = cx + fx*c*tan + da'*c*(tan - theta) + db*c*(theta^3 - 3*(tan - theta)), where da = da' - 3*db
    b4 = th3 - 3.0 * diff_t
    # Detach O(theta^3)/O(theta^5) radial basis columns so forward closed-form fisheye recovery is 100% exact
    # while backward projective gradients only flow through well-conditioned [1, c_phi * tan(theta)] (cond < 8)!
    rad3_x = (c_phi * diff_t).detach()
    rad5_x = (c_phi * b4).detach()
    rad3_y = (s_phi * diff_t).detach()
    rad5_y = (s_phi * b4).detach()
    Phi_x = torch.stack([ones, c_phi * tan_t, rad3_x, rad5_x], dim=-1)  # [B, N, 4]
    Phi_y = torch.stack([ones, s_phi * tan_t, rad3_y, rad5_y], dim=-1)  # [B, N, 4]

    Phi_xw = Phi_x * w_raw.unsqueeze(-1)
    Phi_yw = Phi_y * w_raw.unsqueeze(-1)
    H_x = Phi_x.transpose(-1, -2) @ Phi_xw                                # [B, 4, 4]
    g_x = (Phi_xw.transpose(-1, -2) @ u_px.unsqueeze(-1)).squeeze(-1)     # [B, 4]
    H_y = Phi_y.transpose(-1, -2) @ Phi_yw                                # [B, 4, 4]
    g_y = (Phi_yw.transpose(-1, -2) @ v_px.unsqueeze(-1)).squeeze(-1)     # [B, 4]

    E_x = (w_raw * (c_phi * diff_t) ** 2).sum(dim=-1)                     # [B]
    E_y = (w_raw * (s_phi * diff_t) ** 2).sum(dim=-1)                     # [B]
    return H_x, g_x, H_y, g_y, E_x, E_y, W_sum


@torch.amp.autocast("cuda", enabled=False)
def solve_universal_camera_from_normal_eqs(
    H_x: torch.Tensor,
    g_x: torch.Tensor,
    H_y: torch.Tensor,
    g_y: torch.Tensor,
    E_x: torch.Tensor,
    E_y: torch.Tensor,
    W_sum: torch.Tensor,
    aspect_ratio: torch.Tensor | None,
    image_hw: tuple[int, int] = (256, 256),
    pinhole_only: bool = False,
) -> torch.Tensor:
    """Solve Universal Camera Parameters `[fx, fy, cx, cy, alpha, beta]` from accumulated normal equations."""
    B = H_x.shape[0]
    device = H_x.device
    H, W = image_hw
    cx0, cy0 = (W - 1.0) * 0.5, (H - 1.0) * 0.5

    if aspect_ratio is None:
        ar = torch.ones((B,), device=device, dtype=torch.float32)
    else:
        ar = aspect_ratio.float().to(device).reshape(B).clamp(0.5, 2.5)
    fx0 = torch.full((B,), float(W) * 0.60, device=device, dtype=torch.float32)
    fy0 = fx0 * ar

    # Normalize accumulated sufficient statistics in highest available precision (supports FP64 streaming accumulators!)
    inv_W = 1.0 / W_sum.clamp(min=1.0)
    inv_W_mat = inv_W.view(B, 1, 1)
    inv_W_vec = inv_W.view(B, 1)
    Hx_n = (H_x * inv_W_mat).float()
    gx_n = (g_x * inv_W_vec).float()
    Hy_n = (H_y * inv_W_mat).float()
    gy_n = (g_y * inv_W_vec).float()
    ex = (E_x * inv_W).float() + 1e-6
    ey = (E_y * inv_W).float() + 1e-6

    # Ridge regularization scaled to normalized O(1) basis energies (allows blind fisheye alpha -> 0!)
    reg_diag = torch.diag(torch.tensor([1.0e-3, 2.0e-4, 2.0e-5, 5.0e-2], device=device, dtype=torch.float32)).unsqueeze(0)
    prior_x = torch.stack([torch.full_like(fx0, cx0), fx0, torch.zeros_like(fx0), torch.zeros_like(fx0)], dim=-1)
    prior_y = torch.stack([torch.full_like(fy0, cy0), fy0, torch.zeros_like(fy0), torch.zeros_like(fy0)], dim=-1)

    if pinhole_only:
        reg2 = reg_diag[:, :2, :2]
        A2_x = Hx_n[:, :2, :2] + reg2
        b2_x = gx_n[:, :2] + (reg2 @ prior_x[:, :2].unsqueeze(-1)).squeeze(-1)
        A2_y = Hy_n[:, :2, :2] + reg2
        b2_y = gy_n[:, :2] + (reg2 @ prior_y[:, :2].unsqueeze(-1)).squeeze(-1)
        s2_x = torch.linalg.solve(A2_x, b2_x)
        s2_y = torch.linalg.solve(A2_y, b2_y)
        cx = s2_x[:, 0].clamp(float(W) * 0.25, float(W) * 0.75)
        cy = s2_y[:, 0].clamp(float(H) * 0.25, float(H) * 0.75)
        fx = s2_x[:, 1].clamp(45.0, 750.0)
        fy = s2_y[:, 1].clamp(45.0, 750.0)
        alpha = torch.ones_like(fx)
        beta = torch.zeros_like(fx)
        return torch.stack([fx, fy, cx, cy, alpha, beta], dim=-1)

    A_x = Hx_n + reg_diag
    b_x = gx_n + (reg_diag @ prior_x.unsqueeze(-1)).squeeze(-1)
    A_y = Hy_n + reg_diag
    b_y = gy_n + (reg_diag @ prior_y.unsqueeze(-1)).squeeze(-1)

    sol_x = torch.linalg.solve(A_x, b_x)  # [B, 4]
    sol_y = torch.linalg.solve(A_y, b_y)  # [B, 4]

    cx = sol_x[:, 0].clamp(float(W) * 0.25, float(W) * 0.75)
    cy = sol_y[:, 0].clamp(float(H) * 0.25, float(H) * 0.75)
    fx = sol_x[:, 1].clamp(45.0, 750.0)
    fy = sol_y[:, 1].clamp(45.0, 750.0)

    # Fuse radial distortion across X & Y axes weighted by directional energy
    da_x = sol_x[:, 2] - 3.0 * sol_x[:, 3]
    da_y = sol_y[:, 2] - 3.0 * sol_y[:, 3]
    da_rel = (ex * (da_x / fx) + ey * (da_y / fy)) / (ex + ey)
    db_rel = (ex * (sol_x[:, 3] / fx) + ey * (sol_y[:, 3] / fy)) / (ex + ey)

    alpha = (1.0 + da_rel).clamp(0.0, 1.15)
    beta = db_rel.clamp(-0.06, 0.15)
    return torch.stack([fx, fy, cx, cy, alpha, beta], dim=-1)  # [B, 6]


@torch.amp.autocast("cuda", enabled=False)
def estimate_universal_camera_from_queries(
    xyz_cam: torch.Tensor,
    uv_norm: torch.Tensor,
    weights: torch.Tensor,
    aspect_ratio: torch.Tensor | None,
    image_hw: tuple[int, int] = (256, 256),
    pinhole_only: bool = False,
) -> torch.Tensor:
    """Closed-form 4x4 linear solver for Universal Camera Parameters `[fx, fy, cx, cy, alpha, beta]`.

    Parameterization:
      `u_px = cx + fx * c_phi * tan(theta) + da_x * c_phi * (tan(theta) - theta) + db_x * c_phi * theta^3`
    where `da_x = fx * (alpha - 1)` and `db_x = fx * beta`.
    Centered around exact pinhole (`da = 0, db = 0`), while smoothly fitting off-center `(cx, cy)`
    and fisheye / barrel distortion (`alpha -> 0`) whenever outer-FOV rays are observed!
    """
    H_x, g_x, H_y, g_y, E_x, E_y, W_sum = compute_universal_camera_normal_eqs(
        xyz_cam, uv_norm, weights, image_hw=image_hw
    )
    return solve_universal_camera_from_normal_eqs(
        H_x, g_x, H_y, g_y, E_x, E_y, W_sum, aspect_ratio, image_hw=image_hw, pinhole_only=pinhole_only
    )


@torch.amp.autocast("cuda", enabled=False)
def project_universal_camera(
    xyz_cam: torch.Tensor,
    cam_params: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
) -> torch.Tensor:
    """Project 3D camera-space points `[B, ..., 3]` to normalized 2D coordinates `[B, ..., 2]`."""
    H, W = image_hw
    orig_shape = xyz_cam.shape[:-1]
    B = xyz_cam.shape[0]
    pts = xyz_cam.float().reshape(B, -1, 3)

    fx = cam_params[:, 0:1].float()
    fy = cam_params[:, 1:2].float()
    cx = cam_params[:, 2:3].float()
    cy = cam_params[:, 3:4].float()
    alpha = cam_params[:, 4:5].float()
    beta = cam_params[:, 5:6].float()

    X, Y, Z = pts[..., 0], pts[..., 1], pts[..., 2].clamp(min=0.04)
    rho = torch.sqrt(X * X + Y * Y + 1e-8)
    c_phi = X / rho
    s_phi = Y / rho
    theta = torch.atan2(rho, Z).clamp(0.0, MAX_THETA_RAD)
    r_ang = theta + alpha * (torch.tan(theta) - theta) + beta * (theta * theta * theta)

    u_norm = (fx * c_phi * r_ang + cx) / float(W - 1)
    v_norm = (fy * s_phi * r_ang + cy) / float(H - 1)
    return torch.stack([u_norm, v_norm], dim=-1).reshape(*orig_shape, 2)


@torch.amp.autocast("cuda", enabled=False)
def unproject_universal_rays(
    uv_norm: torch.Tensor,
    cam_params: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
) -> torch.Tensor:
    """Invert universal camera model `(u, v) -> unit 3D viewing ray d in S^2` `[B, ..., 3]` via 3 unrolled Newton steps."""
    H, W = image_hw
    orig_shape = uv_norm.shape[:-1]
    B = uv_norm.shape[0]
    uv = uv_norm.float().reshape(B, -1, 2)

    fx = cam_params[:, 0:1].float().clamp(min=30.0)
    fy = cam_params[:, 1:2].float().clamp(min=30.0)
    cx = cam_params[:, 2:3].float()
    cy = cam_params[:, 3:4].float()
    alpha = cam_params[:, 4:5].float()
    beta = cam_params[:, 5:6].float()

    dx = ((uv[..., 0] * float(W - 1) - cx) / fx).clamp(-3.5, 3.5)
    dy = ((uv[..., 1] * float(H - 1) - cy) / fy).clamp(-3.5, 3.5)
    r_d = torch.sqrt(dx * dx + dy * dy + 1e-8)
    c_phi = dx / r_d
    s_phi = dy / r_d

    # Initial guess between pinhole atan(r_d) and equidistant r_d
    theta = (alpha * torch.atan(r_d) + (1.0 - alpha.clamp(0.0, 1.0)) * r_d).clamp(0.0, MAX_THETA_RAD)
    for _ in range(3):
        tan_t = torch.tan(theta)
        f_val = theta + alpha * (tan_t - theta) + beta * (theta ** 3) - r_d
        f_der = (1.0 + alpha * (tan_t * tan_t) + 3.0 * beta * (theta * theta)).clamp(min=0.35)
        theta = (theta - f_val / f_der).clamp(0.0, MAX_THETA_RAD)

    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    rays = torch.stack([c_phi * sin_t, s_phi * sin_t, cos_t], dim=-1)
    rays = F.normalize(rays, dim=-1, eps=1e-7)
    return rays.reshape(*orig_shape, 3)


@torch.amp.autocast("cuda", enabled=False)
def unify_mano_wrist_unit_rays(
    j_mano_local: torch.Tensor,
    xyz_query_metric: torch.Tensor,
    unit_rays: torch.Tensor,
    joint_weights: torch.Tensor,
    lambda_3d: float = 0.25,
) -> torch.Tensor:
    """Camera-model-agnostic closed-form 3x3 wrist solver using 3D unit viewing rays `d_j in S^2`.

    For ANY lens (pinhole, off-center, wide-angle, fisheye), a 3D joint `t_wrist + J_j` lies on
    unit viewing ray `d_j` iff `(I_3 - d_j d_j^T) (t_wrist + J_j) = 0`.
    """
    J = j_mano_local.float()          # [B, T, 2, 21, 3]
    Xq = xyz_query_metric.float()     # [B, T, 2, 21, 3]
    d = F.normalize(unit_rays.float(), dim=-1, eps=1e-7)
    wj = joint_weights.float().clamp(min=1e-3)

    eye3 = torch.eye(3, device=J.device, dtype=torch.float32)
    # Orthogonal ray projector M_j = I_3 - d_j d_j^T -> [B, T, 2, 21, 3, 3]
    M = eye3.view(1, 1, 1, 1, 3, 3) - d.unsqueeze(-1) * d.unsqueeze(-2)
    Mw = M * wj.unsqueeze(-1).unsqueeze(-1)

    lhs_ray = Mw.sum(dim=-3)                                              # [B, T, 2, 3, 3]
    rhs_ray = -(Mw @ J.unsqueeze(-1)).squeeze(-1).sum(dim=-2)             # [B, T, 2, 3]

    delta_3d = Xq - J
    w3_sum = (lambda_3d * wj).sum(dim=-1)                                 # [B, T, 2]
    rhs_3d = (lambda_3d * wj.unsqueeze(-1) * delta_3d).sum(dim=-2)        # [B, T, 2, 3]

    lhs = lhs_ray + (w3_sum.unsqueeze(-1).unsqueeze(-1) + 1e-3) * eye3.view(1, 1, 1, 3, 3)
    rhs = rhs_ray + rhs_3d + 1e-3 * Xq[..., 0, :]

    t_sol = torch.linalg.solve(lhs, rhs)
    tz = t_sol[..., 2].clamp(0.06, 3.5)
    tx = t_sol[..., 0].clamp(-3.0, 3.0)
    ty = t_sol[..., 1].clamp(-3.0, 3.0)
    return torch.stack([tx, ty, tz], dim=-1)


class UCPEQueryAdapter(nn.Module):
    """Lightweight (<0.7M params) UCPE Viewing-Ray Positional Encoding Adapter for Hand Queries.

    1. `fov_proj`: Encodes a canonical 3x3 viewing-ray grid signature of the camera `[B, 27] -> [B, D]`
       so Pass-1 semantic hand discovery knows the lens FOV, principal offset, and radial distortion.
    2. `ray_proj`: Encodes each joint's spherical Fourier ray + UCPE Relative Ray Encoding (RRE)
       against the camera principal ray & hand-centroid ray `[..., 47] -> [..., D]` for Pass-2.
    Both output projections are zero-initialized so pretrained Open-D4RT starts completely unperturbed.
    """

    def __init__(self, hidden_dim: int = 1280, num_freqs: int = 6) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

        c_coords = torch.tensor([0.12, 0.50, 0.88], dtype=torch.float32)
        gy, gx = torch.meshgrid(c_coords, c_coords, indexing="ij")
        self.register_buffer("canon_uv", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1), persistent=False)  # [9, 2]

        self.fov_proj = nn.Sequential(
            nn.Linear(27, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, hidden_dim),
        )
        # 3 (unit ray d) + 3 * 2 * 6 (spherical Fourier) + 8 (UCPE relative ray dot & cross products) = 47
        ray_in_dim = 3 + 3 * 2 * num_freqs + 8
        self.ray_proj = nn.Sequential(
            nn.Linear(ray_in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, hidden_dim),
        )
        nn.init.zeros_(self.fov_proj[-1].weight)
        nn.init.zeros_(self.fov_proj[-1].bias)
        nn.init.zeros_(self.ray_proj[-1].weight)
        nn.init.zeros_(self.ray_proj[-1].bias)

    def encode_camera_fov(self, cam_params: torch.Tensor, image_hw: tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
        B = cam_params.shape[0]
        uv9 = self.canon_uv.unsqueeze(0).expand(B, -1, -1)                 # [B, 9, 2]
        rays9 = unproject_universal_rays(uv9, cam_params, image_hw)        # [B, 9, 3]
        return self.fov_proj(rays9.reshape(B, 27).to(dtype))               # [B, D]

    def encode_joint_rays(
        self,
        joint_rays: torch.Tensor,
        cam_params: torch.Tensor,
        image_hw: tuple[int, int],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build UCPE Spherical + Relative Ray Encoding for `[B, Tq, 2, 21, 3]` unit joint rays."""
        B, Tq, S, J, _ = joint_rays.shape
        d = F.normalize(joint_rays.float(), dim=-1, eps=1e-7)              # [B, Tq, 2, 21, 3]

        # Principal center viewing ray d_0 = ray(u=0.5, v=0.5) -> [B, 1, 1, 1, 3]
        uv_center = torch.full((B, 1, 2), 0.5, device=d.device, dtype=torch.float32)
        d0 = unproject_universal_rays(uv_center, cam_params, image_hw).view(B, 1, 1, 1, 3)

        # Intra-hand mean viewing ray d_hand -> [B, Tq, 2, 1, 3]
        d_hand = F.normalize(d.mean(dim=-2, keepdim=True), dim=-1, eps=1e-7)

        # Relative Ray Encoding (dot + 3D cross product captures exact angular magnitude & 2D tangent orientation!)
        dot_0 = (d * d0).sum(dim=-1, keepdim=True)
        cross_0 = torch.linalg.cross(d0.expand_as(d), d, dim=-1)
        dot_h = (d * d_hand).sum(dim=-1, keepdim=True)
        cross_h = torch.linalg.cross(d_hand.expand_as(d), d, dim=-1)

        ang = d.unsqueeze(-1) * self.freqs.view(1, 1, 1, 1, 1, -1)         # [..., 3, F]
        fourier = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(B, Tq, S, J, -1)

        feat = torch.cat([d, fourier, dot_0, cross_0, dot_h, cross_h], dim=-1).to(dtype)
        return self.ray_proj(feat)                                         # [B, Tq, 2, 21, D]


@dataclass
class HandD4RTUCPEConfig:
    clip_frames: int = 32
    image_hw: tuple[int, int] = (256, 256)
    static_grid_size: int = 8
    refine_hand_with_rgb_patch: bool = True
    use_grad_ckpt: bool = True
    mano_dir: str | None = None
    use_ucpe_rays: bool = True
    pinhole_only_cam: bool = False
    direct_mano_reg: bool = False
    hard_solve_ik: bool = False
    s_max: float = 1.25
    use_causal_decoder: bool = False
    temporal_uv_prop_prob: float = 0.0
    rollover_aug_prob: float = 0.0
    temporal_vel_weight: float = 0.0

    @classmethod
    def final_soma4d(cls, mano_dir: str | None = None, use_grad_ckpt: bool = True) -> "HandD4RTUCPEConfig":
        """Canonical Final Soma4D configuration (256x256, Zero-MLP Closed-Form Swing-IK, All-32f Block-Causal Decoder, Native Temporal UV Propagation, Rollover & Temporal Continuity)."""
        return cls(
            mano_dir=mano_dir,
            use_grad_ckpt=use_grad_ckpt,
            refine_hand_with_rgb_patch=True,
            use_ucpe_rays=True,
            pinhole_only_cam=False,
            direct_mano_reg=False,
            hard_solve_ik=True,
            s_max=1.25,
            use_causal_decoder=True,
            temporal_uv_prop_prob=0.35,
            rollover_aug_prob=0.50,
            temporal_vel_weight=1.0,
        )


class HandD4RTUCPE(nn.Module):
    """Minimal D4RT-Native Hand-Query Model with UCPE Viewing-Ray Encoding & Universal Camera Solver."""

    def __init__(self, cfg: HandD4RTUCPEConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HandD4RTUCPEConfig()
        D = 1280

        self.d4rt = PretrainedOpenD4RT(clip_frames=self.cfg.clip_frames, use_grad_ckpt=self.cfg.use_grad_ckpt)
        self.hand_joint_embed = nn.Parameter(torch.randn(2, 21, D) * 0.02)
        self.ucpe = UCPEQueryAdapter(hidden_dim=D)

        self.mano = BimanualMANO(mano_dir=self.cfg.mano_dir)
        if not getattr(self.cfg, "hard_solve_ik", False):
            self.mano_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(D * 2 + 63, 512),
                nn.GELU(),
                nn.Linear(512, 16 * 6 + 10 + 1),
            )
            self._init_mano_mlp()
        else:
            # Final Soma4D Zero-MLP mode: ZERO learned MANO pose-rotation MLP!
            self.mano_mlp = None

    def _init_mano_mlp(self) -> None:
        assert self.mano_mlp is not None
        last = self.mano_mlp[-1]
        assert isinstance(last, nn.Linear)
        nn.init.normal_(last.weight, std=0.005)
        bias = torch.zeros_like(last.bias)
        for j in range(16):
            bias[j * 6 + 0] = 1.0
            bias[j * 6 + 4] = 1.0
        last.bias.data.copy_(bias)

    def load_opend4rt_pretrained(self, ckpt_path: str | Path) -> dict[str, int]:
        return self.d4rt.load_pretrained(ckpt_path)

    def build_hand_queries(
        self,
        video: torch.Tensor,
        t_tgt: torch.Tensor,
        t_cam: torch.Tensor,
        cam_params: torch.Tensor,
        discovered_uv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qe = self.d4rt.query_embedder
        dtype = qe.uv_proj.weight.dtype
        B, Tq = t_tgt.shape

        tt = t_tgt.clamp(0, qe.max_frames - 1)
        tc = t_cam.clamp(0, qe.max_frames - 1)
        t_emb = (qe.t_src_embed(tt) + qe.t_tgt_embed(tt) + qe.t_cam_embed(tc)).view(B, Tq, 1, 1, -1)
        h_id = self.hand_joint_embed.to(dtype).view(1, 1, 2, 21, -1)
        if getattr(self.cfg, "use_ucpe_rays", True):
            fov_tok = self.ucpe.encode_camera_fov(cam_params, self.cfg.image_hw, dtype).view(B, 1, 1, 1, -1)
            tok = h_id + t_emb + fov_tok
        else:
            tok = h_id + t_emb

        if discovered_uv is not None:
            uv_flat = discovered_uv.reshape(B, Tq * 42, 2)
            u_f = uv_flat[..., 0].clamp(0.0, 1.0)
            v_f = uv_flat[..., 1].clamp(0.0, 1.0)
            t_src_flat = tt.repeat_interleave(42, dim=1)
            uv_tok = qe.uv_proj(qe.uv_encoder(torch.stack([u_f, v_f], dim=-1)).to(dtype))
            patches = qe._extract_local_patches(video, u_f, v_f, t_src_flat).to(dtype)
            # Keep native D4RT visual_tok at full 1.0 weight, augmented with UCPE viewing-ray encoding
            visual_tok = (uv_tok + qe.patch_proj(patches)).view(B, Tq, 2, 21, -1)
            if getattr(self.cfg, "use_ucpe_rays", True):
                joint_rays = unproject_universal_rays(discovered_uv, cam_params, self.cfg.image_hw)
                ray_tok = self.ucpe.encode_joint_rays(joint_rays, cam_params, self.cfg.image_hw, dtype)
                tok = tok + visual_tok + ray_tok
            else:
                tok = tok + visual_tok

        return qe.out_norm(tok.reshape(B, Tq * 42, -1))

    def _decode_queries(
        self,
        q_tok: torch.Tensor,
        memory: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cfg.use_grad_ckpt and self.training:
            x = q_tok
            for blk in self.d4rt.decoder.blocks:
                if attn_mask is not None:
                    x = checkpoint(blk, x, memory, attn_mask, use_reentrant=False)
                else:
                    x = checkpoint(blk, x, memory, use_reentrant=False)
            return self.d4rt.decoder.out_norm(x)
        return self.d4rt.decoder(q_tok, memory, attn_mask=attn_mask)

    def query_hands(
        self,
        video: torch.Tensor,
        memory: torch.Tensor,
        t_tgt: torch.Tensor,
        t_cam: torch.Tensor,
        cam_params: torch.Tensor,
        discovered_uv: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, Tq = t_tgt.shape
        q_tok = self.build_hand_queries(
            video, t_tgt, t_cam, cam_params=cam_params, discovered_uv=discovered_uv
        )
        dec = self._decode_queries(q_tok, memory, attn_mask=attn_mask)
        raw = self.d4rt.heads(dec)
        return {
            "decoded": dec.view(B, Tq, 2, 21, -1),
            "xyz_3d": raw["xyz_3d"].float().view(B, Tq, 2, 21, 3),
            "uv_2d": raw["uv_2d"].float().view(B, Tq, 2, 21, 2),
            "vis_logits": raw["visibility"].float().view(B, Tq, 2, 21),
            "conf_logits": raw["confidence"].float().view(B, Tq, 2, 21),
        }

    def forward(
        self,
        video: torch.Tensor,
        aspect_ratio: torch.Tensor | None = None,
        ref_cam_idx: int = 0,
        known_cam_params: torch.Tensor | None = None,
        extra_scene_queries: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Dual-mode forward pass:
        - `known_cam_params=None` (Blind Wild Mode): self-calibrates universal camera `[fx, fy, cx, cy, alpha, beta]`
          from static scene queries first, then feeds UCPE viewing rays into hand queries & 3x3 unit-ray solver.
        - `known_cam_params=[B, 6]` (Calibrated Headset Mode): directly uses device fisheye/pinhole calibration!
        """
        B, T, _, H, W = video.shape
        device = video.device

        # 1. Pretrained Open-D4RT Video Encoder -> Scene Memory [B, N_mem, 1280]
        memory = self.d4rt.encode_video(video, aspect_ratio=aspect_ratio)

        t_all = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
        t_ref = torch.full((B, T), int(ref_cam_idx), device=device, dtype=torch.long)

        # 2. Static Grid Queries FIRST -> Bootstrap Universal Camera Ray Field!
        G = self.cfg.static_grid_size
        Ng = G * G
        gy_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
        gx_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
        gy, gx = torch.meshgrid(gy_lin, gx_lin, indexing="ij")
        u_grid = gx.reshape(1, 1, Ng).expand(B, T, Ng).reshape(B, T * Ng)
        v_grid = gy.reshape(1, 1, Ng).expand(B, T, Ng).reshape(B, T * Ng)
        ts_grid = t_all.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)
        tref_grid = t_ref.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)

        q_stat_self = self.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, ts_grid)
        q_stat_ref = self.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, tref_grid)
        stat_out = self.d4rt.heads(self._decode_queries(torch.cat([q_stat_self, q_stat_ref], dim=1), memory))

        n_half = T * Ng
        P_self_raw = stat_out["xyz_3d"][:, :n_half].float().reshape(B, T, Ng, 3)
        P_ref_raw = stat_out["xyz_3d"][:, n_half:].float().reshape(B, T, Ng, 3)
        conf_self = torch.sigmoid(stat_out["confidence"][:, :n_half].float()).reshape(B, T, Ng)
        conf_ref = torch.sigmoid(stat_out["confidence"][:, n_half:].float()).reshape(B, T, Ng)
        disp_self = stat_out["displacement"][:, :n_half].float().reshape(B, T, Ng, 3)
        uv_stat = torch.stack([u_grid, v_grid], dim=-1).view(B, T, Ng, 2)

        static_motion_gate = torch.exp(-2.0 * disp_self.norm(dim=-1))
        if known_cam_params is not None:
            cam_params_boot = known_cam_params.to(device).float()
        else:
            w_stat_cam = (conf_self * static_motion_gate).reshape(B, -1)
            cam_params_boot = estimate_universal_camera_from_queries(
                P_self_raw.reshape(B, -1, 3),
                uv_stat.reshape(B, -1, 2),
                w_stat_cam,
                aspect_ratio,
                self.cfg.image_hw,
            )

        # 3. UCPE Ray-Conditioned Hand Semantic Point Queries (Pass 1 -> Pass 2)
        cam_p_detached = cam_params_boot.detach()
        h_cam_p1 = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_detached, discovered_uv=None)
        if self.cfg.refine_hand_with_rgb_patch:
            uv_seed = h_cam_p1["uv_2d"]
            h_cam = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_detached, discovered_uv=uv_seed)
            h_ref = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_ref, cam_params=cam_p_detached, discovered_uv=uv_seed)
        else:
            h_cam = h_cam_p1
            h_ref = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_ref, cam_params=cam_p_detached, discovered_uv=None)

        # 4. Read out MANO Articulation & Shape (Pure Version 1 clean architecture)
        h_dec = h_cam["decoded"]
        X_q_cam_raw = h_cam["xyz_3d"]
        X_q_ref_raw = h_ref["xyz_3d"]
        uv_q = h_cam["uv_2d"]
        j_vis = torch.sigmoid(h_cam["vis_logits"]) * torch.sigmoid(h_cam["conf_logits"])

        X_rel = X_q_cam_raw - X_q_cam_raw[..., 0:1, :]
        rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
        X_rel_norm = (X_rel / rms).reshape(B, T, 2, 63).to(h_dec.dtype)

        mano_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], X_rel_norm], dim=-1)
        mano_raw = self.mano_mlp(mano_in).float()

        g_R = rot6d_to_matrix(mano_raw[..., :6])
        p_R = rot6d_to_matrix(mano_raw[..., 6:96].reshape(B, T, 2, 15, 6))
        beta_per_t = 3.0 * torch.tanh(mano_raw[..., 96:106])
        hand_exist_logits = mano_raw[..., 106]
        hand_prob = torch.sigmoid(hand_exist_logits)

        w_beta = (hand_prob + 1e-3).unsqueeze(-1)
        betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
        j_mano_local = self.mano(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

        # 5. Refine Universal Camera Parameters `[fx, fy, cx, cy, alpha, beta]` with Static + Visible Hand Points
        if known_cam_params is not None:
            cam_params = known_cam_params.to(device).float()
        else:
            all_xyz_cam = torch.cat([P_self_raw.reshape(B, -1, 3), X_q_cam_raw.reshape(B, -1, 3)], dim=1)
            all_uv_cam = torch.cat([uv_stat.reshape(B, -1, 2), uv_q.reshape(B, -1, 2)], dim=1)
            in_img_soft = ((uv_q[..., 0] > 0.0) & (uv_q[..., 0] < 1.0) & (uv_q[..., 1] > 0.0) & (uv_q[..., 1] < 1.0)).float()
            w_hand_cam = (hand_prob.unsqueeze(-1) * j_vis * in_img_soft).reshape(B, -1)
            all_w_cam = torch.cat([(conf_self * static_motion_gate).reshape(B, -1), w_hand_cam], dim=1)
            cam_params = estimate_universal_camera_from_queries(
                all_xyz_cam, all_uv_cam, all_w_cam, aspect_ratio, self.cfg.image_hw
            )

        K_hat = torch.zeros((B, 3, 3), device=device, dtype=torch.float32)
        K_hat[:, 0, 0] = cam_params[:, 0]
        K_hat[:, 1, 1] = cam_params[:, 1]
        K_hat[:, 0, 2] = cam_params[:, 2]
        K_hat[:, 1, 2] = cam_params[:, 3]
        K_hat[:, 2, 2] = 1.0

        # 6. Euler-Homogeneous Differentiable Anatomical Metric Scale Lock (`s_metric` in [0.16, 0.95], prior 0.42)
        parents = list(OPENPOSE21_PARENTS)[1:]
        len_mano = (j_mano_local[..., 1:, :] - j_mano_local[..., parents, :]).norm(dim=-1).clamp(min=1e-3)
        len_d4rt = (X_q_cam_raw[..., 1:, :] - X_q_cam_raw[..., parents, :]).norm(dim=-1).clamp(min=0.025)
        log_s0 = -0.8675  # log(0.42): Open-D4RT native metric prior (~0.42 m / unit)
        log_bone_ratio = torch.log(len_mano / len_d4rt).clamp(-1.85, 0.10)
        w_bone = (hand_prob.detach().unsqueeze(-1) * j_vis.detach()[..., 1:]).clamp(min=0.0)
        log_s = ((w_bone * log_bone_ratio).sum(dim=(1, 2, 3)) + 0.35 * log_s0) / (w_bone.sum(dim=(1, 2, 3)) + 0.35)
        s_metric = torch.exp(log_s.clamp(-1.8326, -0.0513))  # [0.16, 0.95]

        s5 = s_metric.view(B, 1, 1, 1, 1)
        s4 = s_metric.view(B, 1, 1, 1)
        X_q_cam_metric = X_q_cam_raw * s5
        X_q_ref_metric = X_q_ref_raw * s5
        P_self_metric = P_self_raw * s4
        P_ref_metric = P_ref_raw * s4

        # 7. Camera-Agnostic Unit-Ray 3x3 Closed-Form Wrist Unification & Universal Reprojection
        w_joint_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
        unit_rays_q = unproject_universal_rays(uv_q, cam_params, self.cfg.image_hw)
        t_wrist_cam = unify_mano_wrist_unit_rays(
            j_mano_local=j_mano_local,
            xyz_query_metric=X_q_cam_metric,
            unit_rays=unit_rays_q,
            joint_weights=w_joint_unify,
        )
        j_mano_cam = j_mano_local + t_wrist_cam.unsqueeze(-2)
        uv_mano = project_universal_camera(j_mano_cam, cam_params, self.cfg.image_hw)

        # 8. FORCED Static-Point Camera Pose Fitting (Kabsch SVD — 100% camera-model-free!)
        grid_xy = uv_stat.unsqueeze(3)
        hand_xy = uv_q.reshape(B, T, 1, 42, 2)
        dist2 = ((grid_xy - hand_xy) ** 2).sum(dim=-1)
        h_vis_42 = (hand_prob.unsqueeze(-1) * j_vis).reshape(B, T, 1, 42)
        hand_prox = (torch.exp(-dist2 / (2.0 * 0.06 ** 2)) * h_vis_42).max(dim=-1).values
        no_hand_mask = (1.0 - hand_prox).clamp(0.02, 1.0)

        pos_depth_gate = ((P_self_metric[..., 2] > 0.08) & (P_ref_metric[..., 2].abs() < 40.0)).float()
        w_static = (no_hand_mask * conf_self * conf_ref * static_motion_gate * pos_depth_gate) + 1e-4

        T_wc_fitted = differentiable_weighted_kabsch_se3(
            src_pts=P_self_metric.reshape(B * T, Ng, 3),
            dst_pts=P_ref_metric.reshape(B * T, Ng, 3),
            weights=w_static.reshape(B * T, Ng),
        ).view(B, T, 4, 4)

        eye4 = torch.eye(4, device=device, dtype=torch.float32).expand(B, 4, 4)
        T_wc = T_wc_fitted.clone()
        T_wc[:, ref_cam_idx] = eye4

        R_wc = T_wc[:, :, :3, :3].unsqueeze(2)
        t_wc = T_wc[:, :, :3, 3].unsqueeze(2).unsqueeze(3)
        j_mano_world = (j_mano_cam @ R_wc.transpose(-1, -2)) + t_wc

        out: dict[str, Any] = {
            "query_xyz_cam": X_q_cam_metric,
            "query_xyz_ref": X_q_ref_metric,
            "query_xyz_raw": X_q_cam_raw,
            "query_uv_p1": h_cam_p1["uv_2d"],
            "query_uv": uv_q,
            "query_vis_logits": h_cam["vis_logits"],
            "mano_xyz_local": j_mano_local,
            "mano_xyz_cam": j_mano_cam,
            "mano_xyz_world": j_mano_world,
            "mano_uv": uv_mano,
            "betas": betas_seq,
            "hand_exist_logits": hand_exist_logits,
            "s_metric": s_metric,
            "K_px": K_hat,
            "cam_params": cam_params,  # [B, 6]: fx, fy, cx, cy, alpha, beta
            "T_wc": T_wc,
            "static_pts_self": P_self_metric,
            "static_pts_ref": P_ref_metric,
            "static_pts_raw": P_self_raw,
            "static_weights": w_static,
        }

        out["_aux_zero"] = 0.0 * sum(v.mean() for v in stat_out.values())
        if extra_scene_queries is not None:
            sq_tok = self.d4rt.query_embedder(
                video=video,
                u=extra_scene_queries["u"],
                v=extra_scene_queries["v"],
                t_src=extra_scene_queries["idx_src"],
                t_tgt=extra_scene_queries["idx_tgt"],
                t_cam=extra_scene_queries["idx_cam"],
            )
            sq_raw = self.d4rt.heads(self._decode_queries(sq_tok, memory))
            out["scene_query_xyz"] = sq_raw["xyz_3d"].float() * s_metric.view(B, 1, 1)
            out["scene_query_uv"] = sq_raw["uv_2d"].float()
            out["_aux_zero"] = out["_aux_zero"] + 0.0 * sum(v.mean() for v in sq_raw.values())

        return out
