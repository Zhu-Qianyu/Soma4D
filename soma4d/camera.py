"""Universal Camera Optics Model, Closed-Form 4x4 MAP Solver, and UCPE Viewing-Ray Adapter.

Implements Soma4D's lens-agnostic radial-angular camera law:

    r(theta) = theta + alpha * (tan(theta) - theta) + beta * theta^3

which smoothly spans exact off-center pinhole (`alpha=1, beta=0`), exact equidistant
fisheye (`alpha=0, beta=0`), and wide-angle/barrel lenses (`alpha in [0, 1.15]`).
Provides:
- Sufficient-statistics 4x4 normal equations for online streaming MAP accumulation.
- Differentiable forward projection (`project_universal_camera`) and 3-step Newton
  ray unprojection (`unproject_universal_rays`).
- Camera-agnostic closed-form 3x3 unit-ray wrist solver (`unify_mano_wrist_unit_rays`,
  zero cuSOLVER via Cramer/adjugate so it is 100% CUDA-Graph native).
- `UCPEQueryAdapter`: lightweight (<0.7M param) zero-initialized spherical + relative
  viewing-ray conditioning for D4RT hand queries.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ik import solve_3x3_closed_form

MAX_THETA_RAD: float = 1.36  # ~78 deg half-angle (~156 deg full diagonal FOV)


@torch.amp.autocast("cuda", enabled=False)
def compute_universal_camera_normal_eqs(
    xyz_cam: torch.Tensor,
    uv_norm: torch.Tensor,
    weights: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute unnormalized 4x4 sufficient-statistics normal equations for universal camera calibration.

    Returns `(H_x, g_x, H_y, g_y, E_x, E_y, W_sum)` which can be summed across streaming
    tubelets in FP64 and solved via `solve_universal_camera_from_normal_eqs`.
    """
    H, W = image_hw
    x = xyz_cam[..., 0].float()
    y = xyz_cam[..., 1].float()
    z = xyz_cam[..., 2].float()
    valid = (z > 0.06).float()
    z_safe = z.clamp(min=0.06)

    rho = torch.sqrt(x * x + y * y + 1e-8)
    c_phi = x / rho
    s_phi = y / rho
    theta = torch.atan2(rho, z_safe).clamp(0.0, MAX_THETA_RAD)
    tan_t = torch.tan(theta)
    diff_t = tan_t - theta
    th3 = theta * theta * theta

    u_px = uv_norm[..., 0].float() * float(W - 1)
    v_px = uv_norm[..., 1].float() * float(H - 1)

    w_raw = (weights.float() * valid).clamp(min=0.0)
    w_sum = w_raw.sum(dim=-1)

    ones = torch.ones_like(theta)
    b4 = th3 - 3.0 * diff_t
    # Detach O(theta^3)/O(theta^5) columns so forward fisheye recovery is exact while
    # backward gradients flow cleanly through well-conditioned [1, c_phi * tan(theta)].
    phi_x = torch.stack([ones, c_phi * tan_t, (c_phi * diff_t).detach(), (c_phi * b4).detach()], dim=-1)
    phi_y = torch.stack([ones, s_phi * tan_t, (s_phi * diff_t).detach(), (s_phi * b4).detach()], dim=-1)

    phi_xw = phi_x * w_raw.unsqueeze(-1)
    phi_yw = phi_y * w_raw.unsqueeze(-1)
    h_x = phi_x.transpose(-1, -2) @ phi_xw
    g_x = (phi_xw.transpose(-1, -2) @ u_px.unsqueeze(-1)).squeeze(-1)
    h_y = phi_y.transpose(-1, -2) @ phi_yw
    g_y = (phi_yw.transpose(-1, -2) @ v_px.unsqueeze(-1)).squeeze(-1)

    e_x = (w_raw * (c_phi * diff_t) ** 2).sum(dim=-1)
    e_y = (w_raw * (s_phi * diff_t) ** 2).sum(dim=-1)
    return h_x, g_x, h_y, g_y, e_x, e_y, w_sum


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
    """Solve universal camera parameters `[fx, fy, cx, cy, alpha, beta]` `[B, 6]` from normal equations."""
    B = H_x.shape[0]
    device = H_x.device
    H, W = image_hw
    cx0, cy0 = (W - 1.0) * 0.5, (H - 1.0) * 0.5

    ar = (
        torch.ones((B,), device=device, dtype=torch.float32)
        if aspect_ratio is None
        else aspect_ratio.float().to(device).reshape(B).clamp(0.5, 2.5)
    )
    fx0 = torch.full((B,), float(W) * 0.60, device=device, dtype=torch.float32)
    fy0 = fx0 * ar

    inv_w = 1.0 / W_sum.clamp(min=1.0)
    hx_n = (H_x * inv_w.view(B, 1, 1)).float()
    gx_n = (g_x * inv_w.view(B, 1)).float()
    hy_n = (H_y * inv_w.view(B, 1, 1)).float()
    gy_n = (g_y * inv_w.view(B, 1)).float()
    ex = (E_x * inv_w).float() + 1e-6
    ey = (E_y * inv_w).float() + 1e-6

    reg_diag = torch.diag(torch.tensor([1.0e-3, 2.0e-4, 2.0e-5, 5.0e-2], device=device, dtype=torch.float32)).unsqueeze(0)
    prior_x = torch.stack([torch.full_like(fx0, cx0), fx0, torch.zeros_like(fx0), torch.zeros_like(fx0)], dim=-1)
    prior_y = torch.stack([torch.full_like(fy0, cy0), fy0, torch.zeros_like(fy0), torch.zeros_like(fy0)], dim=-1)

    if pinhole_only:
        reg2 = reg_diag[:, :2, :2]
        s2_x = torch.linalg.solve(hx_n[:, :2, :2] + reg2, gx_n[:, :2] + (reg2 @ prior_x[:, :2].unsqueeze(-1)).squeeze(-1))
        s2_y = torch.linalg.solve(hy_n[:, :2, :2] + reg2, gy_n[:, :2] + (reg2 @ prior_y[:, :2].unsqueeze(-1)).squeeze(-1))
        cx = s2_x[:, 0].clamp(float(W) * 0.25, float(W) * 0.75)
        cy = s2_y[:, 0].clamp(float(H) * 0.25, float(H) * 0.75)
        fx = s2_x[:, 1].clamp(45.0, 750.0)
        fy = s2_y[:, 1].clamp(45.0, 750.0)
        return torch.stack([fx, fy, cx, cy, torch.ones_like(fx), torch.zeros_like(fx)], dim=-1)

    sol_x = torch.linalg.solve(hx_n + reg_diag, gx_n + (reg_diag @ prior_x.unsqueeze(-1)).squeeze(-1))
    sol_y = torch.linalg.solve(hy_n + reg_diag, gy_n + (reg_diag @ prior_y.unsqueeze(-1)).squeeze(-1))

    cx = sol_x[:, 0].clamp(float(W) * 0.25, float(W) * 0.75)
    cy = sol_y[:, 0].clamp(float(H) * 0.25, float(H) * 0.75)
    fx = sol_x[:, 1].clamp(45.0, 750.0)
    fy = sol_y[:, 1].clamp(45.0, 750.0)

    da_x = sol_x[:, 2] - 3.0 * sol_x[:, 3]
    da_y = sol_y[:, 2] - 3.0 * sol_y[:, 3]
    da_rel = (ex * (da_x / fx) + ey * (da_y / fy)) / (ex + ey)
    db_rel = (ex * (sol_x[:, 3] / fx) + ey * (sol_y[:, 3] / fy)) / (ex + ey)

    alpha = (1.0 + da_rel).clamp(0.0, 1.15)
    beta = db_rel.clamp(-0.06, 0.15)
    return torch.stack([fx, fy, cx, cy, alpha, beta], dim=-1)


@torch.amp.autocast("cuda", enabled=False)
def estimate_universal_camera_from_queries(
    xyz_cam: torch.Tensor,
    uv_norm: torch.Tensor,
    weights: torch.Tensor,
    aspect_ratio: torch.Tensor | None,
    image_hw: tuple[int, int] = (256, 256),
    pinhole_only: bool = False,
) -> torch.Tensor:
    """Closed-form 4x4 MAP universal camera estimation `[fx, fy, cx, cy, alpha, beta]`."""
    eqs = compute_universal_camera_normal_eqs(xyz_cam, uv_norm, weights, image_hw=image_hw)
    return solve_universal_camera_from_normal_eqs(
        *eqs, aspect_ratio=aspect_ratio, image_hw=image_hw, pinhole_only=pinhole_only
    )


@torch.amp.autocast("cuda", enabled=False)
def project_universal_camera(
    xyz_cam: torch.Tensor,
    cam_params: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
) -> torch.Tensor:
    """Project 3D camera-space points `[B, ..., 3]` to normalized `[0, 1]` UV coordinates `[B, ..., 2]`."""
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

    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2].clamp(min=0.04)
    rho = torch.sqrt(x * x + y * y + 1e-8)
    c_phi = x / rho
    s_phi = y / rho
    theta = torch.atan2(rho, z).clamp(0.0, MAX_THETA_RAD)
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
    """Invert universal camera `(u, v) -> unit 3D ray d in S^2` `[B, ..., 3]` via 3 unrolled Newton steps."""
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

    theta = (alpha * torch.atan(r_d) + (1.0 - alpha.clamp(0.0, 1.0)) * r_d).clamp(0.0, MAX_THETA_RAD)
    for _ in range(3):
        tan_t = torch.tan(theta)
        f_val = theta + alpha * (tan_t - theta) + beta * (theta ** 3) - r_d
        f_der = (1.0 + alpha * (tan_t * tan_t) + 3.0 * beta * (theta * theta)).clamp(min=0.35)
        theta = (theta - f_val / f_der).clamp(0.0, MAX_THETA_RAD)

    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    rays = F.normalize(torch.stack([c_phi * sin_t, s_phi * sin_t, cos_t], dim=-1), dim=-1, eps=1e-7)
    return rays.reshape(*orig_shape, 3)


@torch.amp.autocast("cuda", enabled=False)
def unify_mano_wrist_unit_rays(
    j_mano_local: torch.Tensor,
    xyz_query_metric: torch.Tensor,
    unit_rays: torch.Tensor,
    joint_weights: torch.Tensor,
    lambda_3d: float = 0.25,
) -> torch.Tensor:
    """Camera-agnostic closed-form 3x3 wrist translation solver using unit viewing rays `d_j in S^2`.

    Minimizes `sum_j w_j ||(I - d_j d_j^T)(t + J_j)||^2 + lambda_3d * sum_j w_j ||t + J_j - X_j||^2`
    using an exact Cramer/adjugate 3x3 solver (zero cuSOLVER, 100% CUDA-Graph & autograd safe).
    """
    j_loc = j_mano_local.float()
    x_q = xyz_query_metric.float()
    d = F.normalize(unit_rays.float(), dim=-1, eps=1e-7)
    w_j = joint_weights.float().clamp(min=1e-3)

    eye3 = torch.eye(3, device=j_loc.device, dtype=torch.float32)
    m_proj = eye3.view(1, 1, 1, 1, 3, 3) - d.unsqueeze(-1) * d.unsqueeze(-2)
    mw = m_proj * w_j.unsqueeze(-1).unsqueeze(-1)

    lhs_ray = mw.sum(dim=-3)
    rhs_ray = -(mw @ j_loc.unsqueeze(-1)).squeeze(-1).sum(dim=-2)

    w3_sum = (lambda_3d * w_j).sum(dim=-1)
    rhs_3d = (lambda_3d * w_j.unsqueeze(-1) * (x_q - j_loc)).sum(dim=-2)

    lhs = lhs_ray + (w3_sum.unsqueeze(-1).unsqueeze(-1) + 1e-3) * eye3.view(1, 1, 1, 3, 3)
    rhs = rhs_ray + rhs_3d + 1e-3 * x_q[..., 0, :]

    t_sol = solve_3x3_closed_form(lhs, rhs)
    return torch.stack(
        [t_sol[..., 0].clamp(-3.0, 3.0), t_sol[..., 1].clamp(-3.0, 3.0), t_sol[..., 2].clamp(0.06, 3.5)],
        dim=-1,
    )


class UCPEQueryAdapter(nn.Module):
    """Zero-initialized UCPE viewing-ray positional encoding adapter for D4RT hand queries (<0.7M params)."""

    def __init__(self, hidden_dim: int = 1280, num_freqs: int = 6) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

        c_coords = torch.tensor([0.12, 0.50, 0.88], dtype=torch.float32)
        gy, gx = torch.meshgrid(c_coords, c_coords, indexing="ij")
        self.register_buffer("canon_uv", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1), persistent=False)

        self.fov_proj = nn.Sequential(
            nn.Linear(27, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, hidden_dim),
        )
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
        uv9 = self.canon_uv.unsqueeze(0).expand(B, -1, -1)
        rays9 = unproject_universal_rays(uv9, cam_params, image_hw)
        return self.fov_proj(rays9.reshape(B, 27).to(dtype))

    def encode_joint_rays(
        self,
        joint_rays: torch.Tensor,
        cam_params: torch.Tensor,
        image_hw: tuple[int, int],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        B, Tq, S, J, _ = joint_rays.shape
        d = F.normalize(joint_rays.float(), dim=-1, eps=1e-7)

        uv_center = torch.full((B, 1, 2), 0.5, device=d.device, dtype=torch.float32)
        d0 = unproject_universal_rays(uv_center, cam_params, image_hw).view(B, 1, 1, 1, 3)
        d_hand = F.normalize(d.mean(dim=-2, keepdim=True), dim=-1, eps=1e-7)

        dot_0 = (d * d0).sum(dim=-1, keepdim=True)
        cross_0 = torch.linalg.cross(d0.expand_as(d), d, dim=-1)
        dot_h = (d * d_hand).sum(dim=-1, keepdim=True)
        cross_h = torch.linalg.cross(d_hand.expand_as(d), d, dim=-1)

        ang = d.unsqueeze(-1) * self.freqs.view(1, 1, 1, 1, 1, -1)
        fourier = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(B, Tq, S, J, -1)
        feat = torch.cat([d, fourier, dot_0, cross_0, dot_h, cross_h], dim=-1).to(dtype)
        return self.ray_proj(feat)
