"""Closed-Form Kinematics and Rigid SE(3) Solvers for Soma4D.

Contains all rotation, inverse kinematics, and rigid registration primitives:
- `OPENPOSE21_PARENTS`: OpenPose-21 hand kinematic parent index table.
- `rot6d_to_matrix`: Zhou et al. continuous 6D -> SO(3) mapping.
- `differentiable_swing_ik`: Zero-MLP, SVD-free, CUDA-Graph-native closed-form
  Swing-IK mapping 21 queried 3D joints -> MANO `(global_R, pose_R)`.
- `differentiable_weighted_kabsch_se3`: Differentiable SVD-based weighted Kabsch
  for training (`det(R) = +1` guaranteed).
- `fast_weighted_kabsch_se3` & `horn_3x3_to_rotmat`: Zero-cuSOLVER Horn (1987)
  4x4 quaternion eigensolver via shifted matrix squaring (`< 1e-6` vs SVD, 100%
  CUDA-Graph safe for 115+ FPS streaming).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# OpenPose-21 hand kinematic parent table (0 = wrist root)
OPENPOSE21_PARENTS: tuple[int, ...] = (
    -1,
    0, 1, 2, 3,       # Thumb:  1..4
    0, 5, 6, 7,       # Index:  5..8
    0, 9, 10, 11,     # Middle: 9..12
    0, 13, 14, 15,    # Ring:   13..16
    0, 17, 18, 19,    # Pinky:  17..20
)

# Rigid palm landmarks in OpenPose-21: Wrist(0), Thumb CMC(1), Index(5), Middle(9), Ring(13), Pinky(17)
PALM_IDX_OP21: tuple[int, ...] = (0, 1, 5, 9, 13, 17)

# 3-depth finger chain indices in OpenPose-21 ordered by MANO finger blocks:
# 0=Index (0..2), 1=Middle (3..5), 2=Pinky (6..8), 3=Ring (9..11), 4=Thumb (12..14)
LEVEL0_SRC: tuple[int, ...] = (5, 9, 17, 13, 1)
LEVEL0_DST: tuple[int, ...] = (6, 10, 18, 14, 2)
LEVEL1_SRC: tuple[int, ...] = (6, 10, 18, 14, 2)
LEVEL1_DST: tuple[int, ...] = (7, 11, 19, 15, 3)
LEVEL2_SRC: tuple[int, ...] = (7, 11, 19, 15, 3)
LEVEL2_DST: tuple[int, ...] = (8, 12, 20, 16, 4)

_IK_DEV_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _get_ik_buffers(device: torch.device) -> dict[str, torch.Tensor]:
    """Per-device cached index tensors so Swing-IK incurs zero H2D copies and is CUDA-Graph safe."""
    buf = _IK_DEV_CACHE.get(device)
    if buf is None:
        buf = {
            "palm": torch.tensor(PALM_IDX_OP21, device=device, dtype=torch.long),
            "l0_s": torch.tensor(LEVEL0_SRC, device=device, dtype=torch.long),
            "l0_d": torch.tensor(LEVEL0_DST, device=device, dtype=torch.long),
            "l1_s": torch.tensor(LEVEL1_SRC, device=device, dtype=torch.long),
            "l1_d": torch.tensor(LEVEL1_DST, device=device, dtype=torch.long),
            "l2_s": torch.tensor(LEVEL2_SRC, device=device, dtype=torch.long),
            "l2_d": torch.tensor(LEVEL2_DST, device=device, dtype=torch.long),
            "eye3": torch.eye(3, device=device, dtype=torch.float32),
        }
        _IK_DEV_CACHE[device] = buf
    return buf


def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert continuous 6D rotation representation `[..., 6]` to SO(3) matrices `[..., 3, 3]`."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-6)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def solve_3x3_closed_form(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact closed-form adjugate/Cramer solver for `[..., 3, 3] @ x = [..., 3]` (zero cuSOLVER)."""
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a10, a11, a12 = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    a20, a21, a22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11

    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12

    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c10 + a02 * c20
    eps = torch.where(det >= 0.0, torch.full_like(det, 1e-12), torch.full_like(det, -1e-12))
    inv_det = 1.0 / (det + eps)

    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
    x1 = (c10 * b0 + c11 * b1 + c12 * b2) * inv_det
    x2 = (c20 * b0 + c21 * b1 + c22 * b2) * inv_det
    return torch.stack([x0, x1, x2], dim=-1)


def _skew_batch(v: torch.Tensor) -> torch.Tensor:
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    z = torch.zeros_like(vx)
    return torch.stack(
        [
            torch.stack([z, -vz, vy], dim=-1),
            torch.stack([vz, z, -vx], dim=-1),
            torch.stack([-vy, vx, z], dim=-1),
        ],
        dim=-2,
    )


def _rodrigues_small_safe(w: torch.Tensor, eye3: torch.Tensor | None = None) -> torch.Tensor:
    """Taylor-safe Rodrigues `exp([w]_x)` avoiding `0/0` backward NaNs near `w = 0`."""
    theta2 = (w * w).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-4
    c1 = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    c2 = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2.clamp(min=1e-12))
    skew_w = _skew_batch(w)
    eye = (eye3 if eye3 is not None else torch.eye(3, device=w.device, dtype=w.dtype)).expand_as(skew_w)
    return eye + c1.unsqueeze(-1) * skew_w + c2.unsqueeze(-1) * (skew_w @ skew_w)


def _algebraic_align_vec(u: torch.Tensor, v: torch.Tensor, eye3: torch.Tensor | None = None) -> torch.Tensor:
    """C-infinity algebraic minimal-arc SO(3) aligning unit vector `u` to `v` (`I + [c]_x + [c]_x^2 / (1 + d)`)."""
    u_n = u / torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-8)
    v_n = v / torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-8)
    c = torch.linalg.cross(u_n, v_n, dim=-1)
    d = (u_n * v_n).sum(dim=-1, keepdim=True)
    denom = (1.0 + d).clamp(min=0.08)
    skew_c = _skew_batch(c)
    eye = (eye3 if eye3 is not None else torch.eye(3, device=u.device, dtype=u.dtype)).expand_as(skew_c)
    return eye + skew_c + (1.0 / denom).unsqueeze(-1) * (skew_c @ skew_c)


def _palm_orthonormal_frame(pts: torch.Tensor, eye3: torch.Tensor | None = None) -> torch.Tensor:
    """Construct smooth right-handed SO(3) palm frame from OpenPose-21 joints `[..., 21, 3]`."""
    e1_raw = 0.5 * (pts[..., 5, :] + pts[..., 9, :]) - pts[..., 0, :]
    e1_n2 = (e1_raw * e1_raw).sum(dim=-1, keepdim=True)
    e1 = e1_raw / torch.sqrt(e1_n2 + 1e-8)

    lat = pts[..., 5, :] - pts[..., 17, :]
    e3_raw = torch.linalg.cross(e1, lat, dim=-1)
    e3_n2 = (e3_raw * e3_raw).sum(dim=-1, keepdim=True)
    e3 = e3_raw / torch.sqrt(e3_n2 + 1e-8)
    e2 = torch.linalg.cross(e3, e1, dim=-1)

    frame = torch.stack([e1, e2, e3], dim=-1)
    degen = (e1_n2 < 1e-10) | (e3_n2 < 1e-10)
    eye = (eye3 if eye3 is not None else torch.eye(3, device=pts.device, dtype=pts.dtype)).expand_as(frame)
    return torch.where(degen.unsqueeze(-1), eye, frame)


def _gn_kabsch_palm_so3(
    src: torch.Tensor,
    dst: torch.Tensor,
    w: torch.Tensor,
    R_init: torch.Tensor,
    iters: int = 3,
    damping: float = 1e-3,
    eye3: torch.Tensor | None = None,
) -> torch.Tensor:
    """Damped Gauss-Newton SO(3) refinement on 6 palm landmarks (zero SVD, zero cuSOLVER)."""
    rot = R_init
    eye = (eye3 if eye3 is not None else torch.eye(3, device=src.device, dtype=src.dtype)).unsqueeze(0)
    w_n = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    mu_s = (w_n.unsqueeze(-1) * src).sum(dim=1, keepdim=True)
    mu_d = (w_n.unsqueeze(-1) * dst).sum(dim=1, keepdim=True)
    s_pts = src - mu_s
    d_pts = dst - mu_d
    s_pts = s_pts / torch.sqrt((w_n.unsqueeze(-1) * s_pts * s_pts).sum(dim=(1, 2), keepdim=True) + 1e-8)
    d_pts = d_pts / torch.sqrt((w_n.unsqueeze(-1) * d_pts * d_pts).sum(dim=(1, 2), keepdim=True) + 1e-8)

    for _ in range(iters):
        p_pts = torch.einsum("mij,mkj->mki", rot, s_pts)
        rhs = (w_n.unsqueeze(-1) * torch.linalg.cross(p_pts, d_pts, dim=-1)).sum(dim=1)
        p2 = (p_pts * p_pts).sum(dim=-1)
        tr_term = (w_n * p2).sum(dim=1).view(-1, 1, 1) * eye
        outer = torch.einsum("mk,mki,mkj->mij", w_n, p_pts, p_pts)
        hess = tr_term - outer + damping * eye
        dw = solve_3x3_closed_form(hess, rhs).clamp(-1.0, 1.0)
        rot = _rodrigues_small_safe(dw, eye3=eye3) @ rot
    return rot


def compute_mano_rest_op21(mano_module: nn.Module, device: torch.device) -> torch.Tensor:
    """Compute exact `[2, 21, 3]` rest-pose OpenPose-21 joints (`beta=0, R=I`) from `BimanualMANO`."""
    g_eye = torch.eye(3, device=device, dtype=torch.float32).view(1, 1, 3, 3).expand(1, 2, 3, 3)
    p_eye = torch.eye(3, device=device, dtype=torch.float32).view(1, 1, 1, 3, 3).expand(1, 2, 15, 3, 3)
    b_zero = torch.zeros((1, 2, 10), device=device, dtype=torch.float32)
    with torch.no_grad():
        return mano_module(g_eye, p_eye, b_zero)[0].float()


@torch.amp.autocast("cuda", enabled=False)
def differentiable_swing_ik(
    X_obs: torch.Tensor,
    J_rest: torch.Tensor,
    w_joints: torch.Tensor | None = None,
    gn_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-invariant, SVD-free differentiable closed-form Swing-IK for bimanual MANO.

    Args:
        X_obs: `[B, T, 2, 21, 3]` queried 3D OpenPose-21 hand joints (raw or metric).
        J_rest: `[2, 21, 3]` rest-pose MANO OpenPose-21 joints (`beta=0, R=I`).
        w_joints: Optional `[B, T, 2, 21]` per-joint visibility/confidence weights.
        gn_iters: Number of damped Gauss-Newton wrist refinement steps (default 3).

    Returns:
        `(global_R [B, T, 2, 3, 3], pose_R [B, T, 2, 15, 3, 3])` in float32.
    """
    B, T, S, _, _ = X_obs.shape
    if S != 2:
        raise ValueError(f"Expected 2 hand sides, got shape {tuple(X_obs.shape)}")
    M = B * T * 2
    device = X_obs.device

    x_f = X_obs.float().reshape(B * T, 2, 21, 3)
    j_r = J_rest.to(device=device, dtype=torch.float32)
    w_f = (
        w_joints.float().reshape(B * T, 2, 21).clamp(min=0.05)
        if w_joints is not None
        else torch.ones((B * T, 2, 21), device=device, dtype=torch.float32)
    )

    bufs = _get_ik_buffers(device)
    eye3 = bufs["eye3"]
    palm_idx = bufs["palm"]

    f_rest = _palm_orthonormal_frame(j_r, eye3=eye3)
    f_obs = _palm_orthonormal_frame(x_f, eye3=eye3)
    r_init = torch.einsum("nsij,skj->nsik", f_obs, f_rest).reshape(M, 3, 3)

    src_palm = j_r.index_select(1, palm_idx).unsqueeze(0).expand(B * T, -1, -1, -1).reshape(M, 6, 3)
    dst_palm = (x_f - x_f[..., 0:1, :]).index_select(2, palm_idx).reshape(M, 6, 3)
    w_palm = w_f.index_select(2, palm_idx).reshape(M, 6)
    g_rot = _gn_kabsch_palm_so3(src_palm, dst_palm, w_palm, r_init, iters=gn_iters, eye3=eye3).reshape(B * T, 2, 3, 3)

    r_cum = g_rot.unsqueeze(2).expand(B * T, 2, 5, 3, 3)
    p_levels: list[torch.Tensor] = []
    for src_k, dst_k in (("l0_s", "l0_d"), ("l1_s", "l1_d"), ("l2_s", "l2_d")):
        src_i, dst_i = bufs[src_k], bufs[dst_k]
        v_rest = (j_r.index_select(1, dst_i) - j_r.index_select(1, src_i)).unsqueeze(0).expand(B * T, -1, -1, -1)
        v_obs = x_f.index_select(2, dst_i) - x_f.index_select(2, src_i)
        v_obs_parent = torch.einsum("nsfji,nsfj->nsfi", r_cum, v_obs)
        r_loc = _algebraic_align_vec(v_rest, v_obs_parent, eye3=eye3)
        p_levels.append(r_loc)
        r_cum = r_cum @ r_loc

    p_rot = torch.stack(p_levels, dim=3).reshape(B, T, 2, 15, 3, 3)
    return g_rot.reshape(B, T, 2, 3, 3), p_rot


@torch.amp.autocast("cuda", enabled=False)
def differentiable_weighted_kabsch_se3(
    src_pts: torch.Tensor,
    dst_pts: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Differentiable weighted Kabsch SVD solver returning `T_dst_src [B, 4, 4]` in SE(3)."""
    src = src_pts.float()
    dst = dst_pts.float()
    w = weights.float().clamp(min=0.0)
    w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    w_norm = (w / w_sum).unsqueeze(-1)

    mu_s = (w_norm * src).sum(dim=1, keepdim=True)
    mu_d = (w_norm * dst).sum(dim=1, keepdim=True)
    x_c = src - mu_s
    y_c = dst - mu_d

    cov = (y_c * w_norm).transpose(1, 2) @ x_c
    cov = cov + 1e-6 * torch.eye(3, device=cov.device, dtype=torch.float32).unsqueeze(0)
    u, _, vh = torch.linalg.svd(cov)

    det_sign = torch.linalg.det(u @ vh).sign()
    det_sign = torch.where(det_sign == 0, torch.ones_like(det_sign), det_sign)
    eye_fix = torch.eye(3, device=cov.device, dtype=torch.float32).unsqueeze(0).repeat(cov.shape[0], 1, 1)
    eye_fix[:, 2, 2] = det_sign

    rot = u @ eye_fix @ vh
    trans = mu_d.squeeze(1) - (rot @ mu_s.transpose(1, 2)).squeeze(-1)

    t_mat = torch.eye(4, device=cov.device, dtype=torch.float32).unsqueeze(0).repeat(cov.shape[0], 1, 1)
    t_mat[:, :3, :3] = rot
    t_mat[:, :3, 3] = trans
    return t_mat


@torch.amp.autocast("cuda", enabled=False)
def horn_3x3_to_rotmat(M: torch.Tensor, num_squarings: int = 14, eye4: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-cuSOLVER Horn (1987) 4x4 quaternion eigensolver via shifted matrix squaring (`< 1e-6` vs SVD)."""
    B = M.shape[0]
    sxx, sxy, sxz = M[:, 0, 0], M[:, 0, 1], M[:, 0, 2]
    syx, syy, syz = M[:, 1, 0], M[:, 1, 1], M[:, 1, 2]
    szx, szy, szz = M[:, 2, 0], M[:, 2, 1], M[:, 2, 2]

    n_mat = torch.stack(
        [
            torch.stack([sxx + syy + szz, syz - szy, szx - sxz, sxy - syx], dim=-1),
            torch.stack([syz - szy, sxx - syy - szz, sxy + syx, szx + sxz], dim=-1),
            torch.stack([szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy], dim=-1),
            torch.stack([sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz], dim=-1),
        ],
        dim=1,
    )

    rho = torch.sqrt((n_mat * n_mat).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12))
    e4 = torch.eye(4, device=M.device, dtype=torch.float32).unsqueeze(0) if eye4 is None else eye4
    a_mat = n_mat + (rho + 1e-6) * e4
    a_mat = a_mat * torch.rsqrt((a_mat * a_mat).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12))

    for _ in range(num_squarings):
        a_mat = torch.bmm(a_mat, a_mat)
        a_mat = a_mat * torch.rsqrt((a_mat * a_mat).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-24))

    best_col = (a_mat * a_mat).sum(dim=1).argmax(dim=-1)
    quat = a_mat.gather(2, best_col.view(B, 1, 1).expand(B, 4, 1)).squeeze(-1)
    quat = F.normalize(quat, dim=-1, eps=1e-12)
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]

    r0 = torch.stack([1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)], dim=-1)
    r1 = torch.stack([2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)], dim=-1)
    r2 = torch.stack([2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)], dim=-1)
    return torch.stack([r0, r1, r2], dim=1)


@torch.amp.autocast("cuda", enabled=False)
def fast_weighted_kabsch_se3(
    src: torch.Tensor,
    dst: torch.Tensor,
    weights: torch.Tensor,
    horn_rot_fn: Any = None,
    eye4: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-Graph-native Horn (1987) weighted Kabsch SE(3) solver (zero cuSOLVER, zero CPU sync)."""
    src_f = src.float()
    dst_f = dst.float()
    w = weights.float().clamp(min=0.0)
    w_norm = (w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).unsqueeze(-1)

    mu_s = (w_norm * src_f).sum(dim=1, keepdim=True)
    mu_d = (w_norm * dst_f).sum(dim=1, keepdim=True)
    x_c = src_f - mu_s
    y_c = dst_f - mu_d

    m_mat = (x_c * w_norm).transpose(1, 2) @ y_c
    rot = horn_rot_fn(m_mat) if horn_rot_fn is not None else horn_3x3_to_rotmat(m_mat, eye4=eye4)

    B = src_f.shape[0]
    trans = mu_d.squeeze(1) - (rot @ mu_s.transpose(1, 2)).squeeze(-1)
    top = torch.cat([rot, trans.unsqueeze(-1)], dim=-1)
    bot = (
        torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device=src_f.device, dtype=torch.float32)
        if eye4 is None
        else eye4[:, 3:4, :]
    ).expand(B, 1, 4)
    return torch.cat([top, bot], dim=1)
