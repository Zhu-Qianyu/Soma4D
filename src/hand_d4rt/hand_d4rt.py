"""HandD4RT (Pure Version 1): Minimal, Essence-First Unification of D4RT Point Querying, MANO, and Static-Point Pose Fitting.

Core Design (Zero camera regression head, Zero extra trunk layers, 1.45M new params):
1. Semantic Hand Point Queries:
   42 learnable joint tokens `[2, 21, 1280]` query the native Open-D4RT 8-layer Cross-Attention Decoder
   for any `(t_tgt, t_cam)` pair to directly output:
   - 3D joint coordinates relative to camera `t_cam` (`heads.xyz_head`)
   - 2D pixel coordinates `(u, v)` on image `t_tgt` (`heads.uv_head` -> "which pixel is it?")
   Followed by a 0-extra-parameter native D4RT local 9x9 RGB patch refinement at the discovered `(u, v)`.
2. Forced Static-Point Camera Pose Fitting:
   Queries an 8x8 pixel grid per frame in both self-camera `t_cam = t` and reference camera `t_cam = t_ref`,
   automatically masks out dynamic hand regions around the discovered hand 2D pixels, and solves
   camera pose `T_{ref <- t} in SE(3)` strictly via differentiable weighted Kabsch SVD.
3. MANO 2D-Image / 3D-Geometry / Metric-Scale Unification:
   - Closed-form intrinsics `K_hat` solved directly from `(xyz_3d, uv_2d)` projective consistency.
   - Global metric scale `s_metric` locked by matching physical MANO anatomical bone lengths
     against D4RT-queried 3D hand bone lengths.
   - Closed-form 3x3 linear solve unifying MANO wrist 3D position with both 2D pixel rays and 3D queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .d4rt_backbone import PretrainedOpenD4RT
from .mano_layer import BimanualMANO


OPENPOSE21_PARENTS: tuple[int, ...] = (
    0,
    0, 1, 2, 3,
    0, 5, 6, 7,
    0, 9, 10, 11,
    0, 13, 14, 15,
    0, 17, 18, 19,
)


def rot6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    orig_dtype = d6.dtype
    x = d6.float()
    a1, a2 = x[..., :3], x[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-7)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-7)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1).to(orig_dtype)


@torch.amp.autocast("cuda", enabled=False)
def differentiable_weighted_kabsch_se3(
    src_pts: torch.Tensor,
    dst_pts: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Differentiable weighted rigid SE(3) fitting mapping `src_pts` [N, M, 3] -> `dst_pts` [N, M, 3]."""
    P = src_pts.float()
    Q = dst_pts.float()
    w = weights.float().clamp(min=1e-5)
    w_norm = (w / w.sum(dim=-1, keepdim=True).clamp(min=1e-5)).unsqueeze(-1)  # [N, M, 1]

    mu_p = (P * w_norm).sum(dim=1, keepdim=True)  # [N, 1, 3]
    mu_q = (Q * w_norm).sum(dim=1, keepdim=True)
    p_c = P - mu_p
    q_c = Q - mu_q

    H = torch.einsum("nmi,nmj->nij", p_c * w_norm, q_c)
    eps_diag = torch.diag(torch.tensor([1e-5, 2e-5, 3e-5], device=P.device, dtype=torch.float32))
    H_reg = H + eps_diag.unsqueeze(0)
    if H_reg.requires_grad:
        H_reg.register_hook(lambda g: torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0).clamp(-5.0, 5.0))

    U, _, Vh = torch.linalg.svd(H_reg)
    V = Vh.transpose(-1, -2)
    Ut = U.transpose(-1, -2)

    det = torch.linalg.det(V @ Ut)
    ones = torch.ones_like(det)
    sign = torch.where(det < 0.0, -ones, ones)
    S_fix = torch.zeros_like(H_reg)
    S_fix[:, 0, 0] = 1.0
    S_fix[:, 1, 1] = 1.0
    S_fix[:, 2, 2] = sign

    R = V @ S_fix @ Ut  # [N, 3, 3]
    t = mu_q.squeeze(1) - (R @ mu_p.squeeze(1).unsqueeze(-1)).squeeze(-1)  # [N, 3]

    T = torch.zeros((P.shape[0], 4, 4), device=P.device, dtype=torch.float32)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    T[:, 3, 3] = 1.0
    return T


@torch.amp.autocast("cuda", enabled=False)
def estimate_intrinsics_from_queries(
    xyz_cam: torch.Tensor,
    uv_norm: torch.Tensor,
    weights: torch.Tensor,
    aspect_ratio: torch.Tensor | None,
    image_hw: tuple[int, int] = (256, 256),
) -> torch.Tensor:
    """Closed-form scale-invariant focal length solver from D4RT `(xyz_3d, uv_2d)` pairs."""
    B = xyz_cam.shape[0]
    H, W = image_hw
    cx, cy = (W - 1.0) * 0.5, (H - 1.0) * 0.5

    X = xyz_cam[..., 0].float()
    Y = xyz_cam[..., 1].float()
    Z = xyz_cam[..., 2].float()
    valid_z = (Z > 0.08).float()
    Z_safe = Z.clamp(min=0.08)

    rx = (X / Z_safe).clamp(-3.0, 3.0)
    ry = (Y / Z_safe).clamp(-3.0, 3.0)
    du = uv_norm[..., 0].float() * float(W - 1) - cx
    dv = uv_norm[..., 1].float() * float(H - 1) - cy

    w = weights.float() * valid_z

    if aspect_ratio is None:
        ar = torch.ones((B,), device=xyz_cam.device, dtype=torch.float32)
    else:
        ar = aspect_ratio.float().to(xyz_cam.device).reshape(B).clamp(0.5, 2.5)
    fx_prior = torch.full((B,), float(W) * 0.60, device=xyz_cam.device, dtype=torch.float32)
    fy_prior = fx_prior * ar
    lam = 0.05

    num_x = (w * rx * du).sum(dim=-1) + lam * fx_prior
    den_x = (w * rx * rx).sum(dim=-1) + lam
    num_y = (w * ry * dv).sum(dim=-1) + lam * fy_prior
    den_y = (w * ry * ry).sum(dim=-1) + lam

    fx = (num_x / den_x.clamp(min=1e-6)).clamp(50.0, 750.0)
    fy = (num_y / den_y.clamp(min=1e-6)).clamp(50.0, 750.0)

    K = torch.zeros((B, 3, 3), device=xyz_cam.device, dtype=torch.float32)
    K[:, 0, 0] = fx
    K[:, 1, 1] = fy
    K[:, 0, 2] = cx
    K[:, 1, 2] = cy
    K[:, 2, 2] = 1.0
    return K


@torch.amp.autocast("cuda", enabled=False)
def unify_mano_wrist_2d_3d(
    j_mano_local: torch.Tensor,
    xyz_query_metric: torch.Tensor,
    uv_query_norm: torch.Tensor,
    K_px: torch.Tensor,
    joint_weights: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
    lambda_3d: float = 0.25,
) -> torch.Tensor:
    """Closed-form 3x3 linear solve unifying MANO local skeleton with BOTH:
    1) 2D pixel rays `(uv_query_norm, K_px)` discovered by D4RT `uv_head`
    2) Metric 3D joint positions `xyz_query_metric` discovered by D4RT `xyz_head`
    """
    H, W = image_hw
    J = j_mano_local.float()
    Xq = xyz_query_metric.float()
    uv = uv_query_norm.float()
    wj = joint_weights.float().clamp(min=1e-3)

    fx = K_px[:, 0, 0].view(-1, 1, 1, 1).clamp(min=30.0)
    fy = K_px[:, 1, 1].view(-1, 1, 1, 1).clamp(min=30.0)
    cx = K_px[:, 0, 2].view(-1, 1, 1, 1)
    cy = K_px[:, 1, 2].view(-1, 1, 1, 1)

    rx = ((uv[..., 0] * float(W - 1) - cx) / fx).clamp(-2.5, 2.5)
    ry = ((uv[..., 1] * float(H - 1) - cy) / fy).clamp(-2.5, 2.5)

    ones = torch.ones_like(rx)
    zeros = torch.zeros_like(rx)
    Ax = torch.stack([ones, zeros, -rx], dim=-1)  # [..., 21, 3]
    Ay = torch.stack([zeros, ones, -ry], dim=-1)
    bx = rx * J[..., 2] - J[..., 0]
    by = ry * J[..., 2] - J[..., 1]

    A_ray = torch.cat([Ax, Ay], dim=-2)           # [..., 42, 3]
    b_ray = torch.cat([bx, by], dim=-1)           # [..., 42]
    w_ray = torch.cat([wj, wj], dim=-1).unsqueeze(-1)

    Aw = A_ray * w_ray
    AtWA = A_ray.transpose(-1, -2) @ Aw           # [..., 3, 3]
    AtWb = (Aw.transpose(-1, -2) @ b_ray.unsqueeze(-1)).squeeze(-1)  # [..., 3]

    delta_3d = Xq - J                             # [..., 21, 3]
    w3_sum = (lambda_3d * wj).sum(dim=-1)         # [...]
    rhs_3d = (lambda_3d * wj.unsqueeze(-1) * delta_3d).sum(dim=-2)  # [..., 3]

    eye3 = torch.eye(3, device=J.device, dtype=torch.float32).view(1, 1, 1, 3, 3)
    lhs = AtWA + (w3_sum.unsqueeze(-1).unsqueeze(-1) + 1e-3) * eye3
    rhs = AtWb + rhs_3d + 1e-3 * Xq[..., 0, :]

    t_sol = torch.linalg.solve(lhs, rhs)
    tz = t_sol[..., 2].clamp(0.08, 3.0)
    tx = t_sol[..., 0].clamp(-2.5, 2.5)
    ty = t_sol[..., 1].clamp(-2.5, 2.5)
    return torch.stack([tx, ty, tz], dim=-1)


@dataclass
class HandD4RTConfig:
    clip_frames: int = 32
    image_hw: tuple[int, int] = (256, 256)
    static_grid_size: int = 8          # 8x8 = 64 static grid points per frame for Kabsch pose fitting
    refine_hand_with_rgb_patch: bool = True
    use_grad_ckpt: bool = True
    mano_dir: str | None = None


class HandD4RT(nn.Module):
    """Minimal D4RT-Native Hand-Query & Static-Point Camera Fitting Model (Pure Version 1)."""

    def __init__(self, cfg: HandD4RTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HandD4RTConfig()
        D = 1280

        # 1. Exact 627-tensor Pretrained Open-D4RT Backbone (0 structural changes!)
        self.d4rt = PretrainedOpenD4RT(clip_frames=self.cfg.clip_frames, use_grad_ckpt=self.cfg.use_grad_ckpt)

        # 2. Semantic Hand Point Queries: 2 sides (Left=0, Right=1) x 21 OpenPose/MANO joints
        self.hand_joint_embed = nn.Parameter(torch.randn(2, 21, D) * 0.02)

        # 3. Minimal MANO Parameter Readout from the 21 queried hand tokens + queried 3D local geometry
        self.mano = BimanualMANO(mano_dir=self.cfg.mano_dir)
        self.mano_mlp = nn.Sequential(
            nn.Linear(D * 2 + 63, 512),
            nn.GELU(),
            nn.Linear(512, 16 * 6 + 10 + 1),  # 16x 6D rotations (96) + 10 beta + 1 hand_exists logit = 107
        )
        self._init_mano_mlp()

    def _init_mano_mlp(self) -> None:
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
        discovered_uv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build `[B, T * 42, 1280]` semantic hand point query tokens for `(t_tgt, t_cam)`."""
        qe = self.d4rt.query_embedder
        dtype = qe.uv_proj.weight.dtype
        B, Tq = t_tgt.shape

        tt = t_tgt.clamp(0, qe.max_frames - 1)
        tc = t_cam.clamp(0, qe.max_frames - 1)
        t_emb = (qe.t_src_embed(tt) + qe.t_tgt_embed(tt) + qe.t_cam_embed(tc)).view(B, Tq, 1, 1, -1)
        h_id = self.hand_joint_embed.to(dtype).view(1, 1, 2, 21, -1)
        tok = h_id + t_emb  # [B, Tq, 2, 21, D]

        if discovered_uv is not None:
            uv_flat = discovered_uv.reshape(B, Tq * 42, 2)
            u_f = uv_flat[..., 0].clamp(0.0, 1.0)
            v_f = uv_flat[..., 1].clamp(0.0, 1.0)
            t_src_flat = tt.repeat_interleave(42, dim=1)
            uv_tok = qe.uv_proj(qe.uv_encoder(torch.stack([u_f, v_f], dim=-1)).to(dtype))
            patches = qe._extract_local_patches(video, u_f, v_f, t_src_flat).to(dtype)
            visual_tok = (uv_tok + qe.patch_proj(patches)).view(B, Tq, 2, 21, -1)
            tok = tok + visual_tok

        return qe.out_norm(tok.reshape(B, Tq * 42, -1))

    def query_hands(
        self,
        video: torch.Tensor,
        memory: torch.Tensor,
        t_tgt: torch.Tensor,
        t_cam: torch.Tensor,
        discovered_uv: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Query all 42 hand joints at `t_tgt` relative to camera `t_cam`."""
        B, Tq = t_tgt.shape
        q_tok = self.build_hand_queries(video, t_tgt, t_cam, discovered_uv=discovered_uv)
        dec = self.d4rt.decoder(q_tok, memory)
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
        extra_scene_queries: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Full unified forward pass on a `[B, T, 3, H, W]` clip."""
        B, T, _, H, W = video.shape
        device = video.device

        # 1. Pretrained Open-D4RT Video Encoder -> Scene Memory [B, N_mem, 1280]
        memory = self.d4rt.encode_video(video, aspect_ratio=aspect_ratio)

        t_all = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
        t_ref = torch.full((B, T), int(ref_cam_idx), device=device, dtype=torch.long)

        # 2. Hand Semantic Point Queries:
        h_cam_p1 = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, discovered_uv=None)
        if self.cfg.refine_hand_with_rgb_patch:
            uv_seed = h_cam_p1["uv_2d"]
            h_cam = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, discovered_uv=uv_seed)
            h_ref = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_ref, discovered_uv=uv_seed)
        else:
            h_cam = h_cam_p1
            h_ref = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_ref, discovered_uv=None)

        # 3. Static Grid Queries for Forced Static-Point Camera Pose Fitting (GxG per frame)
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
        q_stat_both = torch.cat([q_stat_self, q_stat_ref], dim=1)  # [B, 2 * T * Ng, 1280]
        stat_out = self.d4rt.heads(self.d4rt.decoder(q_stat_both, memory))

        n_half = T * Ng
        P_self_raw = stat_out["xyz_3d"][:, :n_half].float().reshape(B, T, Ng, 3)
        P_ref_raw = stat_out["xyz_3d"][:, n_half:].float().reshape(B, T, Ng, 3)
        conf_self = torch.sigmoid(stat_out["confidence"][:, :n_half].float()).reshape(B, T, Ng)
        conf_ref = torch.sigmoid(stat_out["confidence"][:, n_half:].float()).reshape(B, T, Ng)
        disp_self = stat_out["displacement"][:, :n_half].float().reshape(B, T, Ng, 3)

        # 4. Read out MANO Articulation & Shape from the 21 queried hand tokens
        h_dec = h_cam["decoded"]           # [B, T, 2, 21, 1280]
        X_q_cam_raw = h_cam["xyz_3d"]      # [B, T, 2, 21, 3]
        X_q_ref_raw = h_ref["xyz_3d"]      # [B, T, 2, 21, 3]
        uv_q = h_cam["uv_2d"]              # [B, T, 2, 21, 2]
        j_vis = torch.sigmoid(h_cam["vis_logits"]) * torch.sigmoid(h_cam["conf_logits"])  # [B, T, 2, 21]

        X_rel = X_q_cam_raw - X_q_cam_raw[..., 0:1, :]
        rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
        X_rel_norm = (X_rel / rms).reshape(B, T, 2, 63).to(h_dec.dtype)

        mano_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], X_rel_norm], dim=-1)  # [B, T, 2, 2623]
        mano_raw = self.mano_mlp(mano_in).float()                                         # [B, T, 2, 107]

        g_R = rot6d_to_matrix(mano_raw[..., :6])                         # [B, T, 2, 3, 3]
        p_R = rot6d_to_matrix(mano_raw[..., 6:96].reshape(B, T, 2, 15, 6))  # [B, T, 2, 15, 3, 3]
        beta_per_t = 3.0 * torch.tanh(mano_raw[..., 96:106])             # [B, T, 2, 10]
        hand_exist_logits = mano_raw[..., 106]                           # [B, T, 2]
        hand_prob = torch.sigmoid(hand_exist_logits)                     # [B, T, 2]

        w_beta = (hand_prob + 1e-3).unsqueeze(-1)
        betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)  # [B, 2, 10]
        j_mano_local = self.mano(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()  # [B, T, 2, 21, 3]

        # 5. Closed-Form Intrinsics `K_hat` from `(xyz_3d, uv_2d)` Projective Self-Consistency
        uv_stat = torch.stack([u_grid, v_grid], dim=-1).view(B, T, Ng, 2)
        all_xyz_for_K = torch.cat([P_self_raw.reshape(B, -1, 3), X_q_cam_raw.reshape(B, -1, 3)], dim=1)
        all_uv_for_K = torch.cat([uv_stat.reshape(B, -1, 2), uv_q.reshape(B, -1, 2)], dim=1)
        w_hand_K = (hand_prob.unsqueeze(-1) * j_vis).reshape(B, -1)
        all_w_for_K = torch.cat([conf_self.reshape(B, -1), w_hand_K], dim=1)
        K_hat = estimate_intrinsics_from_queries(all_xyz_for_K, all_uv_for_K, all_w_for_K, aspect_ratio, self.cfg.image_hw)

        # 6. Global Metric Scale Unification: Lock D4RT 3D field scale to physical MANO bone lengths!
        parents = list(OPENPOSE21_PARENTS)[1:]
        len_mano = (j_mano_local[..., 1:, :] - j_mano_local[..., parents, :]).norm(dim=-1).clamp(min=1e-3)
        len_d4rt = (X_q_cam_raw[..., 1:, :] - X_q_cam_raw[..., parents, :]).norm(dim=-1).clamp(min=1e-3)
        log_bone_ratio = torch.log(len_mano / len_d4rt).clamp(-1.0, 1.0)
        w_bone = (hand_prob.unsqueeze(-1) * j_vis[..., 1:]).clamp(min=0.0)
        log_s = (w_bone * log_bone_ratio).sum(dim=(1, 2, 3)) / (w_bone.sum(dim=(1, 2, 3)) + 0.5)
        s_metric = torch.exp(log_s.clamp(-0.8, 0.8))

        s5 = s_metric.view(B, 1, 1, 1, 1)
        s4 = s_metric.view(B, 1, 1, 1)
        X_q_cam_metric = X_q_cam_raw * s5
        X_q_ref_metric = X_q_ref_raw * s5
        P_self_metric = P_self_raw * s4
        P_ref_metric = P_ref_raw * s4

        # 7. Unify MANO 3D Position & 2D Pixel Projection via Closed-Form 3x3 Solve
        w_joint_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
        t_wrist_cam = unify_mano_wrist_2d_3d(
            j_mano_local=j_mano_local,
            xyz_query_metric=X_q_cam_metric,
            uv_query_norm=uv_q,
            K_px=K_hat,
            joint_weights=w_joint_unify,
            image_hw=self.cfg.image_hw,
        )  # [B, T, 2, 3]
        j_mano_cam = j_mano_local + t_wrist_cam.unsqueeze(-2)  # [B, T, 2, 21, 3]

        fx = K_hat[:, 0, 0].view(B, 1, 1, 1)
        fy = K_hat[:, 1, 1].view(B, 1, 1, 1)
        cx = K_hat[:, 0, 2].view(B, 1, 1, 1)
        cy = K_hat[:, 1, 2].view(B, 1, 1, 1)
        z_m = j_mano_cam[..., 2].clamp(min=0.05)
        u_mano = (fx * (j_mano_cam[..., 0] / z_m) + cx) / float(W - 1)
        v_mano = (fy * (j_mano_cam[..., 1] / z_m) + cy) / float(H - 1)
        uv_mano = torch.stack([u_mano, v_mano], dim=-1)  # [B, T, 2, 21, 2]

        # 8. FORCED Static-Point Camera Pose Fitting (NO camera regression head!)
        grid_xy = uv_stat.unsqueeze(3)                        # [B, T, Ng, 1, 2]
        hand_xy = uv_q.reshape(B, T, 1, 42, 2)                # [B, T, 1, 42, 2]
        dist2 = ((grid_xy - hand_xy) ** 2).sum(dim=-1)        # [B, T, Ng, 42]
        h_vis_42 = (hand_prob.unsqueeze(-1) * j_vis).reshape(B, T, 1, 42)
        hand_prox = (torch.exp(-dist2 / (2.0 * 0.06 ** 2)) * h_vis_42).max(dim=-1).values
        no_hand_mask = (1.0 - hand_prox).clamp(0.02, 1.0)

        pos_depth_gate = ((P_self_metric[..., 2] > 0.08) & (P_ref_metric[..., 2].abs() < 40.0)).float()
        static_motion_gate = torch.exp(-2.0 * disp_self.norm(dim=-1))
        w_static = (no_hand_mask * conf_self * conf_ref * static_motion_gate * pos_depth_gate) + 1e-4

        T_wc_fitted = differentiable_weighted_kabsch_se3(
            src_pts=P_self_metric.reshape(B * T, Ng, 3),
            dst_pts=P_ref_metric.reshape(B * T, Ng, 3),
            weights=w_static.reshape(B * T, Ng),
        ).view(B, T, 4, 4)

        eye4 = torch.eye(4, device=device, dtype=torch.float32).expand(B, 4, 4)
        T_wc = T_wc_fitted.clone()
        T_wc[:, ref_cam_idx] = eye4

        R_wc = T_wc[:, :, :3, :3].unsqueeze(2)                # [B, T, 1, 3, 3]
        t_wc = T_wc[:, :, :3, 3].unsqueeze(2).unsqueeze(3)    # [B, T, 1, 1, 3]
        j_mano_world = (j_mano_cam @ R_wc.transpose(-1, -2)) + t_wc  # [B, T, 2, 21, 3]

        out: dict[str, Any] = {
            "query_xyz_cam": X_q_cam_metric,
            "query_xyz_ref": X_q_ref_metric,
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
            "T_wc": T_wc,
            "static_pts_self": P_self_metric,
            "static_pts_ref": P_ref_metric,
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
            sq_raw = self.d4rt.heads(self.d4rt.decoder(sq_tok, memory))
            out["scene_query_xyz"] = sq_raw["xyz_3d"].float() * s_metric.view(B, 1, 1)
            out["scene_query_uv"] = sq_raw["uv_2d"].float()
            out["_aux_zero"] = out["_aux_zero"] + 0.0 * sum(v.mean() for v in sq_raw.values())

        return out
