#!/usr/bin/env python3
"""Apples-to-Apples Visibility-Regime Evaluation comparing Version 1 (exp1_hand_query) vs Version 2 (exp2_invisible_10k).

Evaluates on identical deterministic clips (`clips_per_ds=16`, `seed=777`) across `h2o`, `hot3d`, `arctic`, `ace`:
1. Exact `train_log.jsonl` clip-averaged metrics: `q_2d_px`, `mano_2d_px`, `off_2d_px` (MANO & Query), `mano_cam_mm`, `mano_world_mm`, `part_3d_mm` (<21 joints in frame).
2. Fine-grained per-hand visibility regime breakdown:
   - `full_in`  (21/21 joints inside [0,1]^2)
   - `half_out` (1..20 joints inside [0,1]^2 — partial hand / off-screen wrist)
   - `zero_in`  (0/21 joints inside [0,1]^2 — completely out-of-frame hand)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.d4rt_backbone import PretrainedOpenD4RT
from hand_d4rt.dataset import HandD4RTClipDataset
from hand_d4rt.hand_d4rt import (
    HandD4RT as HandD4RTV2,
    HandD4RTConfig,
    OPENPOSE21_PARENTS,
    differentiable_weighted_kabsch_se3,
    estimate_intrinsics_from_queries,
    rot6d_to_matrix,
)
from hand_d4rt.losses import compute_hand_d4rt_loss
from hand_d4rt.mano_layer import BimanualMANO


@torch.amp.autocast("cuda", enabled=False)
def unify_mano_wrist_v1(
    j_mano_local: torch.Tensor,
    xyz_query_metric: torch.Tensor,
    uv_query_norm: torch.Tensor,
    K_px: torch.Tensor,
    joint_weights: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
    lambda_3d: float = 0.25,
) -> torch.Tensor:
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
    Ax = torch.stack([ones, zeros, -rx], dim=-1)
    Ay = torch.stack([zeros, ones, -ry], dim=-1)
    bx = rx * J[..., 2] - J[..., 0]
    by = ry * J[..., 2] - J[..., 1]

    A_ray = torch.cat([Ax, Ay], dim=-2)
    b_ray = torch.cat([bx, by], dim=-1)
    w_ray = torch.cat([wj, wj], dim=-1).unsqueeze(-1)

    Aw = A_ray * w_ray
    AtWA = A_ray.transpose(-1, -2) @ Aw
    AtWb = (Aw.transpose(-1, -2) @ b_ray.unsqueeze(-1)).squeeze(-1)

    delta_3d = Xq - J
    w3_sum = (lambda_3d * wj).sum(dim=-1)
    rhs_3d = (lambda_3d * wj.unsqueeze(-1) * delta_3d).sum(dim=-2)

    eye3 = torch.eye(3, device=J.device, dtype=torch.float32).view(1, 1, 1, 3, 3)
    lhs = AtWA + (w3_sum.unsqueeze(-1).unsqueeze(-1) + 1e-3) * eye3
    rhs = AtWb + rhs_3d + 1e-3 * Xq[..., 0, :]

    t_sol = torch.linalg.solve(lhs, rhs)
    tz = t_sol[..., 2].clamp(0.08, 3.0)
    tx = t_sol[..., 0].clamp(-2.5, 2.5)
    ty = t_sol[..., 1].clamp(-2.5, 2.5)
    return torch.stack([tx, ty, tz], dim=-1)


class HandD4RTV1(nn.Module):
    """Exact Version 1 (`exp1_hand_query`) model architecture for strict=True checkpoint loading."""

    def __init__(self, cfg: HandD4RTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = 1280
        self.d4rt = PretrainedOpenD4RT(clip_frames=self.cfg.clip_frames, use_grad_ckpt=False)
        self.hand_joint_embed = nn.Parameter(torch.randn(2, 21, D) * 0.02)
        self.mano = BimanualMANO(mano_dir=self.cfg.mano_dir)
        self.mano_mlp = nn.Sequential(
            nn.Linear(D * 2 + 63, 512),
            nn.GELU(),
            nn.Linear(512, 16 * 6 + 10 + 1),
        )

    def build_hand_queries(
        self,
        video: torch.Tensor,
        t_tgt: torch.Tensor,
        t_cam: torch.Tensor,
        discovered_uv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qe = self.d4rt.query_embedder
        dtype = qe.uv_proj.weight.dtype
        B, Tq = t_tgt.shape
        tt = t_tgt.clamp(0, qe.max_frames - 1)
        tc = t_cam.clamp(0, qe.max_frames - 1)
        t_emb = (qe.t_src_embed(tt) + qe.t_tgt_embed(tt) + qe.t_cam_embed(tc)).view(B, Tq, 1, 1, -1)
        h_id = self.hand_joint_embed.to(dtype).view(1, 1, 2, 21, -1)
        tok = h_id + t_emb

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
    ) -> dict[str, Any]:
        B, T, _, H, W = video.shape
        device = video.device
        memory = self.d4rt.encode_video(video, aspect_ratio=aspect_ratio)
        t_all = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
        t_ref = torch.full((B, T), int(ref_cam_idx), device=device, dtype=torch.long)

        h_cam_p1 = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, discovered_uv=None)
        uv_seed = h_cam_p1["uv_2d"]
        h_cam = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, discovered_uv=uv_seed)
        h_ref = self.query_hands(video, memory, t_tgt=t_all, t_cam=t_ref, discovered_uv=uv_seed)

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
        stat_out = self.d4rt.heads(self.d4rt.decoder(torch.cat([q_stat_self, q_stat_ref], dim=1), memory))

        n_half = T * Ng
        P_self_raw = stat_out["xyz_3d"][:, :n_half].float().reshape(B, T, Ng, 3)
        P_ref_raw = stat_out["xyz_3d"][:, n_half:].float().reshape(B, T, Ng, 3)
        conf_self = torch.sigmoid(stat_out["confidence"][:, :n_half].float()).reshape(B, T, Ng)
        conf_ref = torch.sigmoid(stat_out["confidence"][:, n_half:].float()).reshape(B, T, Ng)
        disp_self = stat_out["displacement"][:, :n_half].float().reshape(B, T, Ng, 3)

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

        uv_stat = torch.stack([u_grid, v_grid], dim=-1).view(B, T, Ng, 2)
        all_xyz_for_K = torch.cat([P_self_raw.reshape(B, -1, 3), X_q_cam_raw.reshape(B, -1, 3)], dim=1)
        all_uv_for_K = torch.cat([uv_stat.reshape(B, -1, 2), uv_q.reshape(B, -1, 2)], dim=1)
        w_hand_K = (hand_prob.unsqueeze(-1) * j_vis).reshape(B, -1)
        all_w_for_K = torch.cat([conf_self.reshape(B, -1), w_hand_K], dim=1)
        # Note: exp1 used fx_prior=0.60, lam=0.05, clamp(50, 750), rx clamp(-3,3) - negligible difference, use exact exp1 formula:
        B_k = all_xyz_for_K.shape[0]
        cx_0, cy_0 = (W - 1.0) * 0.5, (H - 1.0) * 0.5
        X_k, Y_k, Z_k = all_xyz_for_K[..., 0].float(), all_xyz_for_K[..., 1].float(), all_xyz_for_K[..., 2].float()
        vz = (Z_k > 0.08).float()
        Zs = Z_k.clamp(min=0.08)
        rx_k = (X_k / Zs).clamp(-3.0, 3.0)
        ry_k = (Y_k / Zs).clamp(-3.0, 3.0)
        du_k = all_uv_for_K[..., 0].float() * float(W - 1) - cx_0
        dv_k = all_uv_for_K[..., 1].float() * float(H - 1) - cy_0
        wk = all_w_for_K.float() * vz
        ar = torch.ones((B_k,), device=device) if aspect_ratio is None else aspect_ratio.float().to(device).reshape(B_k).clamp(0.5, 2.5)
        fx_p = torch.full((B_k,), float(W) * 0.60, device=device)
        fy_p = fx_p * ar
        fx_h = (((wk * rx_k * du_k).sum(-1) + 0.05 * fx_p) / ((wk * rx_k * rx_k).sum(-1) + 0.05)).clamp(50.0, 750.0)
        fy_h = (((wk * ry_k * dv_k).sum(-1) + 0.05 * fy_p) / ((wk * ry_k * ry_k).sum(-1) + 0.05)).clamp(50.0, 750.0)
        K_hat = torch.zeros((B_k, 3, 3), device=device, dtype=torch.float32)
        K_hat[:, 0, 0], K_hat[:, 1, 1], K_hat[:, 0, 2], K_hat[:, 1, 2], K_hat[:, 2, 2] = fx_h, fy_h, cx_0, cy_0, 1.0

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

        w_joint_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
        t_wrist_cam = unify_mano_wrist_v1(
            j_mano_local=j_mano_local,
            xyz_query_metric=X_q_cam_metric,
            uv_query_norm=uv_q,
            K_px=K_hat,
            joint_weights=w_joint_unify,
            image_hw=self.cfg.image_hw,
        )
        j_mano_cam = j_mano_local + t_wrist_cam.unsqueeze(-2)

        fx = K_hat[:, 0, 0].view(B, 1, 1, 1)
        fy = K_hat[:, 1, 1].view(B, 1, 1, 1)
        cx = K_hat[:, 0, 2].view(B, 1, 1, 1)
        cy = K_hat[:, 1, 2].view(B, 1, 1, 1)
        z_m = j_mano_cam[..., 2].clamp(min=0.05)
        uv_mano = torch.stack([(fx * (j_mano_cam[..., 0] / z_m) + cx) / float(W - 1), (fy * (j_mano_cam[..., 1] / z_m) + cy) / float(H - 1)], dim=-1)

        grid_xy = uv_stat.unsqueeze(3)
        hand_xy = uv_q.reshape(B, T, 1, 42, 2)
        dist2 = ((grid_xy - hand_xy) ** 2).sum(dim=-1)
        h_vis_42 = (hand_prob.unsqueeze(-1) * j_vis).reshape(B, T, 1, 42)
        hand_prox = (torch.exp(-dist2 / (2.0 * 0.06 ** 2)) * h_vis_42).max(dim=-1).values
        no_hand_mask = (1.0 - hand_prox).clamp(0.02, 1.0)
        pos_depth_gate = ((P_self_metric[..., 2] > 0.08) & (P_ref_metric[..., 2].abs() < 40.0)).float()
        static_motion_gate = torch.exp(-2.0 * disp_self.norm(dim=-1))
        w_static = (no_hand_mask * conf_self * conf_ref * static_motion_gate * pos_depth_gate) + 1e-4

        T_wc = differentiable_weighted_kabsch_se3(
            src_pts=P_self_metric.reshape(B * T, Ng, 3),
            dst_pts=P_ref_metric.reshape(B * T, Ng, 3),
            weights=w_static.reshape(B * T, Ng),
        ).view(B, T, 4, 4)
        T_wc = T_wc.clone()
        T_wc[:, ref_cam_idx] = torch.eye(4, device=device, dtype=torch.float32).expand(B, 4, 4)

        R_wc = T_wc[:, :, :3, :3].unsqueeze(2)
        t_wc = T_wc[:, :, :3, 3].unsqueeze(2).unsqueeze(3)
        j_mano_world = (j_mano_cam @ R_wc.transpose(-1, -2)) + t_wc

        return {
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


@torch.no_grad()
def eval_detailed(
    model: nn.Module,
    data_root: str,
    clips_per_ds: int = 16,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    model.eval()
    H, W = 256, 256
    scale_px = torch.tensor([float(W - 1), float(H - 1)], device=device)
    out_all: dict[str, Any] = {}

    for ds in ("h2o", "hot3d", "arctic", "ace"):
        sp = "holdout" if ds in ("h2o", "hot3d", "arctic") else "val"
        eval_ds = HandD4RTClipDataset(
            data_root=data_root, split=sp, virtual_size=clips_per_ds, datasets_weights={ds: 1.0}, fov_aug=False, seed=777
        )

        # Clip-level metrics (identical aggregation to train_hand_d4rt.py!)
        agg: dict[str, list[float]] = {}
        # Hand-instance pooled buckets across all 16 clips x 32 frames x 2 hands = 1024 hand slots
        full_in_3d, half_out_3d, wrist_out_3d, zero_in_3d = [], [], [], []
        q_off_px_list, m_off_px_list = [], []

        for idx in range(clips_per_ds):
            batch = torch.utils.data.default_collate([eval_ds[idx]])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(
                    video=batch["video"].to(device),
                    aspect_ratio=batch["aspect_ratio"].to(device),
                    ref_cam_idx=0,
                )
                _, m_dict = compute_hand_d4rt_loss(pred, batch, ref_cam_idx=0)

            for k in ("q_2d_px", "mano_2d_px", "off_2d_px", "mano_cam_mm", "mano_world_mm", "part_3d_mm", "cam_ate_mm", "f_err_pct"):
                if m_dict[k] > 0.0 or k == "f_err_pct":
                    agg.setdefault(k, []).append(m_dict[k])

            # Per-hand visibility regime decomposition
            J_gt = batch["J_cam_gt"].to(device).float()       # [1, T, 2, 21, 3]
            hv = batch["hand_valid"].to(device)               # [1, T, 2]
            K_gt = batch["K_gt"].to(device).float()
            fx, fy = K_gt[:, 0, 0].view(1, 1, 1, 1), K_gt[:, 1, 1].view(1, 1, 1, 1)
            cx, cy = K_gt[:, 0, 2].view(1, 1, 1, 1), K_gt[:, 1, 2].view(1, 1, 1, 1)
            front_z = J_gt[..., 2] > 0.08
            zs = J_gt[..., 2].clamp(min=0.05)
            u_gt = (fx * (J_gt[..., 0] / zs) + cx) / float(W - 1)
            v_gt = (fy * (J_gt[..., 1] / zs) + cy) / float(H - 1)
            uv_gt = torch.stack([u_gt, v_gt], dim=-1)

            in_strict = hv.unsqueeze(-1) & front_z & (u_gt >= 0.0) & (u_gt <= 1.0) & (v_gt >= 0.0) & (v_gt <= 1.0)
            in_frust = hv.unsqueeze(-1) & front_z & (u_gt >= -0.75) & (u_gt <= 1.75) & (v_gt >= -0.75) & (v_gt <= 1.75)
            out_frust = in_frust & (~in_strict)

            if out_frust.any():
                q_off_err = (((pred["query_uv"] - uv_gt) * scale_px).norm(dim=-1))[out_frust]
                m_off_err = (((pred["mano_uv"] - uv_gt) * scale_px).norm(dim=-1))[out_frust]
                q_off_px_list.extend(q_off_err.cpu().tolist())
                m_off_px_list.extend(m_off_err.cpu().tolist())

            n_in = in_strict.sum(dim=-1)  # [1, T, 2] in 0..21
            per_hand_3d = (pred["mano_xyz_cam"] - J_gt).norm(dim=-1).mean(dim=-1) * 1000.0  # [1, T, 2]

            m_full = hv & (n_in == 21)
            m_half = hv & (n_in >= 1) & (n_in < 21)
            m_wout = m_half & (~in_strict[..., 0])  # wrist (joint 0) is out-of-frame while >=1 finger joint is in-frame!
            m_zero = hv & (n_in == 0)

            if m_full.any():
                full_in_3d.extend(per_hand_3d[m_full].cpu().tolist())
            if m_half.any():
                half_out_3d.extend(per_hand_3d[m_half].cpu().tolist())
            if m_wout.any():
                wrist_out_3d.extend(per_hand_3d[m_wout].cpu().tolist())
            if m_zero.any():
                zero_in_3d.extend(per_hand_3d[m_zero].cpu().tolist())

        res = {k: round(float(np.mean(vs)), 2) for k, vs in agg.items() if vs}
        res["pooled_q_off_2d_px"] = round(float(np.mean(q_off_px_list)), 2) if q_off_px_list else None
        res["pooled_mano_off_2d_px"] = round(float(np.mean(m_off_px_list)), 2) if m_off_px_list else None
        res["N_off_joints"] = len(m_off_px_list)
        res["full_in_3d_mm"] = round(float(np.mean(full_in_3d)), 2) if full_in_3d else None
        res["N_full_in"] = len(full_in_3d)
        res["half_out_3d_mm"] = round(float(np.mean(half_out_3d)), 2) if half_out_3d else None
        res["N_half_out"] = len(half_out_3d)
        res["wrist_out_3d_mm"] = round(float(np.mean(wrist_out_3d)), 2) if wrist_out_3d else None
        res["N_wrist_out"] = len(wrist_out_3d)
        res["zero_in_3d_mm"] = round(float(np.mean(zero_in_3d)), 2) if zero_in_3d else None
        res["N_zero_in"] = len(zero_in_3d)
        out_all[ds] = res

    return out_all


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = "/global/scratch/users/ghr/zqy/fe2_data"
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    cfg = HandD4RTConfig(mano_dir=mano_dir, use_grad_ckpt=False)

    # 1. Version 1 (exp1_hand_query @ step 2000)
    ckpt1_path = "/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp1_hand_query/ckpt_latest.pt"
    ck1 = torch.load(ckpt1_path, map_location="cpu", weights_only=False)
    m1_ema = HandD4RTV1(cfg).to(device)
    m1_ema.load_state_dict(ck1["ema_model"], strict=True)
    print("=== EXP1_2K_EMA ===", flush=True)
    print(json.dumps(eval_detailed(m1_ema, data_root, clips_per_ds=16, device=device)), flush=True)

    m1_raw = HandD4RTV1(cfg).to(device)
    m1_raw.load_state_dict(ck1["model"], strict=True)
    print("=== EXP1_2K_RAW ===", flush=True)
    print(json.dumps(eval_detailed(m1_raw, data_root, clips_per_ds=16, device=device)), flush=True)
    del m1_ema, m1_raw, ck1
    torch.cuda.empty_cache()

    # 2. Version 2 (exp2_invisible_10k @ best & step 10000)
    for tag, fname in [("EXP2_BEST_EMA", "ckpt_best.pt"), ("EXP2_10K_EMA", "ckpt_latest.pt")]:
        ck2 = torch.load(f"/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp2_invisible_10k/{fname}", map_location="cpu", weights_only=False)
        m2 = HandD4RTV2(cfg).to(device)
        m2.load_state_dict(ck2["ema_model"], strict=True)
        print(f"=== {tag} (step={ck2['step']}) ===", flush=True)
        print(json.dumps(eval_detailed(m2, data_root, clips_per_ds=16, device=device)), flush=True)
        if fname == "ckpt_latest.pt":
            m2_raw = HandD4RTV2(cfg).to(device)
            m2_raw.load_state_dict(ck2["model"], strict=True)
            print(f"=== EXP2_10K_RAW (step={ck2['step']}) ===", flush=True)
            print(json.dumps(eval_detailed(m2_raw, data_root, clips_per_ds=16, device=device)), flush=True)
            del m2_raw
        del m2, ck2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
