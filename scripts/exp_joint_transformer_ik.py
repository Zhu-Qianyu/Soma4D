"""Controlled A/B Benchmark: 2-Layer 21-Joint Transformer IK Head vs. `mean + 512 MLP`.

Completely isolated from `exp_master_30k` and `A0-A3` (zero edits to production training code).

Runs three clean stages on 1xA100 (~25-30 min total):
- Stage 0 (Baseline Decomposition @ Step 19k EMA):
    Measures `mano_PA` vs raw D4RT `query_PA`, split across `all hands`, `in-frame (>=18/21)`,
    `full-21 (21/21)`, plus `palm` vs `fingertips` on H2O, HOT3D, ARCTIC, ACE, HOT3D_fish, ARCTIC_fish.
- Stage 1 (Twin A/B Controlled Test, Frozen Backbone, 1,200 steps @ B=4):
    On the EXACT SAME frozen backbone features `(h_dec, X_q_cam_raw, vis, conf, cam_params)` per batch,
    simultaneously trains:
      (A) `ctrl_mlp`: original `mano_mlp` fine-tuned with tightened `beta=0.002` local/bone loss
      (B) `joint_tf_ik`: new 2-layer 21-Joint Transformer IK Head trained from scratch with identical loss
- Stage 2 (Decoder + Joint-TF IK Co-Adaptation, 1B ViT-g Encoder Frozen, 800 steps @ eff B=4):
    Unfreezes D4RT Decoder + `hand_joint_embed` + `ucpe` + `joint_tf_ik` while keeping the full
    static-camera + scene-depth + hand loss active (verifying zero camera/depth regression!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from hand_d4rt.dataset_streaming import HandD4RTStreamingAnchorDataset
from hand_d4rt.dataset_ucpe import HandD4RTUCPEClipDataset
from hand_d4rt.hand_d4rt import OPENPOSE21_PARENTS, differentiable_weighted_kabsch_se3, rot6d_to_matrix
from hand_d4rt.hand_d4rt_master import (
    HandD4RTMaster,
    LOG_S_MIN,
    LOG_S_PRIOR,
    _masked_smooth_l1,
    compute_master_loss,
)
from hand_d4rt.hand_d4rt_ucpe import (
    HandD4RTUCPEConfig,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    unify_mano_wrist_unit_rays,
    unproject_universal_rays,
)
from hand_d4rt.joint_ik_head import JointTransformerIKHead
from hand_d4rt.streaming_anchor import encode_video_anchor_causal


HAND10_CLEAN_WEIGHTS: dict[str, float] = {
    "hot3d": 0.24,
    "arctic": 0.16,
    "h2o": 0.14,
    "hoi4d": 0.10,
    "oakink": 0.08,
    "taco": 0.06,
    "hocap": 0.09,
    "dexycb": 0.07,
    "ho3d": 0.03,
    "h2o3d": 0.03,
}

PALM_IDX = [0, 1, 5, 9, 13, 17]
TIP_IDX = [4, 8, 12, 16, 20]
PARENTS_1_20 = list(OPENPOSE21_PARENTS)[1:]


def _pa_per_joint_mm(jp: torch.Tensor, jg: torch.Tensor) -> torch.Tensor:
    """Compute per-joint Procrustes-aligned Euclidean error in mm for `[M, 21, 3]`."""
    p_c = jp - jp.mean(dim=1, keepdim=True)
    g_c = jg - jg.mean(dim=1, keepdim=True)
    cov = torch.einsum("mji,mjk->mik", p_c, g_c) / 21.0
    U, S_v, Vh = torch.linalg.svd(cov)
    det = torch.linalg.det(Vh.transpose(-1, -2) @ U.transpose(-1, -2))
    S_mat = torch.eye(3, device=jp.device, dtype=jp.dtype).unsqueeze(0).repeat(len(jp), 1, 1)
    S_mat[:, 2, 2] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    R_pa = Vh.transpose(-1, -2) @ S_mat @ U.transpose(-1, -2)
    var_p = (p_c ** 2).sum(dim=(1, 2)) / 21.0
    sc = (S_v[:, 0] + S_v[:, 1] + S_v[:, 2] * S_mat[:, 2, 2]) / var_p.clamp(min=1e-10)
    p_aligned = sc.view(-1, 1, 1) * (p_c @ R_pa.transpose(-1, -2))
    return (p_aligned - g_c).norm(dim=-1) * 1000.0  # [M, 21]


def run_head_from_decoded(
    mano_layer: nn.Module,
    head: nn.Module,
    head_kind: str,
    h_dec: torch.Tensor,
    X_q_cam_raw: torch.Tensor,
    vis_logits: torch.Tensor,
    conf_logits: torch.Tensor,
    uv_q: torch.Tensor,
    cam_params: torch.Tensor,
    s_metric: torch.Tensor,
    image_hw: tuple[int, int] = (256, 256),
) -> dict[str, torch.Tensor]:
    """Run either original `mano_mlp` or `JointTransformerIKHead` on decoded joint tokens."""
    B, T, _, _, _ = h_dec.shape
    if head_kind == "mlp":
        X_rel = X_q_cam_raw - X_q_cam_raw[..., 0:1, :]
        rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
        X_rel_norm = (X_rel / rms).reshape(B, T, 2, 63).to(h_dec.dtype)
        mano_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], X_rel_norm], dim=-1)
        mano_raw = head(mano_in).float()
        g_R = rot6d_to_matrix(mano_raw[..., :6])
        p_R = rot6d_to_matrix(mano_raw[..., 6:96].reshape(B, T, 2, 15, 6))
        beta_per_t = 3.0 * torch.tanh(mano_raw[..., 96:106])
        hand_exist_logits = mano_raw[..., 106]
    elif head_kind == "joint_tf":
        g_R, p_R, beta_per_t, hand_exist_logits = head(h_dec, X_q_cam_raw, vis_logits, conf_logits)
    else:
        raise ValueError(f"Unknown head_kind={head_kind!r}")

    hand_prob = torch.sigmoid(hand_exist_logits)
    w_beta = (hand_prob + 1e-3).unsqueeze(-1)
    betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
    j_mano_local = mano_layer(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

    j_vis = torch.sigmoid(vis_logits.float()) * torch.sigmoid(conf_logits.float())
    X_q_cam_metric = X_q_cam_raw.float() * s_metric.view(B, 1, 1, 1, 1)
    w_joint_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
    unit_rays_q = unproject_universal_rays(uv_q, cam_params, image_hw)
    t_wrist_cam = unify_mano_wrist_unit_rays(j_mano_local, X_q_cam_metric, unit_rays_q, w_joint_unify)
    j_mano_cam = j_mano_local + t_wrist_cam.unsqueeze(-2)
    uv_mano = project_universal_camera(j_mano_cam, cam_params, image_hw)

    return {
        "mano_xyz_local": j_mano_local,
        "mano_xyz_cam": j_mano_cam,
        "mano_uv": uv_mano,
        "betas": betas_seq,
        "hand_exist_logits": hand_exist_logits,
        "hand_prob": hand_prob,
    }


def extract_frozen_hand_features(
    model: HandD4RTMaster,
    video: torch.Tensor,
    aspect_ratio: torch.Tensor | None,
    known_cam_params: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Fast frozen-backbone extraction of exact Pass-2 `(h_dec, X_q_cam_raw, uv_q, vis, conf, cam_params, s_metric)`."""
    B, T, _, H, W = video.shape
    device = video.device
    memory = encode_video_anchor_causal(
        model.d4rt, video, aspect_ratio=aspect_ratio, num_anchor_tubelets=model.num_anchor_tubelets
    )
    t_all = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)

    # Static grid self-query to bootstrap camera parameters identically to HandD4RTMaster.forward
    G = model.cfg.static_grid_size
    Ng = G * G
    gy_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
    gx_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
    gy, gx = torch.meshgrid(gy_lin, gx_lin, indexing="ij")
    u_grid = gx.reshape(1, 1, Ng).expand(B, T, Ng).reshape(B, T * Ng)
    v_grid = gy.reshape(1, 1, Ng).expand(B, T, Ng).reshape(B, T * Ng)
    ts_grid = t_all.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)

    q_self = model.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, ts_grid)
    out_self = model.d4rt.heads(model._decode_queries(q_self, memory))
    P_self_raw = out_self["xyz_3d"].float().reshape(B, T, Ng, 3)
    conf_self = torch.sigmoid(out_self["confidence"].float()).reshape(B, T, Ng)
    disp_self = out_self["displacement"].float().reshape(B, T, Ng, 3)
    uv_stat = torch.stack([u_grid, v_grid], dim=-1).view(B, T, Ng, 2)
    static_motion_gate = torch.exp(-2.0 * disp_self.norm(dim=-1))

    if known_cam_params is not None:
        cam_params_boot = known_cam_params.to(device).float()
    else:
        w_stat_cam = (conf_self * static_motion_gate).reshape(B, -1)
        cam_params_boot = estimate_universal_camera_from_queries(
            P_self_raw.reshape(B, -1, 3), uv_stat.reshape(B, -1, 2), w_stat_cam, aspect_ratio, model.cfg.image_hw
        )

    cam_p_detached = cam_params_boot.detach()
    h_cam_p1 = model.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_detached, discovered_uv=None)
    h_cam = model.query_hands(
        video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_detached, discovered_uv=h_cam_p1["uv_2d"]
    )

    h_dec = h_cam["decoded"]
    X_q_cam_raw = h_cam["xyz_3d"]
    uv_q = h_cam["uv_2d"]
    vis_logits = h_cam["vis_logits"]
    conf_logits = h_cam["conf_logits"]
    j_vis = torch.sigmoid(vis_logits) * torch.sigmoid(conf_logits)

    # Use frozen model's mano_mlp ONLY to obtain the exact baseline cam_params & s_metric
    X_rel = X_q_cam_raw - X_q_cam_raw[..., 0:1, :]
    rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
    X_rel_norm = (X_rel / rms).reshape(B, T, 2, 63).to(h_dec.dtype)
    mano_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], X_rel_norm], dim=-1)
    mano_raw = model.mano_mlp(mano_in).float()
    g_R = rot6d_to_matrix(mano_raw[..., :6])
    p_R = rot6d_to_matrix(mano_raw[..., 6:96].reshape(B, T, 2, 15, 6))
    beta_per_t = 3.0 * torch.tanh(mano_raw[..., 96:106])
    hand_prob = torch.sigmoid(mano_raw[..., 106])
    w_beta = (hand_prob + 1e-3).unsqueeze(-1)
    betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
    j_mano_local = model.mano(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

    if known_cam_params is not None:
        cam_params = known_cam_params.to(device).float()
    else:
        all_xyz_cam = torch.cat([P_self_raw.reshape(B, -1, 3), X_q_cam_raw.reshape(B, -1, 3)], dim=1)
        all_uv_cam = torch.cat([uv_stat.reshape(B, -1, 2), uv_q.reshape(B, -1, 2)], dim=1)
        in_img_soft = ((uv_q[..., 0] > 0.0) & (uv_q[..., 0] < 1.0) & (uv_q[..., 1] > 0.0) & (uv_q[..., 1] < 1.0)).float()
        w_hand_cam = (hand_prob.unsqueeze(-1) * j_vis * in_img_soft).reshape(B, -1)
        all_w_cam = torch.cat([(conf_self * static_motion_gate).reshape(B, -1), w_hand_cam], dim=1)
        cam_params = estimate_universal_camera_from_queries(
            all_xyz_cam, all_uv_cam, all_w_cam, aspect_ratio, model.cfg.image_hw
        )

    log_s_max = math.log(float(getattr(model.cfg, "s_max", 1.25)))
    len_mano = (j_mano_local[..., 1:, :] - j_mano_local[..., PARENTS_1_20, :]).norm(dim=-1).clamp(min=1e-3).detach()
    len_d4rt = (X_q_cam_raw[..., 1:, :] - X_q_cam_raw[..., PARENTS_1_20, :]).norm(dim=-1).clamp(min=0.025)
    log_bone_ratio = torch.log(len_mano / len_d4rt).clamp(LOG_S_MIN - 0.05, log_s_max + 0.05)
    w_bone = (hand_prob.detach().unsqueeze(-1) * j_vis.detach()[..., 1:]).clamp(min=0.0)
    log_s = ((w_bone * log_bone_ratio).sum(dim=(1, 2, 3)) + 0.35 * LOG_S_PRIOR) / (w_bone.sum(dim=(1, 2, 3)) + 0.35)
    s_metric = torch.exp(log_s.clamp(LOG_S_MIN, log_s_max))

    return {
        "h_dec": h_dec,
        "X_q_cam_raw": X_q_cam_raw,
        "uv_q": uv_q,
        "vis_logits": vis_logits,
        "conf_logits": conf_logits,
        "cam_params": cam_params,
        "s_metric": s_metric,
    }


def forward_full_with_joint_tf(
    model: HandD4RTMaster,
    ik_head: JointTransformerIKHead,
    video: torch.Tensor,
    aspect_ratio: torch.Tensor | None,
    ref_cam_idx: int = 0,
    known_cam_params: torch.Tensor | None = None,
    extra_scene_queries: dict[str, torch.Tensor] | None = None,
    freeze_encoder: bool = True,
) -> dict[str, Any]:
    """Full HandD4RTMaster forward pass using `JointTransformerIKHead` instead of `mano_mlp`."""
    B, T, _, H, W = video.shape
    device = video.device

    if freeze_encoder:
        with torch.no_grad():
            memory = encode_video_anchor_causal(
                model.d4rt, video, aspect_ratio=aspect_ratio, num_anchor_tubelets=model.num_anchor_tubelets
            )
        memory = memory.detach()
    else:
        memory = encode_video_anchor_causal(
            model.d4rt, video, aspect_ratio=aspect_ratio, num_anchor_tubelets=model.num_anchor_tubelets
        )

    t_all = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
    t_ref = torch.full((B, T), int(ref_cam_idx), device=device, dtype=torch.long)
    t_prev = (t_all - 2).clamp(min=0)

    G = model.cfg.static_grid_size
    Ng = G * G
    gy_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
    gx_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
    gy, gx = torch.meshgrid(gy_lin, gx_lin, indexing="ij")
    u_grid = gx.reshape(1, 1, Ng).expand(B, T, Ng).reshape(B, T * Ng)
    v_grid = gy.reshape(1, 1, Ng).expand(B, T, Ng).reshape(B, T * Ng)
    ts_grid = t_all.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)
    tref_grid = t_ref.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)
    tprev_grid = t_prev.unsqueeze(-1).expand(B, T, Ng).reshape(B, T * Ng)

    q_self = model.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, ts_grid)
    q_ref = model.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, tref_grid)
    q_prev = model.d4rt.query_embedder(video, u_grid, v_grid, ts_grid, ts_grid, tprev_grid)

    out_self = model.d4rt.heads(model._decode_queries(q_self, memory))
    out_ref = model.d4rt.heads(model._decode_queries(q_ref, memory))
    out_prev = model.d4rt.heads(model._decode_queries(q_prev, memory))

    P_self_raw = out_self["xyz_3d"].float().reshape(B, T, Ng, 3)
    P_ref_raw = out_ref["xyz_3d"].float().reshape(B, T, Ng, 3)
    P_prev_raw = out_prev["xyz_3d"].float().reshape(B, T, Ng, 3)

    conf_self = torch.sigmoid(out_self["confidence"].float()).reshape(B, T, Ng)
    conf_ref_logits = out_ref["confidence"].float().reshape(B, T, Ng)
    conf_ref = torch.sigmoid(conf_ref_logits)
    conf_prev = torch.sigmoid(out_prev["confidence"].float()).reshape(B, T, Ng)
    disp_self = out_self["displacement"].float().reshape(B, T, Ng, 3)
    uv_stat = torch.stack([u_grid, v_grid], dim=-1).view(B, T, Ng, 2)
    static_motion_gate = torch.exp(-2.0 * disp_self.norm(dim=-1))

    if known_cam_params is not None:
        cam_params_boot = known_cam_params.to(device).float()
    else:
        w_stat_cam = (conf_self * static_motion_gate).reshape(B, -1)
        cam_params_boot = estimate_universal_camera_from_queries(
            P_self_raw.reshape(B, -1, 3), uv_stat.reshape(B, -1, 2), w_stat_cam, aspect_ratio, model.cfg.image_hw
        )

    cam_p_detached = cam_params_boot.detach()
    h_cam_p1 = model.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_detached, discovered_uv=None)
    uv_seed = h_cam_p1["uv_2d"]
    h_cam = model.query_hands(video, memory, t_tgt=t_all, t_cam=t_all, cam_params=cam_p_detached, discovered_uv=uv_seed)
    h_ref = model.query_hands(video, memory, t_tgt=t_all, t_cam=t_ref, cam_params=cam_p_detached, discovered_uv=uv_seed)

    h_dec = h_cam["decoded"]
    X_q_cam_raw = h_cam["xyz_3d"]
    X_q_ref_raw = h_ref["xyz_3d"]
    uv_q = h_cam["uv_2d"]
    vis_logits = h_cam["vis_logits"]
    conf_logits = h_cam["conf_logits"]
    j_vis = torch.sigmoid(vis_logits) * torch.sigmoid(conf_logits)

    g_R, p_R, beta_per_t, hand_exist_logits = ik_head(h_dec, X_q_cam_raw, vis_logits, conf_logits)
    hand_prob = torch.sigmoid(hand_exist_logits)
    w_beta = (hand_prob + 1e-3).unsqueeze(-1)
    betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
    j_mano_local = model.mano(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

    if known_cam_params is not None:
        cam_params = known_cam_params.to(device).float()
    else:
        all_xyz_cam = torch.cat([P_self_raw.reshape(B, -1, 3), X_q_cam_raw.reshape(B, -1, 3)], dim=1)
        all_uv_cam = torch.cat([uv_stat.reshape(B, -1, 2), uv_q.reshape(B, -1, 2)], dim=1)
        in_img_soft = ((uv_q[..., 0] > 0.0) & (uv_q[..., 0] < 1.0) & (uv_q[..., 1] > 0.0) & (uv_q[..., 1] < 1.0)).float()
        w_hand_cam = (hand_prob.unsqueeze(-1) * j_vis * in_img_soft).reshape(B, -1)
        all_w_cam = torch.cat([(conf_self * static_motion_gate).reshape(B, -1), w_hand_cam], dim=1)
        cam_params = estimate_universal_camera_from_queries(
            all_xyz_cam, all_uv_cam, all_w_cam, aspect_ratio, model.cfg.image_hw
        )

    K_hat = torch.zeros((B, 3, 3), device=device, dtype=torch.float32)
    K_hat[:, 0, 0], K_hat[:, 1, 1], K_hat[:, 0, 2], K_hat[:, 1, 2], K_hat[:, 2, 2] = (
        cam_params[:, 0], cam_params[:, 1], cam_params[:, 2], cam_params[:, 3], 1.0
    )

    log_s_max = math.log(float(getattr(model.cfg, "s_max", 1.25)))
    len_mano = (j_mano_local[..., 1:, :] - j_mano_local[..., PARENTS_1_20, :]).norm(dim=-1).clamp(min=1e-3).detach()
    len_d4rt = (X_q_cam_raw[..., 1:, :] - X_q_cam_raw[..., PARENTS_1_20, :]).norm(dim=-1).clamp(min=0.025)
    log_bone_ratio = torch.log(len_mano / len_d4rt).clamp(LOG_S_MIN - 0.05, log_s_max + 0.05)
    w_bone = (hand_prob.detach().unsqueeze(-1) * j_vis.detach()[..., 1:]).clamp(min=0.0)
    log_s = ((w_bone * log_bone_ratio).sum(dim=(1, 2, 3)) + 0.35 * LOG_S_PRIOR) / (w_bone.sum(dim=(1, 2, 3)) + 0.35)
    s_metric = torch.exp(log_s.clamp(LOG_S_MIN, log_s_max))

    s5 = s_metric.view(B, 1, 1, 1, 1)
    s4 = s_metric.view(B, 1, 1, 1)
    X_q_cam_metric = X_q_cam_raw * s5
    X_q_ref_metric = X_q_ref_raw * s5
    P_self_metric = P_self_raw * s4
    P_ref_metric = P_ref_raw * s4
    P_prev_metric = P_prev_raw * s4

    w_joint_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
    unit_rays_q = unproject_universal_rays(uv_q, cam_params, model.cfg.image_hw)
    t_wrist_cam = unify_mano_wrist_unit_rays(j_mano_local, X_q_cam_metric, unit_rays_q, w_joint_unify)
    j_mano_cam = j_mano_local + t_wrist_cam.unsqueeze(-2)
    uv_mano = project_universal_camera(j_mano_cam, cam_params, model.cfg.image_hw)

    grid_xy = uv_stat.unsqueeze(3)
    hand_xy = uv_q.reshape(B, T, 1, 42, 2)
    dist2 = ((grid_xy - hand_xy) ** 2).sum(dim=-1)
    h_vis_42 = (hand_prob.unsqueeze(-1) * j_vis).reshape(B, T, 1, 42)
    no_hand_mask = (1.0 - (torch.exp(-dist2 / (2.0 * 0.06 ** 2)) * h_vis_42).max(dim=-1).values).clamp(0.02, 1.0)

    pos_depth_ref = ((P_self_metric[..., 2] > 0.08) & (P_ref_metric[..., 2].abs() < 40.0)).float()
    w_static = (no_hand_mask * conf_self * conf_ref * static_motion_gate * pos_depth_ref) + 1e-4
    T_wc = differentiable_weighted_kabsch_se3(
        P_self_metric.reshape(B * T, Ng, 3), P_ref_metric.reshape(B * T, Ng, 3), w_static.reshape(B * T, Ng)
    ).view(B, T, 4, 4)
    T_wc[:, ref_cam_idx] = torch.eye(4, device=device, dtype=torch.float32).expand(B, 4, 4)

    pos_depth_prev = ((P_self_metric[..., 2] > 0.08) & (P_prev_metric[..., 2].abs() < 40.0)).float()
    w_static_prev = (no_hand_mask * conf_self * conf_prev * static_motion_gate * pos_depth_prev) + 1e-4
    T_prev_c = differentiable_weighted_kabsch_se3(
        P_self_metric.reshape(B * T, Ng, 3), P_prev_metric.reshape(B * T, Ng, 3), w_static_prev.reshape(B * T, Ng)
    ).view(B, T, 4, 4)

    R_wc = T_wc[:, :, :3, :3].unsqueeze(2)
    t_wc = T_wc[:, :, :3, 3].unsqueeze(2).unsqueeze(3)
    j_mano_world = (j_mano_cam @ R_wc.transpose(-1, -2)) + t_wc

    out: dict[str, Any] = {
        "direct_mano_reg": False,
        "query_xyz_cam": X_q_cam_metric,
        "query_xyz_ref": X_q_ref_metric,
        "query_uv_p1": h_cam_p1["uv_2d"],
        "query_uv": uv_q,
        "query_vis_logits": vis_logits,
        "mano_xyz_local": j_mano_local,
        "mano_xyz_cam": j_mano_cam,
        "mano_xyz_world": j_mano_world,
        "mano_uv": uv_mano,
        "betas": betas_seq,
        "hand_exist_logits": hand_exist_logits,
        "s_metric": s_metric,
        "K_px": K_hat,
        "cam_params": cam_params,
        "T_wc": T_wc,
        "T_prev_c": T_prev_c,
        "t_prev_idx": t_prev,
        "static_pts_self": P_self_metric,
        "static_pts_ref": P_ref_metric,
        "static_pts_prev": P_prev_metric,
        "static_weights": w_static,
        "static_weights_prev": w_static_prev,
        "static_conf_ref_logits": conf_ref_logits,
    }
    if extra_scene_queries is not None:
        sq_tok = model.d4rt.query_embedder(
            video=video,
            u=extra_scene_queries["u"],
            v=extra_scene_queries["v"],
            t_src=extra_scene_queries["idx_src"],
            t_tgt=extra_scene_queries["idx_tgt"],
            t_cam=extra_scene_queries["idx_cam"],
        )
        sq_raw = model.d4rt.heads(model._decode_queries(sq_tok, memory))
        out["scene_query_xyz"] = sq_raw["xyz_3d"].float() * s_metric.view(B, 1, 1)
        out["scene_query_uv"] = sq_raw["uv_2d"].float()
    return out


def compute_ik_head_loss(
    head_out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    uv_q_detach: torch.Tensor,
    device: torch.device,
    beta_local: float = 0.002,
    beta_bones: float = 0.002,
    image_hw: tuple[int, int] = (256, 256),
) -> tuple[torch.Tensor, float]:
    """Tightened MANO articulation & projection loss shared identically by Control MLP & Joint-TF IK."""
    J_cam_gt = batch["J_cam_gt"].to(device).float()
    hand_valid = batch["hand_valid"].to(device)
    cam_p_gt = batch["cam_params_gt"].to(device).float()

    uv_gt = project_universal_camera(J_cam_gt, cam_p_gt, image_hw)
    u_gt, v_gt = uv_gt[..., 0], uv_gt[..., 1]
    front_z = J_cam_gt[..., 2] > 0.06
    in_img_j = hand_valid.unsqueeze(-1) & front_z & (u_gt >= -0.05) & (u_gt <= 1.05) & (v_gt >= -0.05) & (v_gt <= 1.05)

    J_local_gt = J_cam_gt - J_cam_gt[..., 0:1, :]
    bones_mano = head_out["mano_xyz_local"][..., 1:, :] - head_out["mano_xyz_local"][..., PARENTS_1_20, :]
    bones_gt = J_local_gt[..., 1:, :] - J_local_gt[..., PARENTS_1_20, :]

    loss_local = _masked_smooth_l1(head_out["mano_xyz_local"], J_local_gt, hand_valid, beta=beta_local)
    loss_bones = _masked_smooth_l1(bones_mano, bones_gt, hand_valid, beta=beta_bones)
    loss_cam = _masked_smooth_l1(head_out["mano_xyz_cam"], J_cam_gt, hand_valid, beta=0.01)
    loss_uv = _masked_smooth_l1(head_out["mano_uv"], uv_gt, in_img_j, beta=0.005)
    loss_uv_unity = _masked_smooth_l1(head_out["mano_uv"], uv_q_detach, in_img_j, beta=0.005)

    exist_known = batch["exist_known"].to(device).float()
    exists_gt = batch["exists_gt"].to(device).float()
    bce_ex = F.binary_cross_entropy_with_logits(head_out["hand_exist_logits"].float(), exists_gt, reduction="none")
    loss_exist = (bce_ex * exist_known).sum() / exist_known.sum().clamp(min=1.0)

    has_beta = batch["has_beta_gt"].to(device)
    loss_beta = _masked_smooth_l1(head_out["betas"], batch["betas_gt"].to(device), has_beta, beta=0.1)

    loss = (
        10.0 * loss_local
        + 8.0 * loss_bones
        + 6.0 * loss_cam
        + 4.0 * loss_uv
        + 1.0 * loss_uv_unity
        + 0.3 * loss_exist
        + 0.2 * loss_beta
    )
    with torch.no_grad():
        if hand_valid.any():
            rr_mm = float(((head_out["mano_xyz_local"] - J_local_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_valid].mean().item())
        else:
            rr_mm = 0.0
    return loss, rr_mm


def build_eval_cache(data_root: str | Path, clips_per_ds: int = 8) -> dict[str, list[dict[str, Any]]]:
    """Pre-load deterministic holdout clips into RAM once so repeated evals take <12s."""
    cache: dict[str, list[dict[str, Any]]] = {}
    specs = [
        ("h2o", "holdout", False),
        ("hot3d", "holdout", False),
        ("arctic", "holdout", False),
        ("ace", "val", False),
        ("hot3d_fish", "holdout", True),
        ("arctic_fish", "holdout", True),
    ]
    for name, sp, is_fish in specs:
        ds = name.replace("_fish", "")
        if not (Path(data_root) / ds / "index.json").exists():
            continue
        eval_ds = HandD4RTUCPEClipDataset(
            data_root=data_root,
            split=sp,
            virtual_size=clips_per_ds,
            datasets_weights={ds: 1.0},
            optical_aug=False,
            eval_fisheye=is_fish,
            seed=777,
        )
        cache[name] = [torch.utils.data.default_collate([eval_ds[i]]) for i in range(clips_per_ds)]
    return cache


@torch.no_grad()
def evaluate_detailed(
    model: HandD4RTMaster,
    eval_cache: dict[str, list[dict[str, Any]]],
    device: torch.device,
    override_head: nn.Module | None = None,
    override_kind: str = "mlp",
    full_mode: bool = True,
) -> dict[str, dict[str, float]]:
    """Detailed PA decomposition (`all`, `in-frame >=18/21`, `full-21`, `palm`, `tips`, `query_PA`, `rr`, `cam`, `ate`)."""
    model.eval()
    if override_head is not None:
        override_head.eval()

    results: dict[str, dict[str, float]] = {}
    for name, batches in eval_cache.items():
        pa_all, pa_inf, pa_f21, pa_palm, pa_tips = [], [], [], [], []
        q_pa_all, q_pa_inf = [], []
        rr_all, cam_all, cam_inf, uv_all, ate_all = [], [], [], [], []
        n_valid_tot, n_inf_tot = 0, 0

        for batch in batches:
            video = batch["video"].to(device)
            ar = batch["aspect_ratio"].to(device)
            J_gt = batch["J_cam_gt"].to(device).float()
            hv = batch["hand_valid"].to(device)
            cam_p_gt = batch["cam_params_gt"].to(device).float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if override_head is not None and override_kind == "joint_tf" and full_mode:
                    pred = forward_full_with_joint_tf(model, override_head, video, ar, ref_cam_idx=0, freeze_encoder=True)
                    _, m_dict = compute_master_loss(pred, batch, ref_cam_idx=0, require_causal_covis=False)
                    j_mano_cam = pred["mano_xyz_cam"].float()
                    j_mano_local = pred["mano_xyz_local"].float()
                    j_query_cam = pred["query_xyz_cam"].float()
                    mano_uv = pred["mano_uv"].float()
                    if m_dict["cam_ate_mm"] > 0.0:
                        ate_all.append(m_dict["cam_ate_mm"])
                elif override_head is not None:
                    feats = extract_frozen_hand_features(model, video, ar)
                    h_out = run_head_from_decoded(
                        model.mano, override_head, override_kind,
                        feats["h_dec"], feats["X_q_cam_raw"], feats["vis_logits"],
                        feats["conf_logits"], feats["uv_q"], feats["cam_params"], feats["s_metric"],
                    )
                    j_mano_cam = h_out["mano_xyz_cam"].float()
                    j_mano_local = h_out["mano_xyz_local"].float()
                    j_query_cam = (feats["X_q_cam_raw"].float() * feats["s_metric"].view(-1, 1, 1, 1, 1))
                    mano_uv = h_out["mano_uv"].float()
                else:
                    pred = model(video=video, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=None)
                    _, m_dict = compute_master_loss(pred, batch, ref_cam_idx=0, require_causal_covis=False)
                    j_mano_cam = pred["mano_xyz_cam"].float()
                    j_mano_local = pred["mano_xyz_local"].float()
                    j_query_cam = pred["query_xyz_cam"].float()
                    mano_uv = pred["mano_uv"].float()
                    if m_dict["cam_ate_mm"] > 0.0:
                        ate_all.append(m_dict["cam_ate_mm"])

            uv_gt = project_universal_camera(J_gt, cam_p_gt, (256, 256))
            in_j = (
                (J_gt[..., 2] > 0.06)
                & (uv_gt[..., 0] >= 0.0) & (uv_gt[..., 0] <= 1.0)
                & (uv_gt[..., 1] >= 0.0) & (uv_gt[..., 1] <= 1.0)
            )
            n_in_per_hand = in_j.sum(dim=-1)  # [1, T, 2]

            hv0 = hv[0]
            if hv0.any():
                jp = j_mano_cam[0][hv0]
                jl = j_mano_local[0][hv0]
                jq = j_query_cam[0][hv0]
                jg = J_gt[0][hv0]
                jg_loc = jg - jg[:, 0:1, :]
                nin = n_in_per_hand[0][hv0]

                n_valid_tot += int(len(jp))
                inf_m = nin >= 18
                f21_m = nin == 21
                n_inf_tot += int(inf_m.sum().item())

                pa_j = _pa_per_joint_mm(jp, jg)       # [M, 21]
                q_pa_j = _pa_per_joint_mm(jq, jg)     # [M, 21]

                pa_all.append(float(pa_j.mean().item()))
                q_pa_all.append(float(q_pa_j.mean().item()))
                pa_palm.append(float(pa_j[:, PALM_IDX].mean().item()))
                pa_tips.append(float(pa_j[:, TIP_IDX].mean().item()))
                rr_all.append(float(((jl - jg_loc).norm(dim=-1).mean() * 1000.0).item()))
                cam_all.append(float(((jp - jg).norm(dim=-1).mean() * 1000.0).item()))

                if inf_m.any():
                    pa_inf.append(float(pa_j[inf_m].mean().item()))
                    q_pa_inf.append(float(q_pa_j[inf_m].mean().item()))
                    cam_inf.append(float(((jp[inf_m] - jg[inf_m]).norm(dim=-1).mean() * 1000.0).item()))
                if f21_m.any():
                    pa_f21.append(float(pa_j[f21_m].mean().item()))

                in_img_j0 = hv0.unsqueeze(-1) & in_j[0]
                if in_img_j0.any():
                    err_px = ((mano_uv[0] - uv_gt[0]) * 255.0).norm(dim=-1)[in_img_j0]
                    uv_all.append(float(err_px.mean().item()))

        results[name] = {
            "PA_all": round(float(np.mean(pa_all)), 2) if pa_all else 0.0,
            "PA_inf": round(float(np.mean(pa_inf)), 2) if pa_inf else 0.0,
            "PA_f21": round(float(np.mean(pa_f21)), 2) if pa_f21 else 0.0,
            "q_PA_all": round(float(np.mean(q_pa_all)), 2) if q_pa_all else 0.0,
            "q_PA_inf": round(float(np.mean(q_pa_inf)), 2) if q_pa_inf else 0.0,
            "PA_palm": round(float(np.mean(pa_palm)), 2) if pa_palm else 0.0,
            "PA_tips": round(float(np.mean(pa_tips)), 2) if pa_tips else 0.0,
            "rr_mm": round(float(np.mean(rr_all)), 2) if rr_all else 0.0,
            "cam_all": round(float(np.mean(cam_all)), 2) if cam_all else 0.0,
            "cam_inf": round(float(np.mean(cam_inf)), 2) if cam_inf else 0.0,
            "uv_px": round(float(np.mean(uv_all)), 2) if uv_all else 0.0,
            "ate_mm": round(float(np.mean(ate_all)), 2) if ate_all else 0.0,
            "inf_pct": round(100.0 * n_inf_tot / max(n_valid_tot, 1), 1),
        }
    return results


@torch.no_grad()
def ema_update(ema_mod: nn.Module, src_mod: nn.Module, decay: float = 0.995) -> None:
    for p_e, p_s in zip(ema_mod.parameters(), src_mod.parameters()):
        p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)


def print_summary_table(title: str, res: dict[str, dict[str, float]]) -> None:
    print(f"\n==================== {title} ====================", flush=True)
    hdr = f"{'Split':<12} | {'PA_all':>6} | {'PA_inf':>6} | {'PA_f21':>6} | {'qPA_all':>7} | {'qPA_inf':>7} | {'palm':>5} | {'tips':>5} | {'RR':>5} | {'cam':>6} | {'2D':>5} | {'ATE':>5} | {'inf%':>5}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k, v in res.items():
        print(
            f"{k:<12} | {v['PA_all']:6.2f} | {v['PA_inf']:6.2f} | {v['PA_f21']:6.2f} | "
            f"{v['q_PA_all']:7.2f} | {v['q_PA_inf']:7.2f} | {v['PA_palm']:5.2f} | {v['PA_tips']:5.2f} | "
            f"{v['rr_mm']:5.1f} | {v['cam_all']:6.1f} | {v['uv_px']:5.2f} | {v['ate_mm']:5.1f} | {v['inf_pct']:4.1f}%",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--stage1-steps", type=int, default=1200)
    parser.add_argument("--stage2-steps", type=int, default=800)
    parser.add_argument("--stage1-bs", type=int, default=4)
    parser.add_argument("--stage2-bs", type=int, default=2)
    parser.add_argument("--stage2-accum", type=int, default=2)
    parser.add_argument("--eval-clips", type=int, default=8)
    parser.add_argument("--d-ik", type=int, default=384)
    parser.add_argument("--ik-layers", type=int, default=2)
    parser.add_argument("--ik-heads", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"[Exp-JointTF-IK] Loading checkpoint: {args.ckpt}", flush=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ckpt_step = int(ckpt.get("step", -1))
    saved_cfg = ckpt.get("cfg", {})
    cfg = HandD4RTUCPEConfig(
        clip_frames=32,
        image_hw=(256, 256),
        static_grid_size=int(saved_cfg.get("static_grid_size", 8)),
        refine_hand_with_rgb_patch=bool(saved_cfg.get("refine_hand_with_rgb_patch", True)),
        use_grad_ckpt=True,
        mano_dir=args.mano_dir,
        use_ucpe_rays=bool(saved_cfg.get("use_ucpe_rays", True)),
        pinhole_only_cam=bool(saved_cfg.get("pinhole_only_cam", False)),
        direct_mano_reg=False,
        s_max=float(saved_cfg.get("s_max", 1.25)),
    )
    model = HandD4RTMaster(cfg).to(device)
    state = ckpt["ema"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[Exp-JointTF-IK] Loaded EMA weights from step={ckpt_step} (s_max={cfg.s_max})", flush=True)

    t0 = time.time()
    print(f"[Exp-JointTF-IK] Caching {args.eval_clips} eval clips per benchmark...", flush=True)
    eval_cache = build_eval_cache(args.data_root, clips_per_ds=args.eval_clips)
    print(f"[Exp-JointTF-IK] Eval cache ready in {time.time() - t0:.1f}s ({list(eval_cache.keys())})", flush=True)

    all_results: dict[str, Any] = {"ckpt_step": ckpt_step, "stages": {}}

    # ==================== STAGE 0: Baseline Decomposition ====================
    t_s0 = time.time()
    res_base = evaluate_detailed(model, eval_cache, device, override_head=None)
    print_summary_table(f"STAGE 0: Baseline Step {ckpt_step} EMA (mean+512 MLP) [{time.time()-t_s0:.1f}s]", res_base)
    all_results["stages"]["stage0_baseline"] = res_base

    # ==================== STAGE 1: Twin A/B Frozen Backbone ====================
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    ctrl_mlp = copy.deepcopy(model.mano_mlp).to(device).train()
    for p in ctrl_mlp.parameters():
        p.requires_grad_(True)
    ctrl_mlp_ema = copy.deepcopy(ctrl_mlp).eval()

    joint_tf = JointTransformerIKHead(
        dec_dim=1280, d_ik=args.d_ik, num_layers=args.ik_layers, num_heads=args.ik_heads, mlp_ratio=4.0
    ).to(device).train()
    joint_tf_ema = copy.deepcopy(joint_tf).eval()

    n_mlp_p = sum(p.numel() for p in ctrl_mlp.parameters()) / 1e6
    n_tf_p = sum(p.numel() for p in joint_tf.parameters()) / 1e6
    print(
        f"\n[STAGE 1] Twin A/B Frozen Backbone ({args.stage1_steps} steps, BS={args.stage1_bs}): "
        f"ctrl_mlp={n_mlp_p:.2f}M vs joint_tf_ik={n_tf_p:.2f}M params",
        flush=True,
    )

    train_ds1 = HandD4RTStreamingAnchorDataset(
        data_root=args.data_root,
        split="train",
        num_anchor_tubelets=6,
        num_scene_queries=64,
        virtual_size=args.stage1_steps * args.stage1_bs + 128,
        datasets_weights=HAND10_CLEAN_WEIGHTS,
        optical_aug=True,
        seed=2026,
    )
    loader1 = DataLoader(
        train_ds1, batch_size=args.stage1_bs, shuffle=True, num_workers=6, pin_memory=True, drop_last=True
    )
    it1 = iter(loader1)

    opt_mlp = torch.optim.AdamW(ctrl_mlp.parameters(), lr=2e-4, weight_decay=1e-4)
    opt_tf = torch.optim.AdamW(joint_tf.parameters(), lr=8e-4, weight_decay=1e-4)

    def _lr_cos(step_i: int, total_i: int, base_lr: float, warmup: int) -> float:
        if step_i <= warmup:
            return base_lr * (step_i / max(warmup, 1))
        prog = (step_i - warmup) / max(total_i - warmup, 1)
        return base_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    t_s1 = time.time()
    m_run = {"loss_mlp": [], "rr_mlp": [], "loss_tf": [], "rr_tf": []}
    for step in range(1, args.stage1_steps + 1):
        try:
            batch = next(it1)
        except StopIteration:
            it1 = iter(loader1)
            batch = next(it1)

        for pg in opt_mlp.param_groups:
            pg["lr"] = _lr_cos(step, args.stage1_steps, 2e-4, 40)
        for pg in opt_tf.param_groups:
            pg["lr"] = _lr_cos(step, args.stage1_steps, 8e-4, 100)

        video = batch["video"].to(device, non_blocking=True)
        ar = batch["aspect_ratio"].to(device, non_blocking=True)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                feats = extract_frozen_hand_features(model, video, ar)
        h_dec = feats["h_dec"].detach()
        X_raw = feats["X_q_cam_raw"].detach()
        uv_q = feats["uv_q"].detach()
        vis_l = feats["vis_logits"].detach()
        conf_l = feats["conf_logits"].detach()
        cam_p = feats["cam_params"].detach()
        s_met = feats["s_metric"].detach()

        # (A) Update Control MLP
        ctrl_mlp.train()
        opt_mlp.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_mlp = run_head_from_decoded(
                model.mano, ctrl_mlp, "mlp", h_dec, X_raw, vis_l, conf_l, uv_q, cam_p, s_met
            )
            loss_mlp, rr_mlp = compute_ik_head_loss(out_mlp, batch, uv_q, device, beta_local=0.002, beta_bones=0.002)
        loss_mlp.backward()
        torch.nn.utils.clip_grad_norm_(ctrl_mlp.parameters(), 2.0)
        opt_mlp.step()
        ema_update(ctrl_mlp_ema, ctrl_mlp, decay=0.992)

        # (B) Update Joint-Transformer IK Head
        joint_tf.train()
        opt_tf.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_tf = run_head_from_decoded(
                model.mano, joint_tf, "joint_tf", h_dec, X_raw, vis_l, conf_l, uv_q, cam_p, s_met
            )
            loss_tf, rr_tf = compute_ik_head_loss(out_tf, batch, uv_q, device, beta_local=0.002, beta_bones=0.002)
        loss_tf.backward()
        torch.nn.utils.clip_grad_norm_(joint_tf.parameters(), 2.0)
        opt_tf.step()
        ema_update(joint_tf_ema, joint_tf, decay=0.992)

        m_run["loss_mlp"].append(float(loss_mlp.item()))
        m_run["rr_mlp"].append(rr_mlp)
        m_run["loss_tf"].append(float(loss_tf.item()))
        m_run["rr_tf"].append(rr_tf)

        if step % 100 == 0 or step == 1:
            dt = (time.time() - t_s1) / step
            print(
                f"[S1 step {step:4d}/{args.stage1_steps}] {dt:.2f}s/it | "
                f"CTRL_MLP loss={np.mean(m_run['loss_mlp']):.4f} RR={np.mean(m_run['rr_mlp']):.2f}mm | "
                f"JOINT_TF loss={np.mean(m_run['loss_tf']):.4f} RR={np.mean(m_run['rr_tf']):.2f}mm",
                flush=True,
            )
            for k in m_run:
                m_run[k].clear()

        if step in (600, 1200, args.stage1_steps):
            res_c = evaluate_detailed(model, eval_cache, device, override_head=ctrl_mlp_ema, override_kind="mlp", full_mode=False)
            res_t = evaluate_detailed(model, eval_cache, device, override_head=joint_tf_ema, override_kind="joint_tf", full_mode=False)
            print_summary_table(f"S1@{step} Control (mano_mlp + beta=0.002, Frozen BB)", res_c)
            print_summary_table(f"S1@{step} Ours (2L 21-Joint TF IK, Frozen BB)", res_t)
            all_results["stages"][f"s1_{step}_ctrl_mlp"] = res_c
            all_results["stages"][f"s1_{step}_joint_tf"] = res_t
            with open(out_dir / "results.json", "w") as f:
                json.dump(all_results, f, indent=2)

    # ==================== STAGE 2: Unfreeze Decoder + Joint-TF IK (1B Encoder Frozen) ====================
    if args.stage2_steps > 0:
        print(
            f"\n[STAGE 2] Co-Adapting D4RT Decoder + Hand Queries + UCPE + 2L Joint-TF IK "
            f"(1B ViT-g Encoder FROZEN, {args.stage2_steps} steps, BS={args.stage2_bs}x{args.stage2_accum})",
            flush=True,
        )
        # Initialize Stage 2 joint_tf from Stage 1 EMA (warm start!)
        joint_tf.load_state_dict(joint_tf_ema.state_dict())
        joint_tf.train()

        for p in model.parameters():
            p.requires_grad_(False)
        for mod in (model.d4rt.decoder, model.d4rt.heads, model.d4rt.query_embedder, model.ucpe):
            for p in mod.parameters():
                p.requires_grad_(True)
        model.hand_joint_embed.requires_grad_(True)
        for p in joint_tf.parameters():
            p.requires_grad_(True)

        model.d4rt.encoder.eval()
        model.d4rt.decoder.train()
        model.d4rt.heads.train()
        model.d4rt.query_embedder.train()
        model.ucpe.train()

        dec_params = [p for p in model.parameters() if p.requires_grad]
        ik_params = [p for p in joint_tf.parameters() if p.requires_grad]
        print(
            f"[STAGE 2] Trainable params: Decoder/Queries/UCPE={sum(p.numel() for p in dec_params)/1e6:.1f}M, "
            f"Joint-TF IK={sum(p.numel() for p in ik_params)/1e6:.2f}M",
            flush=True,
        )

        opt2 = torch.optim.AdamW(
            [
                {"params": dec_params, "lr": 3.0e-5, "weight_decay": 1e-4},
                {"params": ik_params, "lr": 1.5e-4, "weight_decay": 1e-4},
            ]
        )

        # Keep EMA snapshots of the unfrozen sub-modules + joint_tf
        ema_state_dec = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("d4rt.encoder.")}
        ema_ik = copy.deepcopy(joint_tf).eval()

        train_ds2 = HandD4RTStreamingAnchorDataset(
            data_root=args.data_root,
            split="train",
            num_anchor_tubelets=6,
            num_scene_queries=256,
            virtual_size=args.stage2_steps * args.stage2_bs * args.stage2_accum + 128,
            datasets_weights=HAND10_CLEAN_WEIGHTS,
            optical_aug=True,
            seed=3033,
        )
        loader2 = DataLoader(
            train_ds2, batch_size=args.stage2_bs, shuffle=True, num_workers=6, pin_memory=True, drop_last=True
        )
        it2 = iter(loader2)

        t_s2 = time.time()
        run2 = {"loss": [], "rr": [], "ate": []}
        for step in range(1, args.stage2_steps + 1):
            opt2.param_groups[0]["lr"] = _lr_cos(step, args.stage2_steps, 3.0e-5, 40)
            opt2.param_groups[1]["lr"] = _lr_cos(step, args.stage2_steps, 1.5e-4, 40)
            opt2.zero_grad(set_to_none=True)

            loss_acc = 0.0
            for _ in range(args.stage2_accum):
                try:
                    batch = next(it2)
                except StopIteration:
                    it2 = iter(loader2)
                    batch = next(it2)

                video = batch["video"].to(device, non_blocking=True)
                ar = batch["aspect_ratio"].to(device, non_blocking=True)
                sq_b = {k: v.to(device, non_blocking=True) for k, v in batch["scene_queries"].items()}

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = forward_full_with_joint_tf(
                        model, joint_tf, video, ar, ref_cam_idx=0, extra_scene_queries=sq_b, freeze_encoder=True
                    )
                    loss_m, m_dict = compute_master_loss(pred, batch, ref_cam_idx=0, require_causal_covis=True)
                    # Add sharpened 2mm local/bone refinement on top of full master loss!
                    J_gt = batch["J_cam_gt"].to(device).float()
                    hv = batch["hand_valid"].to(device)
                    J_loc_gt = J_gt - J_gt[..., 0:1, :]
                    bones_m = pred["mano_xyz_local"][..., 1:, :] - pred["mano_xyz_local"][..., PARENTS_1_20, :]
                    bones_g = J_loc_gt[..., 1:, :] - J_loc_gt[..., PARENTS_1_20, :]
                    loss_sharp = (
                        6.0 * _masked_smooth_l1(pred["mano_xyz_local"], J_loc_gt, hv, beta=0.002)
                        + 5.0 * _masked_smooth_l1(bones_m, bones_g, hv, beta=0.002)
                    )
                    loss = (loss_m + loss_sharp) / float(args.stage2_accum)

                loss.backward()
                loss_acc += float(loss.item())
                if m_dict["mano_rr_mm"] > 0:
                    run2["rr"].append(m_dict["mano_rr_mm"])
                if m_dict["cam_ate_mm"] > 0:
                    run2["ate"].append(m_dict["cam_ate_mm"])

            torch.nn.utils.clip_grad_norm_(dec_params + ik_params, 2.0)
            opt2.step()
            run2["loss"].append(loss_acc)

            # EMA update
            with torch.no_grad():
                sd_now = model.state_dict()
                for k in ema_state_dec:
                    if sd_now[k].is_floating_point():
                        ema_state_dec[k].mul_(0.992).add_(sd_now[k].detach(), alpha=0.008)
                    else:
                        ema_state_dec[k].copy_(sd_now[k])
            ema_update(ema_ik, joint_tf, decay=0.992)

            if step % 50 == 0 or step == 1:
                dt = (time.time() - t_s2) / step
                print(
                    f"[S2 step {step:4d}/{args.stage2_steps}] {dt:.2f}s/it | "
                    f"loss={np.mean(run2['loss']):.3f} | RR={np.mean(run2['rr']) if run2['rr'] else 0:.2f}mm | "
                    f"ATE={np.mean(run2['ate']) if run2['ate'] else 0:.1f}mm",
                    flush=True,
                )
                for k in run2:
                    run2[k].clear()

            if step in (400, args.stage2_steps):
                # Swap EMA decoder weights in for eval, then restore raw
                raw_backup = {k: model.state_dict()[k].detach().clone() for k in ema_state_dec}
                model.load_state_dict(ema_state_dec, strict=False)
                res_s2 = evaluate_detailed(model, eval_cache, device, override_head=ema_ik, override_kind="joint_tf", full_mode=True)
                print_summary_table(f"S2@{step} EMA (Unfrozen Decoder + 2L 21-Joint TF IK)", res_s2)
                all_results["stages"][f"s2_{step}_ema"] = res_s2

                model.load_state_dict(raw_backup, strict=False)
                if step == args.stage2_steps:
                    res_s2_raw = evaluate_detailed(model, eval_cache, device, override_head=joint_tf, override_kind="joint_tf", full_mode=True)
                    print_summary_table(f"S2@{step} RAW (Unfrozen Decoder + 2L 21-Joint TF IK)", res_s2_raw)
                    all_results["stages"][f"s2_{step}_raw"] = res_s2_raw

                with open(out_dir / "results.json", "w") as f:
                    json.dump(all_results, f, indent=2)

                model.d4rt.encoder.eval()
                model.d4rt.decoder.train()
                model.d4rt.heads.train()
                model.d4rt.query_embedder.train()
                model.ucpe.train()
                joint_tf.train()

        torch.save(
            {
                "ckpt_step": ckpt_step,
                "joint_tf_ema": ema_ik.state_dict(),
                "joint_tf_raw": joint_tf.state_dict(),
                "dec_ema": {k: v.cpu() for k, v in ema_state_dec.items()},
                "results": all_results,
            },
            out_dir / "ckpt_joint_tf_ik.pt",
        )

    # Final compact side-by-side summary
    print("\n================ FINAL PA-MPJPE (mm) SIDE-BY-SIDE ================", flush=True)
    keys = [
        ("Base 19k MLP", "stage0_baseline"),
        ("S1 Ctrl MLP", f"s1_{args.stage1_steps}_ctrl_mlp"),
        ("S1 Joint-TF", f"s1_{args.stage1_steps}_joint_tf"),
    ]
    if args.stage2_steps > 0 and f"s2_{args.stage2_steps}_ema" in all_results["stages"]:
        keys.append(("S2 Dec+JTF", f"s2_{args.stage2_steps}_ema"))
    splits = list(eval_cache.keys())
    hdr = f"{'Method':<16} | " + " | ".join(f"{s:>10}" for s in splits)
    print("ALL HANDS (current protocol):", flush=True)
    print(hdr, flush=True)
    for label, rk in keys:
        if rk in all_results["stages"]:
            vals = " | ".join(f"{all_results['stages'][rk][s]['PA_all']:10.2f}" for s in splits)
            print(f"{label:<16} | {vals}", flush=True)
    print("\nIN-FRAME HANDS (>=18/21 joints visible):", flush=True)
    print(hdr, flush=True)
    for label, rk in keys:
        if rk in all_results["stages"]:
            vals = " | ".join(f"{all_results['stages'][rk][s]['PA_inf']:10.2f}" for s in splits)
            print(f"{label:<16} | {vals}", flush=True)
    print("\nALL DONE!", flush=True)


if __name__ == "__main__":
    main()
