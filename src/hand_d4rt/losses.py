"""Essence-First Geometric Losses for HandD4RT (Pure Version 1 Loss Objective).

Exact Version 1 (`exp1_hand_query`) loss formula, while also reporting read-only
`off_2d_px` and `part_3d_mm` diagnostics under `torch.no_grad()` for complete monitoring.
"""

from __future__ import annotations

from typing import Any
import torch
import torch.nn.functional as F

from .hand_d4rt import OPENPOSE21_PARENTS


def _masked_smooth_l1(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, beta: float = 0.02) -> torch.Tensor:
    diff = F.smooth_l1_loss(pred.float(), gt.float(), reduction="none", beta=beta)
    while diff.ndim > mask.ndim:
        diff = diff.mean(dim=-1)
    m = mask.float()
    return (diff * m).sum() / m.sum().clamp(min=1.0)


def compute_hand_d4rt_loss(
    pred: dict[str, Any],
    batch: dict[str, Any],
    ref_cam_idx: int = 0,
    image_hw: tuple[int, int] = (256, 256),
) -> tuple[torch.Tensor, dict[str, float]]:
    H, W = image_hw
    device = pred["T_wc"].device

    cam_T_raw = batch["cam_T_raw"].to(device).float()     # [B, T, 4, 4] T_{world <- cam_t}
    cam_valid = batch["cam_valid"].to(device)             # [B, T]
    J_cam_gt = batch["J_cam_gt"].to(device).float()       # [B, T, 2, 21, 3]
    hand_valid = batch["hand_valid"].to(device)           # [B, T, 2]
    K_gt = batch["K_gt"].to(device).float()               # [B, 3, 3]
    B, T = cam_valid.shape

    T_ref = cam_T_raw[:, ref_cam_idx]                     # [B, 4, 4]
    R_ref_inv = T_ref[:, :3, :3].transpose(-1, -2)        # [B, 3, 3]
    t_ref_inv = -(R_ref_inv @ T_ref[:, :3, 3].unsqueeze(-1)).squeeze(-1)
    T_ref_inv = torch.zeros_like(T_ref)
    T_ref_inv[:, :3, :3] = R_ref_inv
    T_ref_inv[:, :3, 3] = t_ref_inv
    T_ref_inv[:, 3, 3] = 1.0

    T_ref_from_t_gt = T_ref_inv.unsqueeze(1) @ cam_T_raw  # [B, T, 4, 4]
    ref_pair_valid = cam_valid & cam_valid[:, ref_cam_idx : ref_cam_idx + 1]  # [B, T]

    R_gt_rel = T_ref_from_t_gt[:, :, :3, :3].unsqueeze(2)               # [B, T, 1, 3, 3]
    t_gt_rel = T_ref_from_t_gt[:, :, :3, 3].unsqueeze(2).unsqueeze(3)   # [B, T, 1, 1, 3]
    J_ref_gt = (J_cam_gt @ R_gt_rel.transpose(-1, -2)) + t_gt_rel       # [B, T, 2, 21, 3]
    hand_ref_valid = hand_valid & ref_pair_valid.unsqueeze(-1)          # [B, T, 2]

    fx = K_gt[:, 0, 0].view(B, 1, 1, 1).clamp(min=20.0)
    fy = K_gt[:, 1, 1].view(B, 1, 1, 1).clamp(min=20.0)
    cx = K_gt[:, 0, 2].view(B, 1, 1, 1)
    cy = K_gt[:, 1, 2].view(B, 1, 1, 1)
    z_gt_safe = J_cam_gt[..., 2].clamp(min=0.05)
    u_gt = (fx * (J_cam_gt[..., 0] / z_gt_safe) + cx) / float(W - 1)
    v_gt = (fy * (J_cam_gt[..., 1] / z_gt_safe) + cy) / float(H - 1)
    uv_gt = torch.stack([u_gt, v_gt], dim=-1)                           # [B, T, 2, 21, 2]
    in_img_j = hand_valid.unsqueeze(-1) & (u_gt >= -0.05) & (u_gt <= 1.05) & (v_gt >= -0.05) & (v_gt <= 1.05)

    # =========================================================================
    # 1. Exact Version 1 Hand Point Query Losses
    # =========================================================================
    loss_q_xyz_cam = _masked_smooth_l1(pred["query_xyz_cam"], J_cam_gt, hand_valid, beta=0.02)
    loss_q_xyz_ref = _masked_smooth_l1(pred["query_xyz_ref"], J_ref_gt, hand_ref_valid, beta=0.02)
    loss_q_uv_p1 = _masked_smooth_l1(pred["query_uv_p1"], uv_gt, in_img_j, beta=0.01)
    loss_q_uv = _masked_smooth_l1(pred["query_uv"], uv_gt, in_img_j, beta=0.01)

    vis_gt_j = in_img_j.float()
    vis_known_j = batch["exist_known"].to(device).unsqueeze(-1).expand_as(vis_gt_j).float()
    bce_j = F.binary_cross_entropy_with_logits(pred["query_vis_logits"].float(), vis_gt_j, reduction="none")
    loss_q_vis = (bce_j * vis_known_j).sum() / vis_known_j.sum().clamp(min=1.0)

    L_hand_query = (
        6.0 * loss_q_xyz_cam
        + 6.0 * loss_q_xyz_ref
        + 4.0 * loss_q_uv_p1
        + 6.0 * loss_q_uv
        + 0.25 * loss_q_vis
    )

    # =========================================================================
    # 2. Exact Version 1 MANO 2D-Image / 3D-Geometry / Metric-Scale Unification Losses
    # =========================================================================
    J_local_gt = J_cam_gt - J_cam_gt[..., 0:1, :]
    parents = list(OPENPOSE21_PARENTS)[1:]
    bones_mano = pred["mano_xyz_local"][..., 1:, :] - pred["mano_xyz_local"][..., parents, :]
    bones_gt = J_local_gt[..., 1:, :] - J_local_gt[..., parents, :]

    loss_mano_local = _masked_smooth_l1(pred["mano_xyz_local"], J_local_gt, hand_valid, beta=0.01)
    loss_mano_bones = _masked_smooth_l1(bones_mano, bones_gt, hand_valid, beta=0.005)
    loss_mano_cam = _masked_smooth_l1(pred["mano_xyz_cam"], J_cam_gt, hand_valid, beta=0.02)
    loss_mano_uv = _masked_smooth_l1(pred["mano_uv"], uv_gt, in_img_j, beta=0.01)
    loss_uv_unity = _masked_smooth_l1(pred["mano_uv"], pred["query_uv"].detach(), in_img_j, beta=0.005)

    exist_known = batch["exist_known"].to(device).float()
    exists_gt = batch["exists_gt"].to(device).float()
    bce_ex = F.binary_cross_entropy_with_logits(pred["hand_exist_logits"].float(), exists_gt, reduction="none")
    loss_exist = (bce_ex * exist_known).sum() / exist_known.sum().clamp(min=1.0)

    has_beta = batch["has_beta_gt"].to(device)
    loss_beta = _masked_smooth_l1(pred["betas"], batch["betas_gt"].to(device), has_beta, beta=0.1)

    K_pred = pred["K_px"].float()
    loss_K = 0.5 * (
        F.smooth_l1_loss(torch.log(K_pred[:, 0, 0].clamp(min=30.0)), torch.log(K_gt[:, 0, 0].clamp(min=30.0)), beta=0.05)
        + F.smooth_l1_loss(torch.log(K_pred[:, 1, 1].clamp(min=30.0)), torch.log(K_gt[:, 1, 1].clamp(min=30.0)), beta=0.05)
    )

    L_mano_unify = (
        8.0 * loss_mano_local
        + 6.0 * loss_mano_bones
        + 6.0 * loss_mano_cam
        + 4.0 * loss_mano_uv
        + 1.0 * loss_uv_unity
        + 0.3 * loss_exist
        + 0.2 * loss_beta
        + 1.0 * loss_K
    )

    # =========================================================================
    # 3. Exact Version 1 Forced Static-Point Fitted Camera Pose & Scene Geometry Losses
    # =========================================================================
    T_wc_pred = pred["T_wc"].float()
    loss_cam_t = _masked_smooth_l1(T_wc_pred[..., :3, 3], T_ref_from_t_gt[..., :3, 3], ref_pair_valid, beta=0.02)
    loss_cam_R = _masked_smooth_l1(T_wc_pred[..., :3, :3], T_ref_from_t_gt[..., :3, :3], ref_pair_valid, beta=0.02)

    P_self = pred["static_pts_self"]
    P_ref = pred["static_pts_ref"]
    w_stat = pred["static_weights"]
    R_gt_s = T_ref_from_t_gt[:, :, :3, :3]
    t_gt_s = T_ref_from_t_gt[:, :, :3, 3].unsqueeze(2)
    P_self_in_ref_gt = (P_self @ R_gt_s.transpose(-1, -2)) + t_gt_s
    rigidity_err = F.smooth_l1_loss(P_self_in_ref_gt, P_ref, reduction="none", beta=0.03).mean(dim=-1)
    w_rig = w_stat * ref_pair_valid.unsqueeze(-1).float()
    loss_static_rigidity = (rigidity_err * w_rig).sum() / w_rig.sum().clamp(min=1.0)

    loss_mano_world = _masked_smooth_l1(pred["mano_xyz_world"], J_ref_gt, hand_ref_valid, beta=0.02)

    loss_scene_q = torch.tensor(0.0, device=device)
    if "scene_query_xyz" in pred and "scene_queries" in batch:
        sq = batch["scene_queries"]
        sq_val = sq["valid"].to(device)
        if sq_val.sum() > 0:
            loss_scene_q = _masked_smooth_l1(pred["scene_query_xyz"], sq["xyz_gt"].to(device), sq_val, beta=0.03)

    L_static_cam = (
        3.0 * loss_cam_t
        + 2.0 * loss_cam_R
        + 2.0 * loss_static_rigidity
        + 5.0 * loss_mano_world
        + 2.0 * loss_scene_q
    )

    total_loss = L_hand_query + L_mano_unify + L_static_cam + pred.get("_aux_zero", 0.0)

    # =========================================================================
    # Read-Only Diagnostic Metrics (including partial/out-of-frame observability)
    # =========================================================================
    with torch.no_grad():
        q_cam_mm = 0.0
        q_ref_mm = 0.0
        mano_rr_mm = 0.0
        mano_cam_mm = 0.0
        mano_world_mm = 0.0
        part_3d_mm = 0.0
        q_uv_px = 0.0
        mano_uv_px = 0.0
        off_2d_px = 0.0
        cam_ate_mm = 0.0

        front_z = J_cam_gt[..., 2] > 0.08
        in_img_strict = hand_valid.unsqueeze(-1) & front_z & (u_gt >= 0.0) & (u_gt <= 1.0) & (v_gt >= 0.0) & (v_gt <= 1.0)
        out_frustum_j = hand_valid.unsqueeze(-1) & front_z & (u_gt >= -0.75) & (u_gt <= 1.75) & (v_gt >= -0.75) & (v_gt <= 1.75) & (~in_img_strict)

        if hand_valid.any():
            per_hand_cam_mm = (pred["mano_xyz_cam"] - J_cam_gt).norm(dim=-1).mean(-1) * 1000.0
            q_cam_mm = float(((pred["query_xyz_cam"] - J_cam_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_valid].mean().item())
            mano_cam_mm = float(per_hand_cam_mm[hand_valid].mean().item())
            mano_rr_mm = float(((pred["mano_xyz_local"] - J_local_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_valid].mean().item())
            partial_or_out_mask = hand_valid & (in_img_strict.sum(dim=-1) < 21)
            if partial_or_out_mask.any():
                part_3d_mm = float(per_hand_cam_mm[partial_or_out_mask].mean().item())
        if hand_ref_valid.any():
            q_ref_mm = float(((pred["query_xyz_ref"] - J_ref_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_ref_valid].mean().item())
            mano_world_mm = float(((pred["mano_xyz_world"] - J_ref_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_ref_valid].mean().item())

        scale_px = torch.tensor([float(W - 1), float(H - 1)], device=device)
        if in_img_j.any():
            q_uv_px = float((((pred["query_uv"] - uv_gt) * scale_px).norm(dim=-1))[in_img_j].mean().item())
            mano_uv_px = float((((pred["mano_uv"] - uv_gt) * scale_px).norm(dim=-1))[in_img_j].mean().item())
        if out_frustum_j.any():
            off_2d_px = float((((pred["mano_uv"] - uv_gt) * scale_px).norm(dim=-1))[out_frustum_j].mean().item())
        if ref_pair_valid.any():
            cam_ate_mm = float(((T_wc_pred[..., :3, 3] - T_ref_from_t_gt[..., :3, 3]).norm(dim=-1) * 1000.0)[ref_pair_valid].mean().item())
        focal_err_pct = float(((K_pred[:, 0, 0] - K_gt[:, 0, 0]).abs() / K_gt[:, 0, 0].clamp(min=1.0)).mean().item() * 100.0)

    metrics = {
        "loss": float(total_loss.item()),
        "L_q": float(L_hand_query.item()),
        "L_mano": float(L_mano_unify.item()),
        "L_cam": float(L_static_cam.item()),
        "q_2d_px": q_uv_px,
        "mano_2d_px": mano_uv_px,
        "off_2d_px": off_2d_px,
        "q_cam_mm": q_cam_mm,
        "q_ref_mm": q_ref_mm,
        "mano_rr_mm": mano_rr_mm,
        "mano_cam_mm": mano_cam_mm,
        "mano_world_mm": mano_world_mm,
        "part_3d_mm": part_3d_mm,
        "cam_ate_mm": cam_ate_mm,
        "s_metric": float(pred["s_metric"].mean().item()),
        "f_err_pct": focal_err_pct,
    }
    return total_loss, metrics
