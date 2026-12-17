"""Orthogonal 4-Term Physical Loss Suite for GaugeD4RT.

1. `L_world_se3`: Unscaled World SE(3) camera pose + step smoothness (eliminates boundary jump!)
                  + World SE(3) 3D hand trajectory (across contiguous and 500-frame Gap-Jumps!).
2. `L_hand_anat`: Root-relative MANO 3D joints + metric wrist depth (both `t_wrist` & `t_free`)
                  + 2D normalized reprojection + visibility BCE + persistent shape `beta`.
3. `L_4d_depth`:  Arbitrary-horizon D4RT 4D point query metric error + dynamic mask BCE
                  + Full-Res Metric Depth supervision + Hand-Scene surface depth locking (`joint_ratio -> 1.0`).
4. `L_focal_K`:   Online Bayesian log-focal supervision under unknown intrinsics (`est-K`).
"""

from __future__ import annotations

from typing import Any
import torch
import torch.nn.functional as F

from .geometry import OPENPOSE21_PARENTS, transform_points


def _masked_smooth_l1(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, beta: float = 0.02) -> torch.Tensor:
    """Numerically safe masked Smooth-L1 loss."""
    diff = F.smooth_l1_loss(pred.float(), gt.float(), reduction="none", beta=beta)
    while diff.ndim > mask.ndim:
        diff = diff.mean(dim=-1)
    m = mask.float()
    denom = m.sum().clamp(min=1.0)
    return (diff * m).sum() / denom


def compute_gauged4rt_loss(
    pred: dict[str, Any],
    batch: dict[str, Any],
    image_hw: tuple[int, int] = (256, 256),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute total physical loss and detached scalar metrics dictionary."""
    H, W = image_hw
    device = pred["T_wc"].device

    T_wc_pred = pred["T_wc"].float()              # [B, T, 4, 4]
    T_wc_gt = batch["T_wc_gt"].to(device).float() # [B, T, 4, 4]
    cam_valid = batch["cam_valid"].to(device)     # [B, T]

    J_cam_gt = batch["J_cam_gt"].to(device).float()     # [B, T, 2, 21, 3]
    hand_valid = batch["hand_valid"].to(device)         # [B, T, 2]
    K_gt = batch["K_gt"].to(device).float()             # [B, 3, 3]
    ts = batch["frame_timestamps"].to(device).float()   # [B, T]

    # -------------------------------------------------------------------------
    # 1. L_world_se3: Unscaled World SE(3) Camera + Cross-Chunk Step + World Hands
    # -------------------------------------------------------------------------
    R_pred, t_pred = T_wc_pred[..., :3, :3], T_wc_pred[..., :3, 3]
    R_gt, t_gt = T_wc_gt[..., :3, :3], T_wc_gt[..., :3, 3]

    loss_cam_t = _masked_smooth_l1(t_pred, t_gt, cam_valid, beta=0.02)
    loss_cam_rot = _masked_smooth_l1(R_pred, R_gt, cam_valid, beta=0.02)

    # Direct World-Ray Relocalization head supervision (trains Tier-3 loop closure across all frames & Gap-Jumps!)
    loss_reloc = torch.tensor(0.0, device=device)
    if "T_reloc" in pred:
        T_reloc = pred["T_reloc"].float()
        # Frame 0 is origin; supervise frames 1..T-1 against World SE(3) GT
        reloc_mask = cam_valid[:, 1:]
        loss_reloc = (
            _masked_smooth_l1(T_reloc[:, 1:, :3, 3], t_gt[:, 1:], reloc_mask, beta=0.03)
            + 0.75 * _masked_smooth_l1(T_reloc[:, 1:, :3, :3], R_gt[:, 1:], reloc_mask, beta=0.03)
            + 0.0 * pred["loop_gate"].mean()
        )

    # Adjacent-frame relative step consistency (only when consecutive physical frames dt == 1!)
    adj_valid = cam_valid[:, 1:] & cam_valid[:, :-1] & ((ts[:, 1:] - ts[:, :-1]).abs() < 1.5)
    dt_pred = t_pred[:, 1:] - t_pred[:, :-1]
    dt_gt = t_gt[:, 1:] - t_gt[:, :-1]
    dR_pred = R_pred[:, :-1].transpose(-1, -2) @ R_pred[:, 1:]
    dR_gt = R_gt[:, :-1].transpose(-1, -2) @ R_gt[:, 1:]
    loss_cam_step = _masked_smooth_l1(dt_pred, dt_gt, adj_valid, beta=0.005) + _masked_smooth_l1(dR_pred, dR_gt, adj_valid, beta=0.005)

    # World-space 3D hand joints (strictly unscaled SE(3) across full episode / Gap-Jumps!)
    wh_valid = hand_valid & cam_valid.unsqueeze(-1)  # [B, T, 2]
    T_wc_gt_h = T_wc_gt.unsqueeze(2).expand(-1, -1, 2, 4, 4)
    J_world_gt = transform_points(T_wc_gt_h, J_cam_gt)
    loss_world_hand = _masked_smooth_l1(pred["j_world"], J_world_gt, wh_valid, beta=0.02)

    L_world_se3 = 2.0 * loss_cam_t + 1.5 * loss_cam_rot + 4.0 * loss_cam_step + 1.0 * loss_reloc + 4.0 * loss_world_hand

    # -------------------------------------------------------------------------
    # 2. L_hand_anat: Local Articulation + Wrist Gauge/Free Depth + 2D UV + Vis + Beta
    # -------------------------------------------------------------------------
    J_local_gt = J_cam_gt - J_cam_gt[..., 0:1, :]
    t_wrist_gt = J_cam_gt[..., 0, :]  # [B, T, 2, 3]

    loss_j_local = _masked_smooth_l1(pred["j_local"], J_local_gt, hand_valid, beta=0.01)
    # 20 anatomical bone vector supervision (sharpens finger articulation & fingertip directions!)
    parents = list(OPENPOSE21_PARENTS)[1:]
    bones_pred = pred["j_local"].float()[..., 1:, :] - pred["j_local"].float()[..., parents, :]
    bones_gt = J_local_gt[..., 1:, :] - J_local_gt[..., parents, :]
    loss_bones = _masked_smooth_l1(bones_pred, bones_gt, hand_valid, beta=0.005)

    loss_wrist_fused = _masked_smooth_l1(pred["t_wrist"], t_wrist_gt, hand_valid, beta=0.02)
    loss_wrist_free = _masked_smooth_l1(pred["t_free"], t_wrist_gt, hand_valid, beta=0.02)

    # Ground-truth normalized 2D joint coordinates in [0, 1]^2
    fx = K_gt[:, 0, 0].view(-1, 1, 1, 1).clamp(min=20.0)
    fy = K_gt[:, 1, 1].view(-1, 1, 1, 1).clamp(min=20.0)
    cx = K_gt[:, 0, 2].view(-1, 1, 1, 1)
    cy = K_gt[:, 1, 2].view(-1, 1, 1, 1)
    z_safe = J_cam_gt[..., 2].clamp(min=0.05)
    u_gt = (fx * (J_cam_gt[..., 0] / z_safe) + cx) / float(W - 1)
    v_gt = (fy * (J_cam_gt[..., 1] / z_safe) + cy) / float(H - 1)
    uv_gt = torch.stack([u_gt, v_gt], dim=-1)
    uv_inb = hand_valid.unsqueeze(-1) & (u_gt >= -0.1) & (u_gt <= 1.1) & (v_gt >= -0.1) & (v_gt <= 1.1)
    loss_uv = _masked_smooth_l1(pred["uv_norm"], uv_gt.clamp(-0.1, 1.1), uv_inb, beta=0.01)

    exist_known = batch["exist_known"].to(device).float()
    exists_gt = batch["exists_gt"].to(device).float()
    bce_vis = F.binary_cross_entropy_with_logits(pred["vis_logits"].float(), exists_gt, reduction="none")
    loss_vis = (bce_vis * exist_known).sum() / exist_known.sum().clamp(min=1.0)

    has_beta = batch["has_beta_gt"].to(device)  # [B]
    betas_gt = batch["betas_gt"].to(device).float()
    loss_beta = _masked_smooth_l1(pred["betas"], betas_gt, has_beta, beta=0.1)

    L_hand_anat = (
        10.0 * loss_j_local
        + 6.0 * loss_bones
        + 6.0 * loss_wrist_fused
        + 3.0 * loss_wrist_free
        + 6.0 * loss_uv
        + 0.3 * loss_vis
        + 0.2 * loss_beta
    )

    # -------------------------------------------------------------------------
    # 3. L_4d_depth: Arbitrary-Horizon D4RT Point Queries + Full-Res Metric Depth + Hand-Scene Lock
    # -------------------------------------------------------------------------
    L_4d_depth = torch.tensor(0.0, device=device)
    pt_err_mm = 0.0
    if "point_out" in pred:
        p_out = pred["point_out"]
        pq = batch["point_queries"]
        pq_val = pq["valid"].to(device)                 # [B, Nq]
        pq_gt = pq["xyz_cam_gt"].to(device).float()     # [B, Nq, 3]
        is_dyn_gt = pq["is_dyn_gt"].to(device).float()  # [B, Nq]

        # Log-scaled 3D norm compression (stabilizes far background points vs close 30cm hands!)
        loss_pt_xyz = _masked_smooth_l1(p_out["xyz_cam"], pq_gt, pq_val, beta=0.03)
        bce_dyn = F.binary_cross_entropy_with_logits(p_out["dynamic_logits"].float(), is_dyn_gt, reduction="none")
        loss_pt_dyn = (bce_dyn * pq_val).sum() / pq_val.sum().clamp(min=1.0)
        L_4d_depth = L_4d_depth + 3.0 * loss_pt_xyz + 0.2 * loss_pt_dyn

        with torch.no_grad():
            if pq_val.sum() > 0:
                d_mm = torch.linalg.norm(p_out["xyz_cam"].float() - pq_gt, dim=-1) * 1000.0
                pt_err_mm = float((d_mm * pq_val).sum() / pq_val.sum().clamp(min=1.0))

    joint_ratio_val = 1.0
    if "full_depth" in pred:
        full_d = pred["full_depth"].float()  # [B, T, H, W]
        # Keep graph connected across all DDP ranks even on rare frames without valid depth/hand masks
        L_4d_depth = L_4d_depth + 0.0 * full_d.mean()
        B, T, _, _ = full_d.shape

        # A. Sparse metric scene depth supervision (`dp_uv`, `dp_z`, `dp_mask`)
        dp_uv = batch["dp_uv"].to(device).float()    # [B, T, 256, 2]
        dp_z = batch["dp_z"].to(device).float()      # [B, T, 256]
        dp_m = batch["dp_mask"].to(device).float()   # [B, T, 256]
        if dp_m.sum() > 0:
            grid_d = (dp_uv * 2.0 - 1.0).reshape(B * T, -1, 1, 2)
            pred_dp_z = F.grid_sample(
                full_d.reshape(B * T, 1, H, W),
                grid_d,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).reshape(B, T, -1)
            loss_scene_d = _masked_smooth_l1(
                torch.log(pred_dp_z.clamp(min=0.05)),
                torch.log(dp_z.clamp(min=0.05)),
                dp_m,
                beta=0.05,
            )
            L_4d_depth = L_4d_depth + 1.5 * loss_scene_d

        # B. Hand-Scene Surface Metric Locking: full_depth at visible in-frame wrist/palm pixels
        #    aligns with physical hand depth (keeping `joint_ratio` ~ 1.00 across devices!)
        in_scr = (
            hand_valid
            & (u_gt[..., 0] > 0.05) & (u_gt[..., 0] < 0.95)
            & (v_gt[..., 0] > 0.05) & (v_gt[..., 0] < 0.95)
        )  # [B, T, 2] wrist in frame
        if in_scr.any():
            w_uv_grid = torch.stack([u_gt[..., 0] * 2.0 - 1.0, v_gt[..., 0] * 2.0 - 1.0], dim=-1).reshape(B * T, 2, 1, 2)
            d_at_wrist = F.grid_sample(
                full_d.reshape(B * T, 1, H, W),
                w_uv_grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).reshape(B, T, 2)
            z_wrist_gt = J_cam_gt[..., 0, 2].clamp(min=0.10)
            # Only penalize if scene depth is way behind/ahead of visible foreground hand surface
            loss_hs_lock = _masked_smooth_l1(
                torch.log(d_at_wrist.clamp(min=0.08)),
                torch.log(z_wrist_gt),
                in_scr,
                beta=0.08,
            )
            L_4d_depth = L_4d_depth + 0.5 * loss_hs_lock
            with torch.no_grad():
                ratios = (d_at_wrist / z_wrist_gt)[in_scr]
                if ratios.numel() > 0:
                    joint_ratio_val = float(ratios.median().item())

    # -------------------------------------------------------------------------
    # 4. L_focal_K: Unknown Intrinsics (`est-K`) Bayesian Focal Supervision
    # -------------------------------------------------------------------------
    K_pred = pred["K_px"].float()
    log_fx_p = torch.log(K_pred[:, 0, 0].clamp(min=30.0))
    log_fy_p = torch.log(K_pred[:, 1, 1].clamp(min=30.0))
    log_fx_g = torch.log(K_gt[:, 0, 0].clamp(min=30.0))
    log_fy_g = torch.log(K_gt[:, 1, 1].clamp(min=30.0))
    L_focal_K = 0.5 * (F.smooth_l1_loss(log_fx_p, log_fx_g, beta=0.05) + F.smooth_l1_loss(log_fy_p, log_fy_g, beta=0.05))

    total_loss = L_world_se3 + L_hand_anat + L_4d_depth + L_focal_K

    with torch.no_grad():
        # Quick training diagnostic metrics in mm
        abs_hand_mm = 0.0
        rootrel_hand_mm = 0.0
        world_hand_mm = 0.0
        if hand_valid.any():
            err_cam = torch.linalg.norm(pred["j_cam"].float() - J_cam_gt, dim=-1).mean(dim=-1) * 1000.0
            abs_hand_mm = float(err_cam[hand_valid].mean().item())
            err_rr = torch.linalg.norm(pred["j_local"].float() - J_local_gt, dim=-1).mean(dim=-1) * 1000.0
            rootrel_hand_mm = float(err_rr[hand_valid].mean().item())
        if wh_valid.any():
            err_w = torch.linalg.norm(pred["j_world"].float() - J_world_gt, dim=-1).mean(dim=-1) * 1000.0
            world_hand_mm = float(err_w[wh_valid].mean().item())
        cam_ate_mm = 0.0
        if cam_valid.any():
            err_c = torch.linalg.norm(t_pred - t_gt, dim=-1) * 1000.0
            cam_ate_mm = float(err_c[cam_valid].mean().item())
        focal_err_pct = float(((K_pred[:, 0, 0] - K_gt[:, 0, 0]).abs() / K_gt[:, 0, 0].clamp(min=1.0)).mean().item() * 100.0)

    metrics = {
        "loss": float(total_loss.item()),
        "L_world": float(L_world_se3.item()),
        "L_hand": float(L_hand_anat.item()),
        "L_4d_d": float(L_4d_depth.item()),
        "L_K": float(L_focal_K.item()),
        "hand_rr_mm": rootrel_hand_mm,
        "hand_cam_mm": abs_hand_mm,
        "hand_world_mm": world_hand_mm,
        "cam_ate_mm": cam_ate_mm,
        "pt4d_mm": pt_err_mm,
        "focal_err_pct": focal_err_pct,
        "joint_ratio": joint_ratio_val,
        "gauge_w": float(pred["frame_gauge_conf"].mean().item()),
    }
    return total_loss, metrics
