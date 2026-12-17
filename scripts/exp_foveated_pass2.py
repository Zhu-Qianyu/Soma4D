"""Controlled Experiment: Foveated Pass-2 High-Resolution Hand Query Refiner (DINOv2 ViT-B/14 on 384px).

Completely isolated from `exp_master_30k` and `A0-A3` (zero edits to production files).
Keeps the entire 1B Open-D4RT `256x256` Block-Causal 4D Encoder + Decoder FROZEN (`600 MB` KV-cache,
zero-drift camera & 720p dense mapping untouched!), and trains ONLY `FoveatedPass2HandRefiner`:
- Zero external detector: crops `168x168` (`12x12 = 144` DINOv2 tokens) hand ROIs directly from
  pixel-aligned `384x384` frames (`fe2_data_384`) guided by Pass-2 `uv_q`.
- Zero-init residual over pretrained `step 19k` `mano_mlp` -> Step 0 starts at exact 0.00 mm parity!
- Evaluates PA-MPJPE (`all`, `in-frame`, `palm`, `tips`), `RR`, `cam`, `2D`, and per-frame runtime
  overhead across `h2o`, `hot3d`, `arctic`, `ace`, `hot3d_fish`, and `arctic_fish`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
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

from hand_d4rt.dataset import _load_rgb
from hand_d4rt.dataset_streaming import HandD4RTStreamingAnchorDataset
from hand_d4rt.dataset_ucpe import HandD4RTUCPEClipDataset, _warp_pinhole_to_universal_lens
from hand_d4rt.foveated_hand_refiner import FoveatedPass2HandRefiner
from hand_d4rt.hand_d4rt import OPENPOSE21_PARENTS, rot6d_to_matrix
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, LOG_S_MIN, LOG_S_PRIOR, _masked_smooth_l1
from hand_d4rt.hand_d4rt_ucpe import (
    HandD4RTUCPEConfig,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    unify_mano_wrist_unit_rays,
    unproject_universal_rays,
)
from hand_d4rt.streaming_anchor import encode_video_anchor_causal


FOVEATED384_HAND_WEIGHTS: dict[str, float] = {
    "hot3d": 0.26,
    "arctic": 0.20,
    "h2o": 0.14,
    "hoi4d": 0.11,
    "oakink": 0.08,
    "taco": 0.06,
    "dexycb": 0.10,
    "ho3d": 0.05,
}

PALM_IDX = [0, 1, 5, 9, 13, 17]
TIP_IDX = [4, 8, 12, 16, 20]
PARENTS_1_20 = list(OPENPOSE21_PARENTS)[1:]


@torch.amp.autocast("cuda", enabled=False)
def _pa_per_joint_mm(jp: torch.Tensor, jg: torch.Tensor) -> torch.Tensor:
    jp = jp.float()
    jg = jg.float()
    p_c = jp - jp.mean(dim=1, keepdim=True)
    g_c = jg - jg.mean(dim=1, keepdim=True)
    cov = torch.einsum("mji,mjk->mik", p_c, g_c) / 21.0
    U, S_v, Vh = torch.linalg.svd(cov)
    det = torch.linalg.det(Vh.transpose(-1, -2) @ U.transpose(-1, -2))
    S_mat = torch.eye(3, device=jp.device, dtype=torch.float32).unsqueeze(0).repeat(len(jp), 1, 1)
    S_mat[:, 2, 2] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    R_pa = Vh.transpose(-1, -2) @ S_mat @ U.transpose(-1, -2)
    var_p = (p_c ** 2).sum(dim=(1, 2)) / 21.0
    sc = (S_v[:, 0] + S_v[:, 1] + S_v[:, 2] * S_mat[:, 2, 2]) / var_p.clamp(min=1e-10)
    p_aligned = sc.view(-1, 1, 1) * (p_c @ R_pa.transpose(-1, -2))
    return (p_aligned - g_c).norm(dim=-1) * 1000.0


def _load_hi_frames(
    data_root_384: Path,
    ds: str,
    uid: str,
    f_idx: np.ndarray,
    fallback_256: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Load exact pixel-aligned 384x384 frames from `fe2_data_384` if present, else fallback to 256."""
    f_dir = data_root_384 / ds / "frames" / uid
    if not f_dir.is_dir():
        return fallback_256, False
    p0 = f_dir / f"{int(f_idx[0]):05d}.jpg"
    if not p0.exists():
        return fallback_256, False
    frames = np.stack([_load_rgb(f_dir / f"{int(fi):05d}.jpg", (384, 384)) for fi in f_idx], axis=0)
    return torch.from_numpy(frames), True


class FoveatedTrainDataset(HandD4RTStreamingAnchorDataset):
    """Streaming anchor dataset returning BOTH exact `video` (256x256) and aligned `video_hi` (384x384)."""

    def __init__(self, data_root_384: str | Path, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.data_root_384 = Path(data_root_384)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + idx * 104729 + os.getpid() * 31)
        ds = str(rng.choice(self.ds_names, p=self.ds_probs))
        units = self.ds_units[ds]
        uid, _ = units[int(rng.integers(0, len(units)))]

        unit_path = self.data_root / ds / "units" / f"{uid}.npz"
        f_dir_256 = self.data_root / ds / "frames" / uid

        with np.load(unit_path) as z:
            n_f = int(z["hand_valid"].shape[0])
            if "cam_T" in z and "cam_valid" in z:
                cam_T_full = np.asarray(z["cam_T"], dtype=np.float32)
                cam_valid_full = np.asarray(z["cam_valid"], dtype=bool)
            else:
                cam_T_full = np.broadcast_to(np.eye(4, dtype=np.float32), (n_f, 4, 4)).copy()
                cam_valid_full = np.zeros((n_f,), dtype=bool)
            f_idx = self._sample_two_tier_indices(n_f, cam_T_full, cam_valid_full, rng)

            K256 = np.asarray(z["K256"], dtype=np.float32)
            aspect = float(z["aspect"]) if "aspect" in z else 1.0
            hand_valid = np.asarray(z["hand_valid"][f_idx], dtype=bool)
            J_cam = np.asarray(z["J_cam"][f_idx], dtype=np.float32)
            betas = np.asarray(z["betas"], dtype=np.float32)
            exist_known = np.asarray(z["exist_known"][f_idx], dtype=bool) if "exist_known" in z else np.ones_like(hand_valid)
            exists = np.asarray(z["exists"][f_idx], dtype=np.float32) if "exists" in z else hand_valid.astype(np.float32)

        bad_hand = ~np.all(np.isfinite(J_cam.reshape(self.clip_frames, 2, -1)), axis=-1)
        if bad_hand.any():
            J_cam[bad_hand] = 0.0
            hand_valid[bad_hand] = False

        frames_256 = np.stack([_load_rgb(f_dir_256 / f"{int(fi):05d}.jpg", (256, 256)) for fi in f_idx], axis=0)
        video_256 = torch.from_numpy(frames_256)
        video_hi, has_hi = _load_hi_frames(self.data_root_384, ds, uid, f_idx, video_256)
        if not has_hi:
            video_hi = F.interpolate(video_256, size=(384, 384), mode="bilinear", align_corners=False)

        cam_params = np.array([K256[0, 0], K256[1, 1], K256[0, 2], K256[1, 2], 1.0, 0.0], dtype=np.float32)
        if self.optical_aug and rng.random() < 0.30:
            alpha_tgt = float(rng.uniform(0.0, 0.95))
            dc_x = float(rng.uniform(-14.0, 14.0))
            dc_y = float(rng.uniform(-14.0, 14.0))
            fx_sc = float(rng.uniform(1.05, 1.32))
            cx256 = float(np.clip(float(K256[0, 2]) + dc_x, 85.0, 170.0))
            cy256 = float(np.clip(float(K256[1, 2]) + dc_y, 85.0, 170.0))
            video_256, cam_params = _warp_pinhole_to_universal_lens(
                video_256, K256, cx_tgt=cx256, cy_tgt=cy256, fx_scale=fx_sc, alpha_tgt=alpha_tgt, beta_tgt=0.0
            )
            scale_hi = 383.0 / 255.0
            K384 = K256.copy()
            K384[0, 0] *= scale_hi
            K384[1, 1] *= scale_hi
            K384[0, 2] *= scale_hi
            K384[1, 2] *= scale_hi
            video_hi, _ = _warp_pinhole_to_universal_lens(
                video_hi, K384, cx_tgt=cx256 * scale_hi, cy_tgt=cy256 * scale_hi, fx_scale=fx_sc, alpha_tgt=alpha_tgt, beta_tgt=0.0
            )

        return {
            "video": video_256,
            "video_hi": video_hi,
            "aspect_ratio": torch.tensor([aspect], dtype=torch.float32),
            "cam_params_gt": torch.from_numpy(cam_params),
            "J_cam_gt": torch.from_numpy(J_cam),
            "hand_valid": torch.from_numpy(hand_valid),
            "betas_gt": torch.from_numpy(betas),
            "has_beta_gt": torch.tensor(bool(np.abs(betas).sum() > 1e-4)),
            "exist_known": torch.from_numpy(exist_known),
            "exists_gt": torch.from_numpy(exists),
        }


def build_eval_cache_384(
    data_root_256: str | Path,
    data_root_384: str | Path,
    clips_per_ds: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic holdout cache with 100% parity `video` (256) + pixel-aligned `video_hi` (384)."""
    root_256 = Path(data_root_256)
    root_384 = Path(data_root_384)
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
        if not (root_256 / ds / "index.json").exists():
            continue
        eval_ds = HandD4RTUCPEClipDataset(
            data_root=root_256,
            split=sp,
            virtual_size=clips_per_ds,
            datasets_weights={ds: 1.0},
            optical_aug=False,
            eval_fisheye=is_fish,
            seed=777,
        )
        batches = []
        n_hi = 0
        for i in range(clips_per_ds):
            sample = eval_ds[i]
            uid = sample["unit_id"]
            # Replicate exact deterministic RNG from HandD4RTUCPEClipDataset.__getitem__ (non-train split)
            rng_e = np.random.default_rng(eval_ds.seed * 10_007 + i)
            ds_e = str(rng_e.choice(eval_ds.ds_names, p=eval_ds.ds_probs))
            uid_e, _ = eval_ds.ds_units[ds_e][int(rng_e.integers(0, len(eval_ds.ds_units[ds_e])))]
            assert uid_e == uid, f"RNG mismatch: {uid_e} != {uid}"
            with np.load(root_256 / ds / "units" / f"{uid}.npz", allow_pickle=False) as z:
                n_f = int(z["n"])
                K256 = np.asarray(z["K256"], dtype=np.float32)
            s0 = int(rng_e.integers(0, max(1, n_f - eval_ds.clip_frames + 1)))
            f_idx = s0 + np.arange(eval_ds.clip_frames)

            v256 = sample["video"]
            v_hi, has_hi = _load_hi_frames(root_384, ds, uid, f_idx, v256)
            if has_hi:
                n_hi += 1
                if is_fish:
                    # Apply the EXACT same deterministic eval_fisheye warp used in HandD4RTUCPEClipDataset!
                    scale_hi = 383.0 / 255.0
                    K384 = K256.copy()
                    K384[0, 0] *= scale_hi
                    K384[1, 1] *= scale_hi
                    K384[0, 2] *= scale_hi
                    K384[1, 2] *= scale_hi
                    v_hi, _ = _warp_pinhole_to_universal_lens(
                        v_hi,
                        K384,
                        cx_tgt=(float(K256[0, 2]) + 8.0) * scale_hi,
                        cy_tgt=(float(K256[1, 2]) - 6.0) * scale_hi,
                        fx_scale=1.18,
                        alpha_tgt=0.0,
                        beta_tgt=0.0,
                    )
                if i == 0:
                    l1_chk = float((F.interpolate(v_hi, size=(256, 256), mode="bilinear", align_corners=False) - v256).abs().mean().item() * 255.0)
                    assert l1_chk < 8.0, f"384 vs 256 misalignment on {name}/{uid}: L1={l1_chk:.2f}/255"
            else:
                v_hi = F.interpolate(v256, size=(384, 384), mode="bilinear", align_corners=False)
            sample["video_hi"] = v_hi
            batches.append(torch.utils.data.default_collate([sample]))
        cache[name] = batches
        print(f"  cached {name:12s}: {clips_per_ds} clips ({n_hi}/{clips_per_ds} native 384px)", flush=True)
    return cache


@torch.no_grad()
def extract_base_pass2_outputs(
    model: HandD4RTMaster,
    video: torch.Tensor,
    aspect_ratio: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Exact bit-for-bit frozen 1B Open-D4RT `256x256` Pass-2 extraction (causal encoder + base mano_mlp)."""
    B, T, _, H, W = video.shape
    device = video.device
    memory = encode_video_anchor_causal(
        model.d4rt, video, aspect_ratio=aspect_ratio, num_anchor_tubelets=model.num_anchor_tubelets
    )
    t_all = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)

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

    X_rel = X_q_cam_raw - X_q_cam_raw[..., 0:1, :]
    rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
    X_rel_norm = (X_rel / rms).reshape(B, T, 2, 63).to(h_dec.dtype)
    mano_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], X_rel_norm], dim=-1)
    base_mano_raw = model.mano_mlp(mano_in).float()

    g_R = rot6d_to_matrix(base_mano_raw[..., :6])
    p_R = rot6d_to_matrix(base_mano_raw[..., 6:96].reshape(B, T, 2, 15, 6))
    beta_per_t = 3.0 * torch.tanh(base_mano_raw[..., 96:106])
    hand_prob = torch.sigmoid(base_mano_raw[..., 106])
    w_beta = (hand_prob + 1e-3).unsqueeze(-1)
    betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
    j_mano_local = model.mano(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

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
        "base_mano_raw": base_mano_raw,
        "cam_params": cam_params,
        "s_metric": s_metric,
    }


def apply_foveated_refiner(
    mano_layer: nn.Module,
    refiner: FoveatedPass2HandRefiner,
    video_hi: torch.Tensor,
    feats: dict[str, torch.Tensor],
    active_mask: torch.Tensor | None = None,
    jitter_roi: bool = False,
    drop_d4rt_prob: float = 0.0,
) -> dict[str, torch.Tensor]:
    B, T = feats["uv_q"].shape[:2]
    g_R, p_R, beta_per_t, hand_exist_logits = refiner(
        video_hi=video_hi,
        base_mano_raw=feats["base_mano_raw"],
        h_dec=feats["h_dec"],
        X_q_cam_raw=feats["X_q_cam_raw"],
        uv_q=feats["uv_q"],
        vis_logits=feats["vis_logits"],
        conf_logits=feats["conf_logits"],
        active_mask=active_mask,
        jitter_roi=jitter_roi,
        drop_d4rt_prob=drop_d4rt_prob,
    )
    hand_prob = torch.sigmoid(hand_exist_logits)
    w_beta = (hand_prob + 1e-3).unsqueeze(-1)
    betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
    j_mano_local = mano_layer(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()

    j_vis = torch.sigmoid(feats["vis_logits"].float()) * torch.sigmoid(feats["conf_logits"].float())
    X_q_cam_metric = feats["X_q_cam_raw"].float() * feats["s_metric"].view(B, 1, 1, 1, 1)
    w_joint_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
    unit_rays_q = unproject_universal_rays(feats["uv_q"], feats["cam_params"], (256, 256))
    t_wrist_cam = unify_mano_wrist_unit_rays(j_mano_local, X_q_cam_metric, unit_rays_q, w_joint_unify)
    j_mano_cam = j_mano_local + t_wrist_cam.unsqueeze(-2)
    uv_mano = project_universal_camera(j_mano_cam, feats["cam_params"], (256, 256))
    return {
        "mano_xyz_local": j_mano_local,
        "mano_xyz_cam": j_mano_cam,
        "mano_uv": uv_mano,
        "betas": betas_seq,
    }


def compute_refiner_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    J_cam_gt = batch["J_cam_gt"].to(device).float()
    hand_valid = batch["hand_valid"].to(device)
    cam_p_gt = batch["cam_params_gt"].to(device).float()

    uv_gt = project_universal_camera(J_cam_gt, cam_p_gt, (256, 256))
    front_z = J_cam_gt[..., 2] > 0.06
    in_img_j = hand_valid.unsqueeze(-1) & front_z & (uv_gt[..., 0] >= -0.05) & (uv_gt[..., 0] <= 1.05) & (uv_gt[..., 1] >= -0.05) & (uv_gt[..., 1] <= 1.05)

    J_local_gt = J_cam_gt - J_cam_gt[..., 0:1, :]
    bones_m = out["mano_xyz_local"][..., 1:, :] - out["mano_xyz_local"][..., PARENTS_1_20, :]
    bones_g = J_local_gt[..., 1:, :] - J_local_gt[..., PARENTS_1_20, :]

    loss_local = _masked_smooth_l1(out["mano_xyz_local"], J_local_gt, hand_valid, beta=0.0015)
    loss_bones = _masked_smooth_l1(bones_m, bones_g, hand_valid, beta=0.0015)
    loss_cam = _masked_smooth_l1(out["mano_xyz_cam"], J_cam_gt, hand_valid, beta=0.01)
    loss_uv = _masked_smooth_l1(out["mano_uv"], uv_gt, in_img_j, beta=0.005)

    has_beta = batch["has_beta_gt"].to(device)
    loss_beta = _masked_smooth_l1(out["betas"], batch["betas_gt"].to(device), has_beta, beta=0.1)

    loss = 12.0 * loss_local + 10.0 * loss_bones + 5.0 * loss_cam + 4.0 * loss_uv + 0.2 * loss_beta
    with torch.no_grad():
        if hand_valid.any():
            jp = out["mano_xyz_cam"][hand_valid]
            jg = J_cam_gt[hand_valid]
            rr_mm = float(((out["mano_xyz_local"] - J_local_gt).norm(dim=-1).mean(-1) * 1000.0)[hand_valid].mean().item())
            pa_mm = float(_pa_per_joint_mm(jp, jg).mean().item())
        else:
            rr_mm, pa_mm = 0.0, 0.0
    return loss, rr_mm, pa_mm


@torch.no_grad()
def evaluate_foveated(
    model: HandD4RTMaster,
    refiner: FoveatedPass2HandRefiner | None,
    eval_cache: dict[str, list[dict[str, Any]]],
    device: torch.device,
    drop_d4rt_prob: float = 0.0,
) -> tuple[dict[str, dict[str, float]], float]:
    model.eval()
    if refiner is not None:
        refiner.eval()
    results: dict[str, dict[str, float]] = {}
    ref_time_ms: list[float] = []

    for name, batches in eval_cache.items():
        pa_all, pa_inf, pa_palm, pa_tips, rr_all, cam_all, uv_all = [], [], [], [], [], [], []
        for batch in batches:
            video = batch["video"].to(device)
            video_hi = batch["video_hi"].to(device)
            ar = batch["aspect_ratio"].to(device)
            J_gt = batch["J_cam_gt"].to(device).float()
            hv = batch["hand_valid"].to(device)
            cam_p_gt = batch["cam_params_gt"].to(device).float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                feats = extract_base_pass2_outputs(model, video, ar)
                if refiner is None:
                    base_f = feats["base_mano_raw"].float()
                    B, T = video.shape[:2]
                    g_R = rot6d_to_matrix(base_f[..., :6])
                    p_R = rot6d_to_matrix(base_f[..., 6:96].reshape(B, T, 2, 15, 6))
                    beta_per_t = 3.0 * torch.tanh(base_f[..., 96:106])
                    hand_prob = torch.sigmoid(base_f[..., 106])
                    w_beta = (hand_prob + 1e-3).unsqueeze(-1)
                    betas_seq = (beta_per_t * w_beta).sum(dim=1) / w_beta.sum(dim=1)
                    j_loc = model.mano(g_R, p_R, betas_seq.unsqueeze(1).expand(B, T, 2, 10)).float()
                    j_vis = torch.sigmoid(feats["vis_logits"].float()) * torch.sigmoid(feats["conf_logits"].float())
                    X_q_cam_metric = feats["X_q_cam_raw"].float() * feats["s_metric"].view(B, 1, 1, 1, 1)
                    w_joint_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
                    unit_rays_q = unproject_universal_rays(feats["uv_q"], feats["cam_params"], (256, 256))
                    t_wrist_cam = unify_mano_wrist_unit_rays(j_loc, X_q_cam_metric, unit_rays_q, w_joint_unify)
                    j_cam = j_loc + t_wrist_cam.unsqueeze(-2)
                    m_uv = project_universal_camera(j_cam, feats["cam_params"], (256, 256))
                    ref_time_ms.append(0.0)
                else:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = apply_foveated_refiner(
                        model.mano, refiner, video_hi, feats, active_mask=None, jitter_roi=False, drop_d4rt_prob=drop_d4rt_prob
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ref_time_ms.append((time.perf_counter() - t0) * 1000.0 / float(video.shape[1]))
                    j_cam = out["mano_xyz_cam"].float()
                    j_loc = out["mano_xyz_local"].float()
                    m_uv = out["mano_uv"].float()

            uv_gt = project_universal_camera(J_gt, cam_p_gt, (256, 256))
            in_j = (J_gt[..., 2] > 0.06) & (uv_gt[..., 0] >= 0.0) & (uv_gt[..., 0] <= 1.0) & (uv_gt[..., 1] >= 0.0) & (uv_gt[..., 1] <= 1.0)
            n_in = in_j.sum(dim=-1)

            hv0 = hv[0]
            if hv0.any():
                jp = j_cam[0][hv0]
                jl = j_loc[0][hv0]
                jg = J_gt[0][hv0]
                jg_loc = jg - jg[:, 0:1, :]
                pa_j = _pa_per_joint_mm(jp, jg)
                pa_all.append(float(pa_j.mean().item()))
                pa_palm.append(float(pa_j[:, PALM_IDX].mean().item()))
                pa_tips.append(float(pa_j[:, TIP_IDX].mean().item()))
                rr_all.append(float(((jl - jg_loc).norm(dim=-1).mean() * 1000.0).item()))
                cam_all.append(float(((jp - jg).norm(dim=-1).mean() * 1000.0).item()))

                inf_m = n_in[0][hv0] >= 18
                if inf_m.any():
                    pa_inf.append(float(pa_j[inf_m].mean().item()))

                in_img_j0 = hv0.unsqueeze(-1) & in_j[0]
                if in_img_j0.any():
                    uv_all.append(float((((m_uv[0] - uv_gt[0]) * 255.0).norm(dim=-1)[in_img_j0]).mean().item()))

        results[name] = {
            "PA_all": round(float(np.mean(pa_all)), 2) if pa_all else 0.0,
            "PA_inf": round(float(np.mean(pa_inf)), 2) if pa_inf else 0.0,
            "PA_palm": round(float(np.mean(pa_palm)), 2) if pa_palm else 0.0,
            "PA_tips": round(float(np.mean(pa_tips)), 2) if pa_tips else 0.0,
            "rr_mm": round(float(np.mean(rr_all)), 2) if rr_all else 0.0,
            "cam_mm": round(float(np.mean(cam_all)), 2) if cam_all else 0.0,
            "uv_px": round(float(np.mean(uv_all)), 2) if uv_all else 0.0,
        }
    return results, float(np.mean(ref_time_ms)) if ref_time_ms else 0.0


def print_table(title: str, res: dict[str, dict[str, float]], ms_per_frame: float) -> None:
    print(f"\n==================== {title} (refiner={ms_per_frame:.2f} ms/frame) ====================", flush=True)
    hdr = f"{'Split':<12} | {'PA_all':>6} | {'PA_inf':>6} | {'palm':>5} | {'tips':>5} | {'RR':>5} | {'cam':>6} | {'2D':>5}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k, v in res.items():
        print(
            f"{k:<12} | {v['PA_all']:6.2f} | {v['PA_inf']:6.2f} | {v['PA_palm']:5.2f} | "
            f"{v['PA_tips']:5.2f} | {v['rr_mm']:5.1f} | {v['cam_mm']:6.1f} | {v['uv_px']:5.2f}",
            flush=True,
        )


@torch.no_grad()
def ema_update(ema_mod: nn.Module, src_mod: nn.Module, decay: float = 0.992) -> None:
    for p_e, p_s in zip(ema_mod.parameters(), src_mod.parameters()):
        p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--data-root-384", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dino-ckpt", type=str, required=True)
    parser.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--steps", type=int, default=2600)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=168)
    parser.add_argument("--eval-clips", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"[FoveatedPass2] Loading base HandD4RTMaster ckpt: {args.ckpt}", flush=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ckpt_step = int(ckpt.get("step", -1))
    saved_cfg = ckpt.get("cfg", {})
    cfg = HandD4RTUCPEConfig(
        clip_frames=32,
        image_hw=(256, 256),
        static_grid_size=int(saved_cfg.get("static_grid_size", 8)),
        refine_hand_with_rgb_patch=bool(saved_cfg.get("refine_hand_with_rgb_patch", True)),
        use_grad_ckpt=False,
        mano_dir=args.mano_dir,
        use_ucpe_rays=bool(saved_cfg.get("use_ucpe_rays", True)),
        pinhole_only_cam=bool(saved_cfg.get("pinhole_only_cam", False)),
        direct_mano_reg=False,
        s_max=float(saved_cfg.get("s_max", 1.25)),
    )
    model = HandD4RTMaster(cfg).to(device)
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"], strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    print(f"[FoveatedPass2] Frozen base model loaded (step={ckpt_step}, s_max={cfg.s_max})", flush=True)

    refiner = FoveatedPass2HandRefiner(
        dec_dim=1280,
        d_ref=512,
        num_layers=2,
        num_heads=8,
        crop_size=args.crop_size,
        dino_ckpt=args.dino_ckpt,
        use_grad_ckpt=False,
    ).to(device)
    refiner_ema = copy.deepcopy(refiner).eval()

    dino_params = list(refiner.dino.parameters())
    dino_ids = {id(p) for p in dino_params}
    head_params = [p for p in refiner.parameters() if id(p) not in dino_ids]
    print(
        f"[FoveatedPass2] Trainable params: DINOv2 ViT-B/14={sum(p.numel() for p in dino_params)/1e6:.1f}M, "
        f"2L Foveated Cross-Attn Head={sum(p.numel() for p in head_params)/1e6:.1f}M",
        flush=True,
    )

    print(f"[FoveatedPass2] Caching {args.eval_clips} eval clips per benchmark...", flush=True)
    eval_cache = build_eval_cache_384(args.data_root, args.data_root_384, clips_per_ds=args.eval_clips)

    all_results: dict[str, Any] = {"ckpt_step": ckpt_step, "crop_size": args.crop_size, "evals": {}}

    # Step 0 base reference (frozen step-19k mano_mlp)
    res0, ms0 = evaluate_foveated(model, None, eval_cache, device)
    print_table(f"STEP 0 Frozen Base Reference (Step {ckpt_step} EMA 256px mano_mlp)", res0, ms0)
    assert all(np.isfinite(v["PA_all"]) for v in res0.values()), f"NaN in Step 0 eval: {res0}"
    all_results["evals"]["step_0_base"] = res0

    train_ds = FoveatedTrainDataset(
        data_root_384=args.data_root_384,
        data_root=args.data_root,
        split="train",
        num_anchor_tubelets=6,
        num_scene_queries=64,
        virtual_size=args.steps * args.bs + 256,
        datasets_weights=FOVEATED384_HAND_WEIGHTS,
        optical_aug=True,
        seed=202612,
    )
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    it = iter(loader)

    opt = torch.optim.AdamW(
        [
            {"params": dino_params, "lr": 1.0e-4, "weight_decay": 1.0e-2},
            {"params": head_params, "lr": 5.0e-4, "weight_decay": 1.0e-4},
        ]
    )

    def _lr_cos(step_i: int, total_i: int, base_lr: float, warmup: int) -> float:
        if step_i <= warmup:
            return base_lr * (step_i / max(warmup, 1))
        prog = (step_i - warmup) / max(total_i - warmup, 1)
        return base_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    best_score = float("inf")
    t_start = time.time()
    r_loss, r_rr, r_pa = [], [], []

    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        opt.param_groups[0]["lr"] = _lr_cos(step, args.steps, 1.0e-4, 100)
        opt.param_groups[1]["lr"] = _lr_cos(step, args.steps, 5.0e-4, 100)

        video = batch["video"].to(device, non_blocking=True)
        video_hi = batch["video_hi"].to(device, non_blocking=True)
        ar = batch["aspect_ratio"].to(device, non_blocking=True)
        hv = batch["hand_valid"].to(device, non_blocking=True)
        if not hv.any():
            continue

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                feats = extract_base_pass2_outputs(model, video, ar)

        refiner.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = apply_foveated_refiner(
                model.mano, refiner, video_hi, feats, active_mask=hv, jitter_roi=True, drop_d4rt_prob=0.50
            )
            loss, rr_mm, pa_mm = compute_refiner_loss(out, batch, device)

        loss.backward()
        gn_tot = float(torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.0).item())
        opt.step()
        ema_update(refiner_ema, refiner, decay=0.990)

        r_loss.append(float(loss.item()))
        r_rr.append(rr_mm)
        r_pa.append(pa_mm)

        if step % 100 == 0 or step == 1:
            dt = (time.time() - t_start) / step
            vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            dw_n = float(refiner.delta_rot_w.data.norm().item())
            print(
                f"[step {step:4d}/{args.steps}] {dt:.2f}s/it | loss={np.mean(r_loss):.4f} | "
                f"train PA={np.mean(r_pa):.2f}mm RR={np.mean(r_rr):.2f}mm | "
                f"gn={gn_tot:.2f} dw={dw_n:.3f} lr_dino={opt.param_groups[0]['lr']:.1e} vram={vram_gb:.1f}G",
                flush=True,
            )
            r_loss.clear()
            r_rr.clear()
            r_pa.clear()

        if step in (800, 1600, 2400, args.steps):
            res_ema, ms_e = evaluate_foveated(model, refiner_ema, eval_cache, device, drop_d4rt_prob=0.0)
            print_table(f"STEP {step} EMA FUSED (DINOv2-B/14 384px + 4D D4RT Memory)", res_ema, ms_e)
            all_results["evals"][f"step_{step}_fused"] = res_ema

            res_pure, ms_p = evaluate_foveated(model, refiner_ema, eval_cache, device, drop_d4rt_prob=1.0)
            print_table(f"STEP {step} EMA PURE-DINOv2 (384px Crop Only, h_dec=0)", res_pure, ms_p)
            all_results["evals"][f"step_{step}_pure_dino"] = res_pure

            if step == args.steps:
                res_raw, ms_r = evaluate_foveated(model, refiner, eval_cache, device, drop_d4rt_prob=0.0)
                print_table(f"STEP {step} RAW FUSED (DINOv2-B/14 384px + 4D D4RT Memory)", res_raw, ms_r)
                all_results["evals"][f"step_{step}_raw"] = res_raw

            score = float(np.mean([res_ema[k]["PA_all"] for k in ("h2o", "hot3d", "arctic") if k in res_ema]))
            if score < best_score:
                best_score = score
                torch.save(
                    {
                        "step": step,
                        "ckpt_step": ckpt_step,
                        "crop_size": args.crop_size,
                        "refiner_ema": refiner_ema.state_dict(),
                        "refiner_raw": refiner.state_dict(),
                        "best_pa_avg": best_score,
                        "results": all_results,
                    },
                    out_dir / "ckpt_foveated_pass2.pt",
                )
            with open(out_dir / "results.json", "w") as f:
                json.dump(all_results, f, indent=2)

    # Final comparison summary
    print("\n================ FINAL PA-MPJPE PROGRESSION (mm) ================", flush=True)
    splits = list(eval_cache.keys())
    hdr = f"{'Stage':<18} | " + " | ".join(f"{s:>10}" for s in splits)
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k in ("step_0_base", "step_800_fused", "step_800_pure_dino", "step_1600_fused", "step_2400_fused", f"step_{args.steps}_fused", f"step_{args.steps}_pure_dino", f"step_{args.steps}_raw"):
        if k in all_results["evals"]:
            vals = " | ".join(f"{all_results['evals'][k][s]['PA_all']:10.2f}" for s in splits)
            print(f"{k:<18} | {vals}", flush=True)
    print("\nALL DONE!", flush=True)


if __name__ == "__main__":
    main()
