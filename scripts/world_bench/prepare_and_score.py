#!/usr/bin/env python3
"""Strict Same-Protocol Manifest Builder & Unified Evaluator for World-Frame & Egocentric Baselines.

Guarantees 100.000% identical input frames, ground-truth poses/joints, valid masks, and float64
metric formulas across:
- `HandD4RT` (Ours: KV-Causal Online Static-Anchor Streaming & 32-frame Multi-Camera/Fisheye Clips)
- `HaWoR` (CVPR 2025: YOLO + HaWoR + Masked DROID-SLAM + Metric3D-ViT-L + Motion Infiller, Calibrated & Blind)
- `InfiniHand` (2026: Dual-Stream World-Space Hand + Camera Streaming)
- `ACE-Ego-Hand` (2026: Wan2.2-5B Video DiT, K-given Calibrated & K-free Blind)

Protocols Scored Identically on Every Method:
1. `long600` (Uncut 600-Frame Holdout Sequences across `H2O`, `HOT3D`, `ARCTIC`):
   - Strict Online W_0 (`SE(3)` anchored at frame 0, ZERO post-hoc Sim(3) cheating):
     `ate_all_mm`, `ate_late_mm`, `ate_revisit_mm`, `rot_late_deg`, `mano_world_all_mm`, `mano_world_late_mm`
   - HaWoR Literature Post-Hoc `Sim(3)` Aligned Metrics (both full-600f & HaWoR 100f-chunked):
     `ATE_sim3_mm`, `WA_mpjpe_600_mm`, `WA_mpjpe_100_mm`, `W_mpjpe_100_mm`
   - Camera-Frame & System Metrics:
     `mano_cam_mm`, `mano_rr_mm`, `PA_mm`, `cov_pct`, `fps`
2. `clip32` (Deterministic `seed=777` 32-Frame Holdout Clips across `h2o`, `hot3d`, `arctic`, `hot3d_fish`, `arctic_fish`):
   - `mano_cam_mm`, `part_3d_mm` (partially visible / out-of-frustum hands), `part_cov_pct`,
     `mano_rr_mm`, `PA_mm`, `mano_2d_px`, `mano_world_mm` (W_0), `WA_mpjpe_mm`, `cam_ate_mm` (W_0),
     `f_err_pct`, `cov_pct`, `fps`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _umeyama_sim3(pred: np.ndarray, gt: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Fit `s * pred @ R^T + t ~ gt` (`pred, gt`: `[M, 3]` float64)."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if len(p) < 3:
        return None
    mu_p = p.mean(axis=0)
    mu_g = g.mean(axis=0)
    pc = p - mu_p
    gc = g - mu_g
    var_p = float(np.mean(np.sum(pc * pc, axis=1)))
    if var_p < 1e-12:
        return None
    cov = (gc.T @ pc) / float(len(p))
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.sum(D * np.diag(S)) / var_p) if with_scale else 1.0
    t = mu_g - scale * (R @ mu_p)
    return scale, R, t


def _apply_sim3(pts: np.ndarray, sim: tuple[float, np.ndarray, np.ndarray] | None) -> np.ndarray:
    if sim is None:
        return pts
    s, R, t = sim
    return s * (pts @ R.T) + t


def _project_universal_np(xyz: np.ndarray, cam_params: np.ndarray, hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    """NumPy universal projection matching `project_universal_camera` in `hand_d4rt_ucpe.py` (`[0, 1]^2` normalized)."""
    H, W = hw
    fx, fy, cx, cy, alpha, beta = [float(x) for x in cam_params]
    x = xyz[..., 0]
    y = xyz[..., 1]
    z = xyz[..., 2]
    r_xy = np.hypot(x, y)
    theta = np.minimum(np.arctan2(r_xy, np.maximum(z, -10.0)), 1.48)
    r_ang = theta + alpha * (np.tan(theta) - theta) + beta * (theta ** 3)
    safe_r = np.where(r_xy > 1e-7, r_xy, 1.0)
    ux = np.where(r_xy > 1e-7, x / safe_r, 0.0)
    uy = np.where(r_xy > 1e-7, y / safe_r, 0.0)
    u_px = fx * (r_ang * ux) + cx
    v_px = fy * (r_ang * uy) + cy
    return np.stack([u_px / float(W - 1), v_px / float(H - 1)], axis=-1)


def _write_frames_and_mp4(rgb_float01: np.ndarray, out_dir: Path, fps: float = 30.0) -> None:
    """Save `[T, 3, H, W]` float `[0,1]` RGB frames as both `frames/%05d.jpg` (quality 98) and `video.mp4`."""
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    T, _, H, W = rgb_float01.shape
    rgb_u8 = np.clip(np.round(rgb_float01.transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8)

    mp4_path = out_dir / "video.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for t in range(T):
        im = rgb_u8[t]
        Image.fromarray(im).save(frames_dir / f"{t:05d}.jpg", quality=98)
        writer.write(im[:, :, ::-1])
    writer.release()


def prepare_manifest(data_root: Path, bench_root: Path, long_seqs: int = 2, long_frames: int = 600, clips_per_ds: int = 8) -> None:
    import torch
    from eval_streaming_long_anchor import load_long_holdout_sequences
    from hand_d4rt.dataset_ucpe import HandD4RTUCPEClipDataset

    manifest_dir = bench_root / "manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, Any] = {"long600": {}, "clip32": {}}

    # 1. Uncut 600-Frame Long-Horizon Sequences (`h2o`, `hot3d`, `arctic`)
    for ds in ("h2o", "hot3d", "arctic"):
        if not (data_root / ds / "index.json").exists():
            continue
        seqs = load_long_holdout_sequences(data_root, ds, max_seqs=long_seqs, max_frames=long_frames)
        index["long600"][ds] = []
        for seq in seqs:
            uid = seq["unit_id"]
            item_dir = manifest_dir / "long600" / ds / uid
            item_dir.mkdir(parents=True, exist_ok=True)
            vid_np = seq["video"].numpy().astype(np.float32)  # [T, 3, 256, 256]
            _write_frames_and_mp4(vid_np, item_dir, fps=30.0)
            K = seq["K256"].astype(np.float32)
            cam_params = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], 1.0, 0.0], dtype=np.float32)
            np.savez_compressed(
                item_dir / "gt.npz",
                dataset=ds,
                unit_id=uid,
                num_frames=int(seq["num_frames"]),
                aspect=np.float32(seq["aspect"]),
                K256=K,
                cam_params_gt=cam_params,
                cam_T=seq["cam_T"].numpy().astype(np.float32),
                cam_valid=seq["cam_valid"].numpy().astype(bool),
                J_cam=seq["J_cam"].numpy().astype(np.float32),
                hand_valid=seq["hand_valid"].numpy().astype(bool),
            )
            index["long600"][ds].append({"unit_id": uid, "num_frames": int(seq["num_frames"]), "dir": str(item_dir)})
            print(f"[Manifest long600] {ds}/{uid} ({seq['num_frames']} frames)", flush=True)

    # 2. Deterministic 32-Frame Clip Suites (`h2o`, `hot3d`, `arctic`, `hot3d_fish`, `arctic_fish`)
    clip_suites = [
        ("h2o", "h2o", "holdout", False),
        ("hot3d", "hot3d", "holdout", False),
        ("arctic", "arctic", "holdout", False),
        ("hot3d_fish", "hot3d", "holdout", True),
        ("arctic_fish", "arctic", "holdout", True),
    ]
    for suite_name, ds_name, sp, is_fish in clip_suites:
        if not (data_root / ds_name / "index.json").exists():
            continue
        ds_obj = HandD4RTUCPEClipDataset(
            data_root=data_root,
            split=sp,
            virtual_size=clips_per_ds,
            datasets_weights={ds_name: 1.0},
            optical_aug=False,
            eval_fisheye=is_fish,
            seed=777,
        )
        index["clip32"][suite_name] = []
        for idx in range(clips_per_ds):
            sample = ds_obj[idx]
            cid = f"clip_{idx:02d}"
            item_dir = manifest_dir / "clip32" / suite_name / cid
            item_dir.mkdir(parents=True, exist_ok=True)
            vid_np = (sample["video"].numpy() if torch.is_tensor(sample["video"]) else np.asarray(sample["video"])).astype(np.float32)
            _write_frames_and_mp4(vid_np, item_dir, fps=30.0)
            cp = np.asarray(sample["cam_params_gt"], dtype=np.float32)
            K_eff = np.array([[cp[0], 0.0, cp[2]], [0.0, cp[1], cp[3]], [0.0, 0.0, 1.0]], dtype=np.float32)
            np.savez_compressed(
                item_dir / "gt.npz",
                suite=suite_name,
                dataset=ds_name,
                clip_id=cid,
                num_frames=int(vid_np.shape[0]),
                aspect=np.float32(sample["aspect_ratio"]),
                K256=K_eff,
                cam_params_gt=cp,
                cam_T=np.asarray(sample["cam_T_raw"], dtype=np.float32),
                cam_valid=np.asarray(sample["cam_valid"], dtype=bool),
                J_cam=np.asarray(sample["J_cam_gt"], dtype=np.float32),
                hand_valid=np.asarray(sample["hand_valid"], dtype=bool),
            )
            index["clip32"][suite_name].append({"clip_id": cid, "num_frames": int(vid_np.shape[0]), "dir": str(item_dir)})
        print(f"[Manifest clip32] {suite_name} ({clips_per_ds} clips)", flush=True)

    (manifest_dir / "manifest.json").write_text(json.dumps(index, indent=2))
    print(f"[Manifest Ready] -> {manifest_dir / 'manifest.json'}", flush=True)


def _anchor_world_at_frame0(T_c2w: np.ndarray, J_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Express any camera-to-world trajectory `T_c2w [N, 4, 4]` and camera-frame joints `J_cam [N, 2, 21, 3]`
    in the Frame-0 Online World Coordinate System `W_0` (`T_w0[0] = I_4`, zero future / zero Sim(3) alignment!)."""
    T0 = T_c2w[0].astype(np.float64)
    R0_inv = T0[:3, :3].T
    t0_inv = -(R0_inv @ T0[:3, 3])
    T0_inv = np.eye(4, dtype=np.float64)
    T0_inv[:3, :3] = R0_inv
    T0_inv[:3, 3] = t0_inv
    T_w0 = np.einsum("ij,njk->nik", T0_inv, T_c2w.astype(np.float64))
    J_w0 = np.einsum("nij,nskj->nski", T_w0[:, :3, :3], J_cam.astype(np.float64)) + T_w0[:, None, None, :3, 3]
    return T_w0, J_w0


def score_long_item(gt_npz: Path, pred_npz: Path) -> dict[str, Any]:
    gt = np.load(gt_npz, allow_pickle=False)
    pr = np.load(pred_npz, allow_pickle=False)

    cam_T_gt = gt["cam_T"].astype(np.float64)
    cam_valid = gt["cam_valid"].astype(bool)
    J_cam_gt = gt["J_cam"].astype(np.float64)
    hand_valid = gt["hand_valid"].astype(bool)
    N = len(cam_valid)

    J_cam_pr = pr["J_cam_pred"][:N].astype(np.float64)
    pred_valid = pr["pred_valid"][:N].astype(bool) & np.isfinite(J_cam_pr).all(axis=(-1, -2))
    has_world_cam = ("T_c2w_pred" in pr) and bool(pr.get("has_world_cam", True))
    fps = float(pr["fps"]) if "fps" in pr else 0.0

    T_gt_w0, J_world_gt = _anchor_world_at_frame0(cam_T_gt, J_cam_gt)

    matched = hand_valid & pred_valid
    n_gt_hands = int(hand_valid.sum())
    n_matched = int(matched.sum())
    cov_pct = 100.0 * n_matched / max(1, n_gt_hands)

    # Camera-frame hand metrics on matched hands
    cam_errs, rr_errs, pa_errs = [], [], []
    for t, s in np.argwhere(matched):
        p, g = J_cam_pr[t, s], J_cam_gt[t, s]
        cam_errs.append(float(np.linalg.norm(p - g, axis=-1).mean() * 1000.0))
        rr_errs.append(float(np.linalg.norm((p - p[0:1]) - (g - g[0:1]), axis=-1).mean() * 1000.0))
        sim_pa = _umeyama_sim3(p, g, with_scale=True)
        pa_errs.append(float(np.linalg.norm(_apply_sim3(p, sim_pa) - g, axis=-1).mean() * 1000.0))

    res: dict[str, Any] = {
        "cov_pct": round(cov_pct, 2),
        "mano_cam_mm": round(float(np.mean(cam_errs)), 2) if cam_errs else -1.0,
        "mano_rr_mm": round(float(np.mean(rr_errs)), 2) if rr_errs else -1.0,
        "PA_mm": round(float(np.mean(pa_errs)), 2) if pa_errs else -1.0,
        "fps": round(fps, 2),
    }

    if has_world_cam:
        T_c2w_pr = pr["T_c2w_pred"][:N].astype(np.float64)
        T_pr_w0, J_world_pr = _anchor_world_at_frame0(T_c2w_pr, J_cam_pr)

        ate_per_f = np.linalg.norm(T_pr_w0[:, :3, 3] - T_gt_w0[:, :3, 3], axis=-1) * 1000.0
        tr_rot = np.einsum("nii->n", np.einsum("nji,njk->nik", T_pr_w0[:, :3, :3], T_gt_w0[:, :3, :3]))
        rot_deg = np.degrees(np.arccos(np.clip((tr_rot - 1.0) * 0.5, -1.0, 1.0)))

        late_mask = cam_valid.copy()
        late_mask[: int(N * 0.65)] = False

        dist_0 = np.linalg.norm(T_gt_w0[:, :3, 3], axis=-1)
        ang_0 = np.degrees(np.arccos(np.clip((np.einsum("nii->n", T_gt_w0[:, :3, :3]) - 1.0) * 0.5, -1.0, 1.0)))
        rev_mask = cam_valid & (np.arange(N) >= 180) & (dist_0 < 0.25) & (ang_0 < 28.0)

        hv_w = matched & cam_valid[:, None]
        hv_late = matched & late_mask[:, None]
        w_err_all = np.linalg.norm(J_world_pr - J_world_gt, axis=-1).mean(axis=-1) * 1000.0

        # Post-hoc Sim(3) camera ATE
        sim_cam = _umeyama_sim3(T_pr_w0[cam_valid, :3, 3], T_gt_w0[cam_valid, :3, 3], with_scale=True)
        ate_sim3 = float(np.linalg.norm(_apply_sim3(T_pr_w0[cam_valid, :3, 3], sim_cam) - T_gt_w0[cam_valid, :3, 3], axis=-1).mean() * 1000.0)

        # HaWoR Literature WA-MPJPE (full 600f Sim(3) & 100f-chunked Sim(3)) and W-MPJPE (first-2-frame Sim(3) per 100f chunk)
        wa_600_list, wa_100_list, w_100_list = [], [], []
        for s in (0, 1):
            ms = hv_w[:, s]
            if ms.sum() >= 2:
                p_all = J_world_pr[ms, s].reshape(-1, 3)
                g_all = J_world_gt[ms, s].reshape(-1, 3)
                sim_600 = _umeyama_sim3(p_all, g_all, with_scale=True)
                p_600 = _apply_sim3(p_all, sim_600).reshape(-1, 21, 3)
                wa_600_list.extend((np.linalg.norm(p_600 - J_world_gt[ms, s], axis=-1).mean(axis=-1) * 1000.0).tolist())

            for c0 in range(0, N, 100):
                c1 = min(N, c0 + 100)
                mc = hv_w[c0:c1, s]
                if mc.sum() < 2:
                    continue
                p_ck = J_world_pr[c0:c1][mc, s]  # [K, 21, 3]
                g_ck = J_world_gt[c0:c1][mc, s]
                sim_wa = _umeyama_sim3(p_ck.reshape(-1, 3), g_ck.reshape(-1, 3), with_scale=True)
                p_wa = _apply_sim3(p_ck.reshape(-1, 3), sim_wa).reshape(-1, 21, 3)
                wa_100_list.extend((np.linalg.norm(p_wa - g_ck, axis=-1).mean(axis=-1) * 1000.0).tolist())

                sim_w2 = _umeyama_sim3(p_ck[:2].reshape(-1, 3), g_ck[:2].reshape(-1, 3), with_scale=True)
                p_w2 = _apply_sim3(p_ck.reshape(-1, 3), sim_w2).reshape(-1, 21, 3)
                w_100_list.extend((np.linalg.norm(p_w2 - g_ck, axis=-1).mean(axis=-1) * 1000.0).tolist())

        res.update({
            "ate_all_mm": round(float(ate_per_f[cam_valid].mean()), 2),
            "ate_late_mm": round(float(ate_per_f[late_mask].mean()), 2) if late_mask.any() else 0.0,
            "ate_revisit_mm": round(float(ate_per_f[rev_mask].mean()), 2) if rev_mask.any() else -1.0,
            "rot_late_deg": round(float(rot_deg[late_mask].mean()), 2) if late_mask.any() else 0.0,
            "mano_world_all_mm": round(float(w_err_all[hv_w].mean()), 2) if hv_w.any() else -1.0,
            "mano_world_late_mm": round(float(w_err_all[hv_late].mean()), 2) if hv_late.any() else -1.0,
            "ATE_sim3_mm": round(ate_sim3, 2),
            "WA_mpjpe_600_mm": round(float(np.mean(wa_600_list)), 2) if wa_600_list else -1.0,
            "WA_mpjpe_100_mm": round(float(np.mean(wa_100_list)), 2) if wa_100_list else -1.0,
            "W_mpjpe_100_mm": round(float(np.mean(w_100_list)), 2) if w_100_list else -1.0,
        })
    return res


def score_clip_item(gt_npz: Path, pred_npz: Path) -> dict[str, Any]:
    gt = np.load(gt_npz, allow_pickle=False)
    pr = np.load(pred_npz, allow_pickle=False)

    cam_T_gt = gt["cam_T"].astype(np.float64)
    cam_valid = gt["cam_valid"].astype(bool)
    J_cam_gt = gt["J_cam"].astype(np.float64)
    hand_valid = gt["hand_valid"].astype(bool)
    cam_p_gt = gt["cam_params_gt"].astype(np.float64)
    T = len(cam_valid)

    J_cam_pr = pr["J_cam_pred"][:T].astype(np.float64)
    pred_valid = pr["pred_valid"][:T].astype(bool) & np.isfinite(J_cam_pr).all(axis=(-1, -2))
    has_world_cam = ("T_c2w_pred" in pr) and bool(pr.get("has_world_cam", True))
    fps = float(pr["fps"]) if "fps" in pr else 0.0

    uv_gt = _project_universal_np(J_cam_gt, cam_p_gt, (256, 256))
    front_z = J_cam_gt[..., 2] > 0.06
    in_img_strict = hand_valid[..., None] & front_z & (uv_gt[..., 0] >= 0.0) & (uv_gt[..., 0] <= 1.0) & (uv_gt[..., 1] >= 0.0) & (uv_gt[..., 1] <= 1.0)
    in_img_j = hand_valid[..., None] & front_z & (uv_gt[..., 0] >= -0.05) & (uv_gt[..., 0] <= 1.05) & (uv_gt[..., 1] >= -0.05) & (uv_gt[..., 1] <= 1.05)
    part_gt_mask = hand_valid & (in_img_strict.sum(axis=-1) < 21)

    matched = hand_valid & pred_valid
    part_matched = part_gt_mask & pred_valid

    cov_pct = 100.0 * int(matched.sum()) / max(1, int(hand_valid.sum()))
    part_cov_pct = (100.0 * int(part_matched.sum()) / int(part_gt_mask.sum())) if part_gt_mask.any() else -1.0

    cam_errs, part_errs, rr_errs, pa_errs = [], [], [], []
    for t, s in np.argwhere(matched):
        p, g = J_cam_pr[t, s], J_cam_gt[t, s]
        e = float(np.linalg.norm(p - g, axis=-1).mean() * 1000.0)
        cam_errs.append(e)
        if part_gt_mask[t, s]:
            part_errs.append(e)
        rr_errs.append(float(np.linalg.norm((p - p[0:1]) - (g - g[0:1]), axis=-1).mean() * 1000.0))
        sim_pa = _umeyama_sim3(p, g, with_scale=True)
        pa_errs.append(float(np.linalg.norm(_apply_sim3(p, sim_pa) - g, axis=-1).mean() * 1000.0))

    uv_px_err = -1.0
    if "uv_pred" in pr:
        uv_pr = pr["uv_pred"][:T].astype(np.float64)
        j_m = in_img_j & pred_valid[..., None] & np.isfinite(uv_pr).all(axis=-1)
        if j_m.any():
            uv_px_err = float((np.linalg.norm((uv_pr - uv_gt) * 255.0, axis=-1))[j_m].mean())

    f_err_pct = -1.0
    if "cam_params_pred" in pr and np.isfinite(pr["cam_params_pred"][0]) and pr["cam_params_pred"][0] > 0:
        f_err_pct = float(abs(float(pr["cam_params_pred"][0]) - float(cam_p_gt[0])) / max(1.0, float(cam_p_gt[0])) * 100.0)

    res: dict[str, Any] = {
        "cov_pct": round(cov_pct, 2),
        "part_cov_pct": round(part_cov_pct, 2) if part_cov_pct >= 0 else -1.0,
        "mano_cam_mm": round(float(np.mean(cam_errs)), 2) if cam_errs else -1.0,
        "part_3d_mm": round(float(np.mean(part_errs)), 2) if part_errs else -1.0,
        "mano_rr_mm": round(float(np.mean(rr_errs)), 2) if rr_errs else -1.0,
        "PA_mm": round(float(np.mean(pa_errs)), 2) if pa_errs else -1.0,
        "mano_2d_px": round(uv_px_err, 2) if uv_px_err >= 0 else -1.0,
        "f_err_pct": round(f_err_pct, 2) if f_err_pct >= 0 else -1.0,
        "fps": round(fps, 2),
    }

    if has_world_cam:
        T_gt_w0, J_w_gt = _anchor_world_at_frame0(cam_T_gt, J_cam_gt)
        T_pr_w0, J_w_pr = _anchor_world_at_frame0(pr["T_c2w_pred"][:T].astype(np.float64), J_cam_pr)
        ate_mm = float(np.linalg.norm(T_pr_w0[cam_valid, :3, 3] - T_gt_w0[cam_valid, :3, 3], axis=-1).mean() * 1000.0)
        hv_w = matched & cam_valid[:, None]
        w_err = float((np.linalg.norm(J_w_pr - J_w_gt, axis=-1).mean(axis=-1) * 1000.0)[hv_w].mean()) if hv_w.any() else -1.0
        wa_list = []
        for s in (0, 1):
            ms = hv_w[:, s]
            if ms.sum() >= 2:
                p_ck = J_w_pr[ms, s]
                g_ck = J_w_gt[ms, s]
                sim_wa = _umeyama_sim3(p_ck.reshape(-1, 3), g_ck.reshape(-1, 3), with_scale=True)
                p_wa = _apply_sim3(p_ck.reshape(-1, 3), sim_wa).reshape(-1, 21, 3)
                wa_list.extend((np.linalg.norm(p_wa - g_ck, axis=-1).mean(axis=-1) * 1000.0).tolist())
        res.update({
            "cam_ate_mm": round(ate_mm, 2),
            "mano_world_mm": round(w_err, 2),
            "WA_mpjpe_mm": round(float(np.mean(wa_list)), 2) if wa_list else -1.0,
        })
    return res


def _aggregate_items(items: list[dict[str, Any]]) -> dict[str, float]:
    if not items:
        return {}
    keys = list(items[0].keys())
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(x[k]) for x in items if isinstance(x.get(k), (int, float)) and float(x[k]) >= 0.0]
        if vals:
            out[k] = round(float(np.mean(vals)), 2)
    return out


def score_all(bench_root: Path) -> None:
    manifest = json.loads((bench_root / "manifest/manifest.json").read_text())
    preds_root = bench_root / "preds"
    if not preds_root.exists():
        raise SystemExit(f"No predictions found at {preds_root}")

    summary: dict[str, Any] = {"long600": {}, "clip32": {}}
    methods = sorted([p.name for p in preds_root.iterdir() if p.is_dir()])

    for m in methods:
        # 1. Long-600
        m_long = {}
        for ds, seq_list in manifest["long600"].items():
            scored = []
            for item in seq_list:
                uid = item["unit_id"]
                p_file = preds_root / m / "long600" / ds / f"{uid}.npz"
                if p_file.exists():
                    scored.append(score_long_item(Path(item["dir"]) / "gt.npz", p_file))
            if scored:
                m_long[ds] = _aggregate_items(scored)
        if m_long:
            summary["long600"][m] = m_long

        # 2. Clip-32
        m_clip = {}
        for suite, clip_list in manifest["clip32"].items():
            scored = []
            for item in clip_list:
                cid = item["clip_id"]
                p_file = preds_root / m / "clip32" / suite / f"{cid}.npz"
                if p_file.exists():
                    scored.append(score_clip_item(Path(item["dir"]) / "gt.npz", p_file))
            if scored:
                m_clip[suite] = _aggregate_items(scored)
        if m_clip:
            summary["clip32"][m] = m_clip

    out_json = bench_root / "world_baseline_same_protocol_results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[Saved Unified Summary] -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare", "score"], required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/fe2_data"))
    ap.add_argument("--bench-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench"))
    ap.add_argument("--long-seqs", type=int, default=2)
    ap.add_argument("--long-frames", type=int, default=600)
    ap.add_argument("--clips-per-ds", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "prepare":
        prepare_manifest(args.data_root, args.bench_root, args.long_seqs, args.long_frames, args.clips_per_ds)
    else:
        score_all(args.bench_root)


if __name__ == "__main__":
    main()
