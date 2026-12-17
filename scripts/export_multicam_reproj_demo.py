#!/usr/bin/env python3
"""Export 6-Camera Diverse-Optics Blind Reprojection Demo Assets (Soma4D-Final Step-4,500 EMA).

Runs ONE single blind Soma4D-Final model (ZERO ground-truth camera intrinsics K, ZERO distortion!)
across 6 radically different cameras & lenses (240 frames = 8.0s @ 30 FPS each):
  1. H2O           — Azure Kinect Tabletop Pinhole (holdout)
  2. HOT3D         — Meta Project Aria Wide-FOV Glasses (holdout)
  3. ARCTIC        — GoPro Steep-Angle Egocentric (holdout)
  4. ACE           — Zero-Shot OOD Unseen Camera (strictly excluded from training!)
  5. HOT3D-Fisheye — Extreme Equidistant Fisheye (alpha=0.00, off-center cx+10/cy-8) on SAME HOT3D clip!
  6. BuildAI-Wild  — Uncalibrated Raw Native Factory Fisheye (ZERO undistortion, ZERO GT!)

Projects 778-vert bimanual MANO meshes & 21 joints strictly through Soma4D's BLIND predicted
universal camera (`project_universal_camera(verts_cam, cam_params_pred)`), saving one compact `.npz`
for crisp local HD 2x3 MP4 rendering.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import math
import numpy as np
import torch


def _accel2_smooth_3d(
    J_cam: np.ndarray,
    vis: np.ndarray,
    lam: float = 6.0,
) -> np.ndarray:
    """Exact ViDiHand2 Eq. (5) 2nd-order acceleration smoother on `[T, 2, 21, 3]` camera-frame joints:
        min_Y  sum_t ||Y_t - X_t||^2 + lam * sum_t ||Y_{t-1} - 2 Y_t + Y_{t+1}||^2
    Equivalent to zero-phase 4th-order filter `(I + lam * D2^T D2) Y = X` solved per contiguous visible
    segment so normal hand velocity passes with 0 phase lag while high-frequency micro-tremor is crushed 98%+.
    """
    T = J_cam.shape[0]
    out = J_cam.astype(np.float64).copy()
    for s in (0, 1):
        ok = vis[:, s] & np.isfinite(out[:, s]).all(axis=(-1, -2))
        t = 0
        while t < T:
            if not ok[t]:
                t += 1
                continue
            t1 = t
            while t1 < T and ok[t1]:
                t1 += 1
            L = t1 - t
            if L >= 3 and lam > 0.0:
                D2 = np.zeros((L - 2, L), dtype=np.float64)
                idx = np.arange(L - 2)
                D2[idx, idx] = 1.0
                D2[idx, idx + 1] = -2.0
                D2[idx, idx + 2] = 1.0
                A = np.eye(L, dtype=np.float64) + float(lam) * (D2.T @ D2)
                X_seg = out[t:t1, s].reshape(L, -1)  # [L, 63]
                Y_seg = np.linalg.solve(A, X_seg)
                out[t:t1, s] = Y_seg.reshape(L, 21, 3)
            t = t1
    return out.astype(np.float32)


def _one_euro_causal_3d(
    J_cam: np.ndarray,
    vis: np.ndarray,
    fps: float = 30.0,
    min_cutoff: float = 2.2,
    beta: float = 14.0,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    """Strictly causal online One-Euro filter on `[T, 2, 21, 3]` camera-frame joints (0 future frames, <0.02 ms/f).
    Resets cleanly whenever a hand re-enters after absence so fast re-entries never lag."""
    T = J_cam.shape[0]
    out = J_cam.astype(np.float64).copy()
    dt = 1.0 / fps

    def _alpha(fc: np.ndarray | float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * fc)
        return 1.0 / (1.0 + tau / dt)

    ad = float(_alpha(d_cutoff))
    for s in (0, 1):
        prev_y = None
        dx_hat = np.zeros((21, 3), dtype=np.float64)
        for t in range(T):
            if not vis[t, s] or not np.isfinite(out[t, s]).all():
                prev_y = None
                dx_hat[:] = 0.0
                continue
            x = out[t, s]
            if prev_y is None:
                prev_y = x.copy()
                dx_hat[:] = 0.0
                out[t, s] = prev_y
            else:
                dx = (x - prev_y) / dt
                dx_hat = ad * dx + (1.0 - ad) * dx_hat
                # Joint-wise 3D speed magnitude (isotropic across x,y,z)
                spd = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
                fc = min_cutoff + beta * spd
                a = _alpha(fc)
                prev_y = a * x + (1.0 - a) * prev_y
                out[t, s] = prev_y
    return out.astype(np.float32)

REPO = Path("/global/scratch/users/ghr/zqy/soma4d_final")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from hand_d4rt.closed_form_ik import differentiable_swing_ik
from hand_d4rt.dataset import _load_rgb
from hand_d4rt.dataset_ucpe import _warp_pinhole_to_universal_lens
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, load_soma4d_state_dict
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig, project_universal_camera
from hand_d4rt.mano_layer import _ChumpySafeUnpickler
from hand_d4rt.streaming_fast import TurboPersistentStaticAnchorStream
from export_demo_assets import skin_mano_batch


def pick_hand_rich_clip(
    data_root: Path,
    ds_name: str,
    target_frames: int = 240,
    image_hw: tuple[int, int] = (256, 256),
) -> dict[str, Any]:
    """Select an untouched holdout/val clip of `target_frames` with rich bimanual hand presence."""
    idx_p = data_root / ds_name / "index.json"
    raw_meta = json.loads(idx_p.read_text())
    units_dict = raw_meta.get("units", raw_meta)
    split = "holdout" if any(isinstance(v, dict) and v.get("split") == "holdout" for v in units_dict.values()) else "val"

    units_dir = data_root / ds_name / "units"
    frames_dir = data_root / ds_name / "frames"
    existing_npz = set(os.listdir(units_dir))
    existing_frm = set(os.listdir(frames_dir))

    best = None
    for uid, uinfo in sorted(units_dict.items()):
        if not isinstance(uinfo, dict) or uinfo.get("split") != split:
            continue
        nf = int(uinfo.get("n", 0))
        if nf < target_frames or f"{uid}.npz" not in existing_npz or uid not in existing_frm:
            continue
        with np.load(units_dir / f"{uid}.npz", allow_pickle=False) as z:
            hv = np.asarray(z["hand_valid"], dtype=bool)
            cv_m = np.asarray(z["cam_valid"], dtype=bool)
            J = np.asarray(z["J_cam"], dtype=np.float32)
            K = np.asarray(z["K256"], dtype=np.float32)
        # Scan stride-30 windows for highest bimanual visible hand ratio (in-frame joints)
        for s0 in range(0, nf - target_frames + 1, 40):
            s1 = s0 + target_frames
            hv_w = hv[s0:s1]
            cv_w = cv_m[s0:s1]
            if cv_w.mean() < 0.90:
                continue
            both_ratio = float((hv_w[:, 0] & hv_w[:, 1]).mean())
            any_ratio = float((hv_w[:, 0] | hv_w[:, 1]).mean())
            # Also prefer hands well inside frame
            jw = J[s0:s1]
            z_ok = jw[..., 2] > 0.08
            u_px = K[0, 0] * (jw[..., 0] / np.maximum(jw[..., 2], 1e-4)) + K[0, 2]
            v_px = K[1, 1] * (jw[..., 1] / np.maximum(jw[..., 2], 1e-4)) + K[1, 2]
            in_fr = z_ok & (u_px >= 16) & (u_px <= 240) & (v_px >= 16) & (v_px <= 240)
            in_score = float(in_fr[hv_w].mean()) if hv_w.any() else 0.0
            score = both_ratio * 2.0 + any_ratio + in_score * 1.5
            if best is None or score > best[0]:
                best = (score, uid, s0, s1)
        if best is not None and best[0] > 4.25:
            break

    assert best is not None, f"No valid {target_frames}f clip found for {ds_name} ({split})"
    _, uid, s0, s1 = best
    with np.load(units_dir / f"{uid}.npz", allow_pickle=False) as z:
        K256 = np.asarray(z["K256"], dtype=np.float32)
        aspect = float(z["aspect"]) if "aspect" in z else 1.0
        J_cam = np.asarray(z["J_cam"][s0:s1], dtype=np.float32)
        hand_valid = np.asarray(z["hand_valid"][s0:s1], dtype=bool)
        cam_valid = np.asarray(z["cam_valid"][s0:s1], dtype=bool)
    f_dir = frames_dir / uid
    frames = np.stack([_load_rgb(f_dir / f"{fi:05d}.jpg", image_hw) for fi in range(s0, s1)], axis=0)
    cp_gt = np.array([K256[0, 0], K256[1, 1], K256[0, 2], K256[1, 2], 1.0, 0.0], dtype=np.float32)
    print(f"[Pick {ds_name}] uid={uid} [{s0}:{s1}] score={best[0]:.2f} aspect={aspect:.3f} f=({K256[0,0]:.1f},{K256[1,1]:.1f})", flush=True)
    return {
        "uid": uid,
        "video": torch.from_numpy(frames),  # [T, 3, 256, 256] float32 [0,1]
        "K256": K256,
        "cam_params_gt": cp_gt,
        "aspect": aspect,
        "J_cam_gt": J_cam,
        "hand_valid": hand_valid,
        "cam_valid": cam_valid,
        "has_gt": True,
    }


def load_buildai_raw_fisheye(
    mp4_path: Path,
    tile_rc: tuple[int, int] = (1, 0),
    start_f: int = 360,
    n_frames: int = 240,
) -> dict[str, Any]:
    """Load RAW UN-RECTIFIED native fisheye factory footage from BuildAI (ZERO undistortion, ZERO GT)."""
    TW, TH = 200, 112
    r, c = tile_rc
    cap = cv2.VideoCapture(str(mp4_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    vid_list = []
    for _ in range(n_frames):
        ok, fr = cap.read()
        if not ok:
            break
        tile = fr[r * TH : (r + 1) * TH, c * TW : (c + 1) * TW]
        rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
        rgb256 = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC)
        vid_list.append(np.transpose(rgb256.astype(np.float32) / 255.0, (2, 0, 1)))
    cap.release()
    video = torch.from_numpy(np.stack(vid_list, axis=0))
    print(f"[Pick BuildAI Raw Fisheye] tile={tile_rc} [{start_f}:{start_f+len(vid_list)}] aspect={TW/TH:.3f}", flush=True)
    return {
        "uid": f"buildai_raw_r{r}c{c}_f{start_f}",
        "video": video,
        "K256": None,
        "cam_params_gt": np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32),
        "aspect": float(TW) / float(TH),
        "J_cam_gt": np.zeros((len(vid_list), 2, 21, 3), dtype=np.float32),
        "hand_valid": np.zeros((len(vid_list), 2), dtype=bool),
        "cam_valid": np.ones((len(vid_list),), dtype=bool),
        "has_gt": False,
    }


@torch.no_grad()
def run_one_camera(
    key: str,
    title: str,
    subtitle: str,
    clip: dict[str, Any],
    model: HandD4RTMaster,
    streamer: TurboPersistentStaticAnchorStream,
    device: torch.device,
) -> dict[str, Any]:
    video = clip["video"]
    T = int(video.shape[0])
    aspect = float(clip["aspect"])

    out = streamer.run_sequence(video, aspect_ratio=aspect, return_extra=True)
    J_cam_pred = out["mano_xyz_cam"].to(device).float()  # [T, 2, 21, 3]
    cam_hist = out["cam_hist"].to(device).float()        # [T, 6] (fx, fy, cx, cy, alpha, beta)
    # Use smoothed steady-state blind universal camera params (or per-frame cam_hist)
    # Using per-frame `cam_hist` honestly reflects true online blind camera adaptation!
    hand_conf = out.get("hand_conf", None)
    if hand_conf is not None:
        h_vis = (hand_conf.float().cpu().numpy() > 0.35)
    else:
        h_vis = np.ones((T, 2), dtype=bool)
    # Sanity depth gate
    j_np_raw = J_cam_pred.cpu().numpy()
    h_vis = h_vis & np.isfinite(j_np_raw).all(axis=(-1, -2)) & (j_np_raw[:, :, 0, 2] > 0.08) & (j_np_raw[:, :, 0, 2] < 2.5)

    # Quantitative A/B across RAW, One-Euro, and ViDiHand2-style Eq. (5) 2nd-order acceleration smoother!
    j_oe = _one_euro_causal_3d(j_np_raw, h_vis, fps=30.0, min_cutoff=2.2, beta=14.0, d_cutoff=1.0)
    j_a3 = _accel2_smooth_3d(j_np_raw, h_vis, lam=3.0)
    j_a6 = _accel2_smooth_3d(j_np_raw, h_vis, lam=6.0)
    j_a12 = _accel2_smooth_3d(j_np_raw, h_vis, lam=12.0)

    def _quick_stats(j_arr: np.ndarray) -> tuple[float, float, float]:
        jt = torch.from_numpy(j_arr).to(device).float()
        uL = project_universal_camera(jt[:, 0], cam_hist, (256, 256)).cpu().numpy()
        uR = project_universal_camera(jt[:, 1], cam_hist, (256, 256)).cpu().numpy()
        jl = []
        for s_i, uu in ((0, uL), (1, uR)):
            ok3 = h_vis[2:, s_i] & h_vis[1:-1, s_i] & h_vis[:-2, s_i]
            if ok3.any():
                jl.append(np.linalg.norm((uu[2:] - 2 * uu[1:-1] + uu[:-2]) * 255.0, axis=-1).mean(axis=-1)[ok3])
        jit_v = float(np.concatenate(jl).mean()) if jl else 0.0
        e2d, e3d = -1.0, -1.0
        if clip["has_gt"]:
            hv_g = clip["hand_valid"][:T]
            J_g = torch.from_numpy(clip["J_cam_gt"][:T]).to(device).float()
            cp_gt_t = torch.from_numpy(clip["cam_params_gt"].astype(np.float32)).to(device).view(1, 6).expand(T, 6)
            ugL = project_universal_camera(J_g[:, 0], cp_gt_t, (256, 256)).cpu().numpy()
            ugR = project_universal_camera(J_g[:, 1], cp_gt_t, (256, 256)).cpu().numpy()
            ug = np.stack([ugL, ugR], axis=1)
            up = np.stack([uL, uR], axis=1)
            im = hv_g[..., None] & (clip["J_cam_gt"][:T, ..., 2] > 0.06) & (ug[..., 0] >= 0) & (ug[..., 0] <= 1) & (ug[..., 1] >= 0) & (ug[..., 1] <= 1)
            if im.any():
                e2d = float(np.linalg.norm((up - ug) * 255.0, axis=-1)[im].mean())
            if hv_g.any():
                e3d = float((np.linalg.norm(j_arr - clip["J_cam_gt"][:T], axis=-1).mean(axis=-1) * 1000.0)[hv_g].mean())
        return jit_v, e2d, e3d

    st_raw = _quick_stats(j_np_raw)
    st_oe = _quick_stats(j_oe)
    st_a3 = _quick_stats(j_a3)
    st_a6 = _quick_stats(j_a6)
    st_a12 = _quick_stats(j_a12)
    print(
        f"  [AB {key:11s}] jit/2D/3D: RAW={st_raw[0]:.2f}/{st_raw[1]:.2f}/{st_raw[2]:.1f} | "
        f"OE={st_oe[0]:.2f}/{st_oe[1]:.2f}/{st_oe[2]:.1f} | "
        f"Acc2(λ=3)={st_a3[0]:.2f}/{st_a3[1]:.2f}/{st_a3[2]:.1f} | "
        f"Acc2(λ=6)={st_a6[0]:.2f}/{st_a6[1]:.2f}/{st_a6[2]:.1f} | "
        f"Acc2(λ=12)={st_a12[0]:.2f}/{st_a12[1]:.2f}/{st_a12[2]:.1f}",
        flush=True,
    )

    # Use ViDiHand2 Eq. (5) 2nd-order acceleration smoother (lam=6.0) BEFORE Swing-IK!
    j_np = j_a6
    J_cam_smooth = torch.from_numpy(j_np).to(device).float()
    jit_raw, jit_sm = st_raw[0], st_a6[0]

    # Skin 778-vert camera-frame MANO meshes via exact zero-MLP Swing-IK on smoothed 3D joints
    g_R, p_R = differentiable_swing_ik(J_cam_smooth.unsqueeze(0), model.mano_rest_op21, gn_iters=3)
    g_R, p_R = g_R[0], p_R[0]
    betas_t = out.get("betas_hist", None)
    if betas_t is not None and betas_t.shape[0] == T:
        bL = betas_t[:, 0].to(device).float()
        bR = betas_t[:, 1].to(device).float()
    else:
        bL = torch.zeros((T, 10), device=device, dtype=torch.float32)
        bR = torch.zeros((T, 10), device=device, dtype=torch.float32)

    vL_cam = skin_mano_batch(model.mano.left, g_R[:, 0], p_R[:, 0], bL) + J_cam_smooth[:, 0, 0:1, :]
    vR_cam = skin_mano_batch(model.mano.right, g_R[:, 1], p_R[:, 1], bR) + J_cam_smooth[:, 1, 0:1, :]

    # Project meshes & 21 joints strictly through BLIND predicted universal camera `cam_hist`!
    uv_vL = project_universal_camera(vL_cam, cam_hist, (256, 256)).cpu().numpy().astype(np.float32)  # [T, 778, 2]
    uv_vR = project_universal_camera(vR_cam, cam_hist, (256, 256)).cpu().numpy().astype(np.float32)  # [T, 778, 2]
    uv_jL = project_universal_camera(J_cam_smooth[:, 0], cam_hist, (256, 256)).cpu().numpy().astype(np.float32)  # [T, 21, 2]
    uv_jR = project_universal_camera(J_cam_smooth[:, 1], cam_hist, (256, 256)).cpu().numpy().astype(np.float32)  # [T, 21, 2]

    # Metrics if GT available
    err_2d_px = -1.0
    err_3d_mm = -1.0
    f_err_pct = -1.0
    cp_pred_med = np.median(cam_hist.cpu().numpy()[min(20, T - 1) :], axis=0).astype(np.float32)
    cp_gt = clip["cam_params_gt"].astype(np.float32)

    if clip["has_gt"]:
        hv_gt = clip["hand_valid"][:T]
        J_gt = torch.from_numpy(clip["J_cam_gt"][:T]).to(device).float()
        cp_gt_t = torch.from_numpy(cp_gt).to(device).view(1, 6).expand(T, 6)
        uv_gt_L = project_universal_camera(J_gt[:, 0], cp_gt_t, (256, 256)).cpu().numpy()
        uv_gt_R = project_universal_camera(J_gt[:, 1], cp_gt_t, (256, 256)).cpu().numpy()
        uv_gt = np.stack([uv_gt_L, uv_gt_R], axis=1)  # [T, 2, 21, 2]
        uv_pr = np.stack([uv_jL, uv_jR], axis=1)
        in_m = hv_gt[..., None] & (clip["J_cam_gt"][:T, ..., 2] > 0.06) & (uv_gt[..., 0] >= 0) & (uv_gt[..., 0] <= 1) & (uv_gt[..., 1] >= 0) & (uv_gt[..., 1] <= 1)
        if in_m.any():
            err_2d_px = float(np.linalg.norm((uv_pr - uv_gt) * 255.0, axis=-1)[in_m].mean())
        if hv_gt.any():
            err_3d_mm = float((np.linalg.norm(j_np - clip["J_cam_gt"][:T], axis=-1).mean(axis=-1) * 1000.0)[hv_gt].mean())
        f_err_pct = float(abs(cp_pred_med[0] - cp_gt[0]) / max(1.0, cp_gt[0]) * 100.0)

    rgb_u8 = np.clip(np.round(video.numpy().transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8)
    print(
        f"[{key:14s}] T={T} FPS={out['fps']:.1f} | Pred(fx={cp_pred_med[0]:.1f}, fy={cp_pred_med[1]:.1f}, a={cp_pred_med[4]:.2f}) "
        f"| GT(fx={cp_gt[0]:.1f}, a={cp_gt[4]:.2f}) | 2D={err_2d_px:.2f}px 3D={err_3d_mm:.1f}mm f_err={f_err_pct:.1f}% | jitter={jit_raw:.2f}->{jit_sm:.2f}px",
        flush=True,
    )
    return {
        "key": key,
        "title": title,
        "subtitle": subtitle,
        "uid": clip["uid"],
        "has_gt": clip["has_gt"],
        "aspect": aspect,
        "fps": float(out["fps"]),
        "err_2d_px": err_2d_px,
        "err_3d_mm": err_3d_mm,
        "f_err_pct": f_err_pct,
        "cp_gt": cp_gt,
        "cp_pred_med": cp_pred_med,
        "cam_hist": cam_hist.cpu().numpy().astype(np.float32),
        "rgb_u8": rgb_u8,
        "vL_cam": vL_cam.cpu().numpy().astype(np.float16),
        "vR_cam": vR_cam.cpu().numpy().astype(np.float16),
        "uv_vL": uv_vL,
        "uv_vR": uv_vR,
        "uv_jL": uv_jL,
        "uv_jR": uv_jR,
        "h_vis": h_vis.astype(bool),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    ckpt_path = REPO / "runs/exp_soma4d_final_stage2_5k/ckpt_latest.pt"
    data_root = Path("/global/scratch/users/ghr/zqy/fe2_data")
    buildai_mp4 = Path("/global/scratch/users/ghr/zqy/dataset/buildai_sample/readme_sample.mp4")
    out_dir = REPO / "runs/demo_video"
    out_dir.mkdir(parents=True, exist_ok=True)

    faces = {}
    for side, fn in [("left", "MANO_LEFT.pkl"), ("right", "MANO_RIGHT.pkl")]:
        with open(Path(mano_dir) / fn, "rb") as f:
            d = _ChumpySafeUnpickler(f, encoding="latin1").load()
        faces[side] = np.asarray(d["f"], dtype=np.int32)

    cfg = HandD4RTUCPEConfig.final_soma4d(mano_dir=mano_dir, use_grad_ckpt=False)
    model = HandD4RTMaster(cfg, num_anchor_tubelets=6).to(device).eval()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_soma4d_state_dict(model, ck.get("ema", ck["model"]), strict=True)
    step_val = int(ck.get("step", -1))
    print(f"[MultiCamDemo] Loaded step={step_val} EMA in {time.time()-t0:.1f}s", flush=True)

    N_FRAMES = 240
    c_h2o = pick_hand_rich_clip(data_root, "h2o", N_FRAMES)
    c_hot3d = pick_hand_rich_clip(data_root, "hot3d", N_FRAMES)
    c_arctic = pick_hand_rich_clip(data_root, "arctic", N_FRAMES)
    c_ace = pick_hand_rich_clip(data_root, "ace", N_FRAMES)

    # Panel 5: Extreme Equidistant Fisheye (alpha=0.00, off-center cx+10, cy-8) warped from SAME HOT3D clip!
    fish_vid, fish_cp = _warp_pinhole_to_universal_lens(
        c_hot3d["video"],
        c_hot3d["K256"],
        cx_tgt=float(c_hot3d["K256"][0, 2]) + 10.0,
        cy_tgt=float(c_hot3d["K256"][1, 2]) - 8.0,
        fx_scale=1.18,
        alpha_tgt=0.0,
        beta_tgt=0.0,
    )
    c_hot3d_fish = dict(c_hot3d)
    c_hot3d_fish["video"] = fish_vid
    c_hot3d_fish["cam_params_gt"] = fish_cp.astype(np.float32)
    c_hot3d_fish["uid"] = c_hot3d["uid"] + "_fisheye_a0"

    c_buildai = load_buildai_raw_fisheye(buildai_mp4, tile_rc=(1, 0), start_f=360, n_frames=N_FRAMES)

    # Pass accel2_lam=0.0 here only because this script runs an explicit RAW vs OE vs Accel2 A/B table
    streamer = TurboPersistentStaticAnchorStream.soma4d_final(
        model, device=device, keep_n=4, smart_p1_refresh=0, accel2_lam=0.0
    )
    # Warmup CUDA graphs
    _ = streamer.run_sequence(c_h2o["video"][:40], aspect_ratio=c_h2o["aspect"], return_extra=False)

    specs = [
        ("h2o",         "1. H2O · Azure Kinect",        "Tabletop Pinhole (Holdout)",      c_h2o),
        ("hot3d",       "2. HOT3D · Meta Aria",         "Wide-FOV Glasses (Holdout)",      c_hot3d),
        ("arctic",      "3. ARCTIC · Headcam Ego",      "Steep-Angle Bimanual (Holdout)",  c_arctic),
        ("ace",         "4. ACE · Zero-Shot OOD",       "Unseen Camera (0% in Training)",  c_ace),
        ("hot3d_fish",  "5. HOT3D · Extreme Fisheye",   "Equidistant α=0.00 + Off-Center", c_hot3d_fish),
        ("buildai_raw", "6. BuildAI · Wild Fisheye",    "Raw Factory Cam (Zero GT/Calib)", c_buildai),
    ]

    save_dict: dict[str, Any] = {
        "step": np.int32(step_val),
        "faces_L": faces["left"],
        "faces_R": faces["right"],
    }
    meta_list = []
    for key, title, sub, clip in specs:
        res = run_one_camera(key, title, sub, clip, model, streamer, device)
        meta_list.append({
            "key": res["key"],
            "title": res["title"],
            "subtitle": res["subtitle"],
            "uid": res["uid"],
            "has_gt": res["has_gt"],
            "aspect": res["aspect"],
            "fps": round(res["fps"], 2),
            "err_2d_px": round(res["err_2d_px"], 2),
            "err_3d_mm": round(res["err_3d_mm"], 2),
            "f_err_pct": round(res["f_err_pct"], 2),
            "cp_gt": [round(float(x), 3) for x in res["cp_gt"]],
            "cp_pred_med": [round(float(x), 3) for x in res["cp_pred_med"]],
        })
        for arr_k in ("rgb_u8", "vL_cam", "vR_cam", "uv_vL", "uv_vR", "uv_jL", "uv_jR", "h_vis", "cam_hist"):
            save_dict[f"{key}_{arr_k}"] = res[arr_k]

    save_dict["meta_json"] = np.array(json.dumps(meta_list, ensure_ascii=False))
    out_npz = out_dir / f"multicam_reproj_s{step_val}.npz"
    np.savez_compressed(out_npz, **save_dict)
    (out_dir / f"multicam_reproj_s{step_val}_meta.json").write_text(json.dumps(meta_list, indent=2, ensure_ascii=False))
    print(f"[MultiCamDemo] Saved -> {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
