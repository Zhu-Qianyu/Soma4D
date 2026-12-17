#!/usr/bin/env python3
"""Export full 4.85-min (5,820-frame) bare-hand Xperience-10M Zero-Shot 4D reconstruction
from final `ckpt_step05000.pt` EMA (`TurboPersistentStaticAnchorStream.soma4d_final`, 100% blind,
with built-in online 2f 2nd-order acceleration smoothing) into a compact gzipped bundle
for an interactive standalone White-Studio Three.js 3D HTML viewer.
"""
from __future__ import annotations

import base64
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

REPO = Path("/global/scratch/users/ghr/zqy/soma4d_final")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from hand_d4rt.closed_form_ik import differentiable_swing_ik
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, load_soma4d_state_dict
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig, project_universal_camera
from hand_d4rt.mano_layer import _ChumpySafeUnpickler
from hand_d4rt.streaming_fast import TurboPersistentStaticAnchorStream
from export_demo_assets import skin_mano_batch

# Import exact verified Xperience-10M loader from hand_d4rt/scripts
sys.path.insert(0, "/global/scratch/users/ghr/zqy/hand_d4rt/scripts")
from eval_ultralong_minutes import load_xperience_5min

OPENPOSE21_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def _anchor_w0(T_c2w: np.ndarray, J_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T0 = T_c2w[0].astype(np.float64)
    R0i = T0[:3, :3].T
    t0i = -(R0i @ T0[:3, 3])
    T0i = np.eye(4, dtype=np.float64)
    T0i[:3, :3] = R0i
    T0i[:3, 3] = t0i
    Tw0 = np.einsum("ij,njk->nik", T0i, T_c2w.astype(np.float64))
    Jw0 = np.einsum("nij,nskj->nski", Tw0[:, :3, :3], J_cam.astype(np.float64)) + Tw0[:, None, None, :3, 3]
    return Tw0.astype(np.float32), Jw0.astype(np.float32)


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert `[N, 3, 3]` rotation matrices to Three.js `[N, 4]` `(x, y, z, w)` quaternions."""
    N = R.shape[0]
    q = np.zeros((N, 4), dtype=np.float32)
    for i in range(N):
        m = R[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            q[i] = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            q[i] = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            q[i] = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            q[i] = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
        q[i] /= max(np.linalg.norm(q[i]), 1e-8)
    return q


def _umeyama_pa(p: np.ndarray, g: np.ndarray) -> float:
    p64, g64 = p.astype(np.float64), g.astype(np.float64)
    mp, mg = p64.mean(0), g64.mean(0)
    pc, gc = p64 - mp, g64 - mg
    vp = float(np.mean(np.sum(pc * pc, axis=1)))
    if vp < 1e-12:
        return 0.0
    U, D, Vt = np.linalg.svd((gc.T @ pc) / len(p64))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    sc = float(np.sum(D * np.diag(S)) / vp)
    t = mg - sc * (R @ mp)
    return float(np.linalg.norm(sc * (p64 @ R.T) + t - g64, axis=-1).mean() * 1000.0)


@torch.no_grad()
def query_clean_static_scene_cloud(
    model: HandD4RTMaster,
    video_all: torch.Tensor,
    T_w_cam_all: torch.Tensor,
    s_metric: float,
    hand_uv_all: np.ndarray,
    keyframe_starts: list[int],
    grid_n: int = 44,
    voxel_m: float = 0.014,
    max_pts: int = 38000,
    device: torch.device = torch.device("cuda"),
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse clean static metric RGB point cloud across multi-minute keyframes,
    masking out hands so the wooden pour-over coffee table & room look crisp and ghost-free."""
    us = torch.linspace(0.05, 0.95, grid_n, device=device)
    vs = torch.linspace(0.05, 0.95, grid_n, device=device)
    gy, gx = torch.meshgrid(vs, us, indexing="ij")
    u_flat = gx.reshape(1, -1)
    v_flat = gy.reshape(1, -1)
    Nq = u_flat.shape[1]
    ar = torch.tensor([1.0], device=device, dtype=torch.float32)

    pts_list, rgb_list, conf_list = [], [], []
    N = int(video_all.shape[0])
    for s0 in keyframe_starts:
        s0 = max(0, min(N - 32, int(s0)))
        vid32 = video_all[s0 : s0 + 32].unsqueeze(0).to(device).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mem = model.d4rt.encode_video(vid32, aspect_ratio=ar)
        for loc_f in (4, 16, 26):
            g_f = s0 + loc_f
            t_idx = torch.full((1, Nq), loc_f, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_tok = model.d4rt.query_embedder(vid32, u_flat, v_flat, t_idx, t_idx, t_idx)
                dec = model._decode_queries(q_tok, mem, attn_mask=None)
                raw = model.d4rt.heads(dec)
            xyz_c = raw["xyz_3d"][0].float() * float(s_metric)
            conf = torch.sigmoid(raw["confidence"][0].float())
            vis = torch.sigmoid(raw["visibility"][0].float())
            w = conf * vis

            # Exclude hand bounding regions so bare hands don't bake into static table cloud!
            u_np = u_flat[0].cpu().numpy()
            v_np = v_flat[0].cpu().numpy()
            not_hand = np.ones((Nq,), dtype=bool)
            for s in (0, 1):
                huv = hand_uv_all[g_f, s]
                if np.all(np.isfinite(huv)):
                    umin, umax = float(huv[:, 0].min()) - 0.06, float(huv[:, 0].max()) + 0.06
                    vmin, vmax = float(huv[:, 1].min()) - 0.06, float(huv[:, 1].max()) + 0.06
                    not_hand &= ~((u_np >= umin) & (u_np <= umax) & (v_np >= vmin) & (v_np <= vmax))
            not_hand_t = torch.from_numpy(not_hand).to(device)

            img = vid32[0, loc_f].float()
            ix = (u_flat[0] * 255.0).round().long().clamp(0, 255)
            iy = (v_flat[0] * 255.0).round().long().clamp(0, 255)
            rgb = img[:, iy, ix].T

            z = xyz_c[:, 2]
            ok = (z > 0.25) & (z < 2.60) & (w > 0.45) & not_hand_t
            Twc = T_w_cam_all[g_f].to(device).float()
            xyz_w = xyz_c[ok] @ Twc[:3, :3].T + Twc[:3, 3].unsqueeze(0)
            pts_list.append(xyz_w.cpu().numpy())
            rgb_list.append(rgb[ok].cpu().numpy())
            conf_list.append(w[ok].cpu().numpy())

    pts = np.concatenate(pts_list, axis=0)
    rgb = np.concatenate(rgb_list, axis=0)
    conf = np.concatenate(conf_list, axis=0)

    # Voxel grid deduplication (keep highest-confidence point per 1.4 cm voxel)
    vox = np.floor(pts / voxel_m).astype(np.int64)
    order = np.argsort(-conf)
    vox_s = vox[order]
    # Pack 3D voxel coords into unique keys
    vmin = vox_s.min(axis=0)
    vd = vox_s - vmin
    keys = vd[:, 0] * 100000000 + vd[:, 1] * 10000 + vd[:, 2]
    _, first_idx = np.unique(keys, return_index=True)
    keep = order[first_idx]
    pts, rgb, conf = pts[keep], rgb[keep], conf[keep]

    # Spatial outlier trim (keep central 98% radius around median)
    med = np.median(pts, axis=0)
    dist = np.linalg.norm(pts - med[None], axis=-1)
    r98 = float(np.percentile(dist, 98.5))
    in_r = dist <= r98
    pts, rgb, conf = pts[in_r], rgb[in_r], conf[in_r]

    if len(pts) > max_pts:
        top = np.argsort(-conf)[:max_pts]
        pts, rgb = pts[top], rgb[top]

    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    print(f"[SceneCloud] Fused {len(pts):,} clean metric static points (voxel={voxel_m*100:.1f}cm)", flush=True)
    return pts.astype(np.float32), rgb_u8


def _draw_2d_overlay_jpeg_b64(rgb: np.ndarray, uv_L: np.ndarray, uv_R: np.ndarray, vis: np.ndarray, size: int = 216) -> str:
    im = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).copy()
    for s, uv, lc, dc in (
        (0, uv_L, (14, 165, 233), (2, 132, 199)),
        (1, uv_R, (249, 115, 22), (234, 88, 12)),
    ):
        if not vis[s] or not np.all(np.isfinite(uv)):
            continue
        pts = np.stack([uv[:, 0] * (size - 1), uv[:, 1] * (size - 1)], axis=-1)
        for a, b in OPENPOSE21_EDGES:
            pa, pb = pts[a], pts[b]
            if -20 <= pa[0] <= size + 20 and -20 <= pa[1] <= size + 20 and -20 <= pb[0] <= size + 20 and -20 <= pb[1] <= size + 20:
                cv2.line(im, (int(round(pa[0])), int(round(pa[1]))), (int(round(pb[0])), int(round(pb[1]))), lc, 2, cv2.LINE_AA)
        for j in range(21):
            p = pts[j]
            if 0 <= p[0] < size and 0 <= p[1] < size:
                cv2.circle(im, (int(round(p[0])), int(round(p[1]))), 2, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(im, (int(round(p[0])), int(round(p[1]))), 1, dc, -1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", im[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    ckpt_path = REPO / "runs/exp_soma4d_final_stage2_5k/ckpt_step05000.pt"
    if not ckpt_path.exists():
        ckpt_path = REPO / "runs/exp_soma4d_final_stage2_5k/ckpt_latest.pt"
    xperience_dir = Path("/global/scratch/users/ghr/zqy/dataset/xperience_sample")
    out_dir = REPO / "runs/demo_video"
    out_dir.mkdir(parents=True, exist_ok=True)

    faces = {}
    for side, fn in [("left", "MANO_LEFT.pkl"), ("right", "MANO_RIGHT.pkl")]:
        with open(Path(mano_dir) / fn, "rb") as f:
            d = _ChumpySafeUnpickler(f, encoding="latin1").load()
        faces[side] = np.asarray(d["f"], dtype=np.int32)

    seq = load_xperience_5min(xperience_dir, keep_rgb_stride=24)
    N = int(seq["num_frames"])
    fps_src = float(seq["fps_src"])
    video = seq["video"]  # [5820, 3, 256, 256]

    cfg = HandD4RTUCPEConfig.final_soma4d(mano_dir=mano_dir, use_grad_ckpt=False)
    model = HandD4RTMaster(cfg, num_anchor_tubelets=6).to(device).eval()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_soma4d_state_dict(model, ck.get("ema", ck["model"]), strict=True)
    step_val = int(ck.get("step", 5000))
    print(f"[Xperience5Min] Loaded {ckpt_path.name} (step={step_val} EMA) in {time.time()-t0:.1f}s", flush=True)

    # 1. Run Soma4D Final (Persistent Static Anchors ON, 100% blind, built-in 2f accel2 smoother!)
    streamer_on = TurboPersistentStaticAnchorStream.soma4d_final(model, device=device)
    _ = streamer_on.run_sequence(video[:40], aspect_ratio=1.0, return_extra=False)
    out_on = streamer_on.run_sequence(video, aspect_ratio=1.0, return_extra=True)
    print(
        f"[ON ] N={N} FPS={out_on['fps']:.1f} VRAM={out_on['peak_vram_mb']:.0f}MB KV={out_on['kv_cache_mb']:.1f}MB "
        f"s={out_on['s_metric']:.3f} promoted={out_on['promoted_frames']}",
        flush=True,
    )

    # 2. Run No-Anchors Control (Anchors OFF, exact same weights & blind optics!)
    streamer_off = TurboPersistentStaticAnchorStream.soma4d_final(model, device=device, use_static_anchors=False)
    _ = streamer_off.run_sequence(video[:40], aspect_ratio=1.0, return_extra=False)
    out_off = streamer_off.run_sequence(video, aspect_ratio=1.0, return_extra=True)
    print(f"[OFF] N={N} FPS={out_off['fps']:.1f}", flush=True)

    # 3. Express GT, ON, OFF strictly in Frame-0 Metric World W_0 (zero post-hoc Sim(3)!)
    T_gt_w0, J_gt_w0 = _anchor_w0(seq["cam_T"].numpy(), seq["J_cam"].numpy())
    T_on_w0, J_on_w0 = _anchor_w0(out_on["T_w_cam"].numpy(), out_on["mano_xyz_cam"].numpy())
    T_off_w0, J_off_w0 = _anchor_w0(out_off["T_w_cam"].numpy(), out_off["mano_xyz_cam"].numpy())

    # Align display frame to upright gravity-friendly orientation using GT's frame-0 pitch/roll:
    # In Xperience-10M, GT `cam_T[0]` maps cam0 -> world_up (where world Z is UP or Y is UP).
    # Let's check GT world up vector from original `seq["cam_T"]`!
    T_gt_orig = seq["cam_T"].numpy()
    # Original world gravity/up rotated into W_0: R_w0_from_orig = T_gt_orig[0, :3, :3].T
    # To make Three.js Y-UP cleanly: original Xperience-10M SLAM world has Z-UP (`t_all` height in z).
    # Wait: rotate W_0 -> Three.js Y-up via R_disp = R_yup @ T_gt_orig[0, :3, :3] (pure rigid SO(3) rotation, preserves 100% exact meters & errors!)
    R_zup_to_yup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    R_disp = (R_zup_to_yup @ T_gt_orig[0, :3, :3]).astype(np.float32)

    def _apply_R_T(T_arr: np.ndarray) -> np.ndarray:
        T_out = T_arr.copy()
        T_out[:, :3, :3] = np.einsum("ij,njk->nik", R_disp, T_arr[:, :3, :3])
        T_out[:, :3, 3] = T_arr[:, :3, 3] @ R_disp.T
        return T_out

    def _apply_R_pts(P_arr: np.ndarray) -> np.ndarray:
        return (P_arr @ R_disp.T).astype(np.float32)

    # Compute exact metrics BEFORE display rotation (rotation-invariant anyway!)
    hv = seq["hand_valid"].numpy()
    ate_on = np.linalg.norm(T_on_w0[:, :3, 3] - T_gt_w0[:, :3, 3], axis=-1) * 1000.0
    ate_off = np.linalg.norm(T_off_w0[:, :3, 3] - T_gt_w0[:, :3, 3], axis=-1) * 1000.0
    tr_on = np.einsum("nii->n", np.einsum("nji,njk->nik", T_on_w0[:, :3, :3], T_gt_w0[:, :3, :3]))
    rot_on = np.degrees(np.arccos(np.clip((tr_on - 1.0) * 0.5, -1.0, 1.0)))
    tr_off = np.einsum("nii->n", np.einsum("nji,njk->nik", T_off_w0[:, :3, :3], T_gt_w0[:, :3, :3]))
    rot_off = np.degrees(np.arccos(np.clip((tr_off - 1.0) * 0.5, -1.0, 1.0)))

    w_on_err = np.linalg.norm(J_on_w0 - J_gt_w0, axis=-1).mean(axis=-1) * 1000.0
    w_off_err = np.linalg.norm(J_off_w0 - J_gt_w0, axis=-1).mean(axis=-1) * 1000.0
    c_on_err = np.linalg.norm(out_on["mano_xyz_cam"].numpy() - seq["J_cam"].numpy(), axis=-1).mean(axis=-1) * 1000.0

    # Sample PA-MPJPE every 5 frames for speed
    pa_list = []
    for t_i in range(0, N, 5):
        for s_i in (0, 1):
            if hv[t_i, s_i]:
                pa_list.append(_umeyama_pa(out_on["mano_xyz_cam"].numpy()[t_i, s_i], seq["J_cam"].numpy()[t_i, s_i]))

    fin_start = int(N * 0.80)  # Final minute (last 20%)
    path_m = float(np.linalg.norm(np.diff(T_gt_w0[:, :3, 3], axis=0), axis=-1).sum())
    cp_med = np.median(out_on["cam_hist"].numpy()[40:], axis=0)
    f_err_pct = float(abs(cp_med[0] - float(seq["K256"][0, 0])) / float(seq["K256"][0, 0]) * 100.0)

    stats = {
        "step": step_val,
        "num_frames": N,
        "duration_min": round(N / fps_src / 60.0, 2),
        "fps_src": fps_src,
        "path_m": round(path_m, 2),
        "stream_fps": round(float(out_on["fps"]), 1),
        "vram_gb": round(float(out_on["peak_vram_mb"]) / 1024.0, 2),
        "kv_mb": round(float(out_on["kv_cache_mb"]), 1),
        "ate_on_all_mm": round(float(ate_on.mean()), 1),
        "ate_on_fin_mm": round(float(ate_on[fin_start:].mean()), 1),
        "ate_off_all_mm": round(float(ate_off.mean()), 1),
        "ate_off_fin_mm": round(float(ate_off[fin_start:].mean()), 1),
        "ate_ratio_fin": round(float(ate_off[fin_start:].mean() / max(1e-3, ate_on[fin_start:].mean())), 1),
        "rot_on_all_deg": round(float(rot_on.mean()), 2),
        "rot_on_fin_deg": round(float(rot_on[fin_start:].mean()), 2),
        "rot_off_fin_deg": round(float(rot_off[fin_start:].mean()), 1),
        "world_hand_on_mm": round(float(w_on_err[hv].mean()), 1),
        "world_hand_on_fin_mm": round(float(w_on_err[fin_start:][hv[fin_start:]].mean()), 1),
        "world_hand_off_mm": round(float(w_off_err[hv].mean()), 1),
        "world_hand_off_fin_mm": round(float(w_off_err[fin_start:][hv[fin_start:]].mean()), 1),
        "cam_hand_on_mm": round(float(c_on_err[hv].mean()), 1),
        "pa_mm": round(float(np.mean(pa_list)), 2) if pa_list else -1.0,
        "blind_fx": round(float(cp_med[0]), 1),
        "gt_fx": round(float(seq["K256"][0, 0]), 1),
        "blind_alpha": round(float(cp_med[4]), 2),
        "f_err_pct": round(f_err_pct, 1),
        "promoted_frames": [int(x) for x in out_on["promoted_frames"]],
    }
    print("\n=== STEP 5000 EMA · 4.85-MIN ZERO-SHOT XPERIENCE-10M METRICS ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)

    # 4. Fuse clean static metric scene point cloud (hands masked out!)
    kf_starts = [int(x) for x in np.linspace(0, N - 32, 16)]
    pts_w0, pts_rgb = query_clean_static_scene_cloud(
        model,
        video,
        torch.from_numpy(T_on_w0),
        float(out_on["s_metric"]),
        out_on["mano_uv"].numpy(),
        kf_starts,
        grid_n=44,
        voxel_m=0.015,
        max_pts=36000,
        device=device,
    )

    # Rotate scene cloud & trajectories into upright Three.js Y-up display frame
    pts_disp = _apply_R_pts(pts_w0)
    T_gt_d = _apply_R_T(T_gt_w0)
    T_on_d = _apply_R_T(T_on_w0)
    T_off_d = _apply_R_T(T_off_w0)

    # Center scene nicely around camera/table mean X,Z and floor Y=0
    center = np.array([
        float(np.median(pts_disp[:, 0])),
        float(np.percentile(pts_disp[:, 1], 5)),
        float(np.median(pts_disp[:, 2])),
    ], dtype=np.float32)
    pts_disp = pts_disp - center[None]
    T_gt_d[:, :3, 3] -= center[None]
    T_on_d[:, :3, 3] -= center[None]
    T_off_d[:, :3, 3] -= center[None]

    # 5. Subsample stride=4 (`1,455` smooth frames) and skin 778-vert bare-hand MANO meshes in display world frame!
    STRIDE = 4
    idx_sub = np.arange(0, N, STRIDE)
    M = len(idx_sub)

    J_cam_sub = out_on["mano_xyz_cam"][idx_sub].to(device).float()  # [M, 2, 21, 3]
    h_prob_sub = out_on["hand_prob"][idx_sub].numpy()               # [M, 2]
    h_vis_sub = (h_prob_sub > 0.35) & np.isfinite(J_cam_sub.cpu().numpy()).all(axis=(-1, -2)) & (J_cam_sub.cpu().numpy()[:, :, 0, 2] > 0.08)

    # Skin in batches of 256 so VRAM stays tiny
    vL_w_all = np.zeros((M, 778, 3), dtype=np.float32)
    vR_w_all = np.zeros((M, 778, 3), dtype=np.float32)
    Twc_sub = torch.from_numpy(T_on_d[idx_sub]).to(device).float()
    for b0 in range(0, M, 256):
        b1 = min(M, b0 + 256)
        jc_b = J_cam_sub[b0:b1]
        gR_b, pR_b = differentiable_swing_ik(jc_b.unsqueeze(0), model.mano_rest_op21, gn_iters=3)
        gR_b, pR_b = gR_b[0], pR_b[0]
        zb = torch.zeros((b1 - b0, 10), device=device, dtype=torch.float32)
        vL_c = skin_mano_batch(model.mano.left, gR_b[:, 0], pR_b[:, 0], zb) + jc_b[:, 0, 0:1, :]
        vR_c = skin_mano_batch(model.mano.right, gR_b[:, 1], pR_b[:, 1], zb) + jc_b[:, 1, 0:1, :]
        R_b = Twc_sub[b0:b1, :3, :3]
        t_b = Twc_sub[b0:b1, :3, 3].unsqueeze(1)
        vL_w_all[b0:b1] = (torch.bmm(vL_c, R_b.transpose(1, 2)) + t_b).cpu().numpy()
        vR_w_all[b0:b1] = (torch.bmm(vR_c, R_b.transpose(1, 2)) + t_b).cpu().numpy()

    # Quantize meshes to 0.5 mm int16 (scale = 2000.0 -> +/-16m range, 0.5mm precision, tiny gzip!)
    SCALE_Q = 2000.0
    vL_q = np.clip(np.round(vL_w_all * SCALE_Q), -32767, 32767).astype(np.int16)
    vR_q = np.clip(np.round(vR_w_all * SCALE_Q), -32767, 32767).astype(np.int16)
    pts_q = np.clip(np.round(pts_disp * SCALE_Q), -32767, 32767).astype(np.int16)

    # Delta-encode int16 vertex frames along time (huge gzip boost: ~3x smaller!)
    vL_delta = np.empty_like(vL_q)
    vR_delta = np.empty_like(vR_q)
    vL_delta[0] = vL_q[0]
    vL_delta[1:] = vL_q[1:] - vL_q[:-1]
    vR_delta[0] = vR_q[0]
    vR_delta[1:] = vR_q[1:] - vR_q[:-1]

    # Build RGB PiP thumbnails every 24 frames (exact match to rgb_cache)
    uv_all_np = out_on["mano_uv"].numpy()
    hp_all_np = out_on["hand_prob"].numpy()
    pip_frames = sorted([f for f in seq["rgb_cache"].keys() if f % 24 == 0])
    pip_jpegs = []
    for f_i in pip_frames:
        vis_i = hp_all_np[f_i] > 0.35
        pip_jpegs.append(_draw_2d_overlay_jpeg_b64(seq["rgb_cache"][f_i], uv_all_np[f_i, 0], uv_all_np[f_i, 1], vis_i, size=216))

    # Pack anchor poses (frame 0 + promoted frames, capped at last 6 active)
    anc_frames = [0] + [int(f) for f in out_on["promoted_frames"]]
    anc_pos = T_on_d[anc_frames, :3, 3].tolist()
    anc_quat = _rotmat_to_quat_xyzw(T_on_d[anc_frames, :3, :3]).tolist()

    # Build compact binary payload + metadata JSON
    bundle = {
        "stats": stats,
        "stride": STRIDE,
        "num_sub": M,
        "scale_q": SCALE_Q,
        "frames": idx_sub.tolist(),
        "reappear": (out_on["reappear_counts"].numpy()[idx_sub] > 0.5).astype(np.uint8).tolist(),
        "ate_on_sub": np.round(ate_on[idx_sub], 1).tolist(),
        "ate_off_sub": np.round(ate_off[idx_sub], 1).tolist(),
        "pos_gt": np.round(T_gt_d[idx_sub, :3, 3], 4).tolist(),
        "pos_on": np.round(T_on_d[idx_sub, :3, 3], 4).tolist(),
        "quat_on": np.round(_rotmat_to_quat_xyzw(T_on_d[idx_sub, :3, :3]), 4).tolist(),
        "pos_off": np.round(T_off_d[idx_sub, :3, 3], 4).tolist(),
        "quat_off": np.round(_rotmat_to_quat_xyzw(T_off_d[idx_sub, :3, :3]), 4).tolist(),
        "h_vis": h_vis_sub.astype(np.uint8).tolist(),
        "anc_frames": anc_frames,
        "anc_pos": [[round(v, 4) for v in p] for p in anc_pos],
        "anc_quat": [[round(v, 4) for v in q] for q in anc_quat],
        "faces_L": faces["left"].reshape(-1).tolist(),
        "faces_R": faces["right"].reshape(-1).tolist(),
        "num_pts": int(len(pts_q)),
        "pts_q_b64": base64.b64encode(pts_q.tobytes()).decode("ascii"),
        "pts_rgb_b64": base64.b64encode(pts_rgb.tobytes()).decode("ascii"),
        "vL_delta_b64": base64.b64encode(vL_delta.tobytes()).decode("ascii"),
        "vR_delta_b64": base64.b64encode(vR_delta.tobytes()).decode("ascii"),
        "pip_frames": pip_frames,
        "pip_jpegs": pip_jpegs,
    }

    out_gz = out_dir / f"xperience_5min_s{step_val}_bundle.json.gz"
    raw_bytes = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    with gzip.open(out_gz, "wb", compresslevel=6) as f:
        f.write(raw_bytes)
    (out_dir / f"xperience_5min_s{step_val}_stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"[Xperience5Min] Saved compact 3D bundle -> {out_gz} ({out_gz.stat().st_size/1e6:.2f} MB gzipped from {len(raw_bytes)/1e6:.1f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
