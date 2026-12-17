#!/usr/bin/env python3
"""Multi-Person / Multi-Hand Long-Horizon (600-Frame, 20s) Drift & Ego-Locking Stress Test on BuildAI.

Evaluates HandD4RTMaster (Step 20,000 EMA, 100% blind `known_cam_params=None`) on 6 challenging
multi-person / multi-hand / dynamic-conveyor BuildAI Egocentric-10K 600-frame (20s) sequences
extracted directly from `buildai_sample/readme_sample.mp4` (`1800` frames, 3x3 mosaic).

Compares `Ours (Static-Anchor, K_a=6)` vs `No Anchor (Live-Only Odometry)` on:
1. Camera / 3D world trajectory drift ("飘逸"):
   - Max displacement, end-to-start displacement, path length, frame-to-frame jump P95/max.
   - Zero-GT Visual Revisit Loop-Closure Drift: median `||t(j)-t(i)||` (mm) & `rot(R_i, R_j)` (deg)
     across visually identical distant frame pairs (`j - i >= 150`, high static-background NCC).
   - 12-keyframe fused 3D world map sharpness (`No Anchor` smearing vs `Ours` rigid lock).
2. Multi-hand ego-locking ("串手 / 乱跳"):
   - 2D/3D MANO overlay across crowded 3-6 hand conveyor & foundry frames.
   - Per-frame 3D wrist jump rate & count of sudden `> 10 cm/frame` teleports.
   - Learned D4RT 8x8 static-point confidence heatmap overlaid on crowded frames to verify
     whether moving coworkers' hands & moving conveyor belts are automatically down-weighted.

Outputs (100% Pure PIL + NumPy + OpenCV + PyTorch):
- `multiperson_stats.json`
- `mp_1_2d_multihand_grid.png` (6 clips x 8 frames across 20s)
- `mp_2_static_conf_rejection.png` (6 clips x [RGB+Skel | 8x8 Static Conf | Hand Zoom | Metric Depth])
- `mp_3_drift_showdown_3d.png` (6 clips x [Scorecard | 3D No-Anchor | 3D Ours | Top-Down + Drift Curves])
- 3 side-by-side 3-panel animated GIF + MP4 videos (`pink_conveyor_4hands`, `assemble_coworker`, `factory_walk_crowd`)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.hand_d4rt import OPENPOSE21_PARENTS
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, load_soma4d_state_dict
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig, project_universal_camera
from hand_d4rt.mano_layer import _ChumpySafeUnpickler, _to_numpy
from hand_d4rt.streaming_anchor import PersistentStaticAnchorStream


FINGER_RGB_L = [
    (0, 229, 255),
    (24, 255, 255),
    (64, 196, 255),
    (68, 138, 255),
    (130, 100, 255),
]
FINGER_RGB_R = [
    (255, 110, 64),
    (255, 171, 64),
    (255, 215, 64),
    (255, 82, 82),
    (255, 64, 129),
]

# 6 genuinely multi-person / multi-hand / dynamic 600-frame (20s) BuildAI clips from readme_sample.mp4:
# (name, tile_row, tile_col, start_frame, num_frames, crowded_peak_frame_offset, description)
MULTIPERSON_SPECS: list[tuple[str, int, int, int, int, int, str]] = [
    ("pink_conveyor_4hands", 1, 2, 540, 600, 420, "3 workers, 4-6 hands + moving belt"),
    ("pink_conveyor_late", 1, 2, 1180, 600, 380, "3 workers, left coworker cross-reach"),
    ("assemble_coworker", 2, 0, 900, 600, 300, "Green bench + coworker 2-arm reach"),
    ("factory_walk_crowd", 0, 2, 360, 600, 480, "Walking crowd (3 ppl) + 360 turns"),
    ("factory_foundry_helmets", 0, 2, 1180, 600, 260, "Red-helmet coworker + tray handoff"),
    ("sewing_turnaround", 2, 1, 1180, 600, 460, "Machine revisit + 120deg aisle turn"),
]

VIDEO_CLIPS = ("pink_conveyor_4hands", "assemble_coworker", "factory_walk_crowd")


def load_font(size: int = 14) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def turbo_colormap(x: np.ndarray) -> np.ndarray:
    t = np.clip(x.astype(np.float32), 0.0, 1.0)
    stops = np.array([0.0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0], dtype=np.float32)
    cols = np.array(
        [
            [48, 18, 59],
            [65, 69, 171],
            [42, 165, 224],
            [72, 214, 115],
            [240, 206, 52],
            [242, 97, 29],
            [122, 4, 3],
        ],
        dtype=np.float32,
    )
    out = np.zeros(t.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, stops, cols[:, c])
    return np.clip(out, 0, 255).astype(np.uint8)


class FullMANOMeshReconstructor:
    def __init__(self, mano_dir: str | Path) -> None:
        self.sides: dict[int, dict[str, np.ndarray]] = {}
        for side_idx, fname in ((0, "MANO_LEFT.pkl"), (1, "MANO_RIGHT.pkl")):
            p = Path(mano_dir) / fname
            with open(p, "rb") as f:
                data = _ChumpySafeUnpickler(f, encoding="latin1").load()
            kintree = np.asarray(data["kintree_table"], dtype=np.int64)
            parents = kintree[0].copy()
            parents[0] = -1
            self.sides[side_idx] = {
                "v_template": _to_numpy(data["v_template"]).astype(np.float32),
                "shapedirs": _to_numpy(data["shapedirs"])[:, :, :10].astype(np.float32),
                "J_regressor": _to_numpy(data["J_regressor"]).astype(np.float32),
                "posedirs": _to_numpy(data["posedirs"]).reshape(778 * 3, 135).astype(np.float32),
                "weights": _to_numpy(data["weights"]).astype(np.float32),
                "faces": np.asarray(data["f"], dtype=np.int32),
                "parents": parents,
            }

    def pose_mesh(
        self,
        side: int,
        g_R: np.ndarray,
        p_R: np.ndarray,
        betas: np.ndarray,
        t_wrist: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        m = self.sides[side]
        v_shaped = m["v_template"] + np.einsum("vcd,d->vc", m["shapedirs"], betas)
        J_rest = m["J_regressor"] @ v_shaped

        full_R = np.concatenate([g_R[None], p_R], axis=0)
        pose_feat = (p_R - np.eye(3, dtype=np.float32)[None]).reshape(135)
        v_posed = v_shaped + (m["posedirs"] @ pose_feat).reshape(778, 3)

        G_world = []
        for i in range(16):
            par = int(m["parents"][i])
            T_loc = np.eye(4, dtype=np.float32)
            T_loc[:3, :3] = full_R[i]
            T_loc[:3, 3] = J_rest[0] if par < 0 else (J_rest[i] - J_rest[par])
            G_world.append(T_loc if par < 0 else (G_world[par] @ T_loc))
        G = np.stack(G_world, axis=0)
        wrist_posed = G[0, :3, 3].copy()

        J_h = np.concatenate([J_rest, np.zeros((16, 1), dtype=np.float32)], axis=-1)
        G_rel = G.copy()
        G_rel[:, :, 3] = G[:, :, 3] - np.einsum("jab,jb->ja", G, J_h)

        T_v = np.einsum("vj,jab->vab", m["weights"], G_rel)
        v_h = np.concatenate([v_posed, np.ones((778, 1), dtype=np.float32)], axis=-1)
        verts_local = np.einsum("vab,vb->va", T_v, v_h)[:, :3] - wrist_posed[None, :]
        return verts_local + t_wrist[None, :], m["faces"]


def extract_buildai_mosaic_clips(
    mp4_path: Path,
    specs: list[tuple[str, int, int, int, int, int, str]],
) -> dict[str, dict[str, Any]]:
    """Extract and undistort exact BuildAI 448x252 pinhole clips from the 60s 3x3 mosaic."""
    TW, TH, W, H = 200, 112, 448, 252
    s = TW / 1920.0
    Kf = np.array(
        [[1030.59 * s, 0.0, 966.69 * s], [0.0, 1032.82 * TH / 1080.0, 539.69 * TH / 1080.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    Df = np.array([-0.1166, -0.0236, 0.0694, -0.0463], dtype=np.float64)
    f_out = Kf[0, 0] * W / TW
    Kn = np.array([[f_out, 0.0, W / 2.0 - 0.5], [0.0, f_out, H / 2.0 - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(Kf, Df, np.eye(3), Kn, (W, H), cv2.CV_32FC1)

    cap = cv2.VideoCapture(str(mp4_path))
    raw_frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        raw_frames.append(fr)
    cap.release()
    total = len(raw_frames)
    print(f"[Extract] Loaded {total} mosaic frames from {mp4_path} (pinhole fx_448={f_out:.1f}, fx_256={f_out*256/W:.1f})", flush=True)

    clips: dict[str, dict[str, Any]] = {}
    for name, r, c, t0, n_req, peak_t, desc in specs:
        n_avail = min(n_req, total - t0)
        n_even = (n_avail // 2) * 2
        native_rgb = np.empty((n_even, H, W, 3), dtype=np.uint8)
        vid_256 = np.empty((n_even, 3, 256, 256), dtype=np.float32)
        for i in range(n_even):
            tile_bgr = raw_frames[t0 + i][r * TH : (r + 1) * TH, c * TW : (c + 1) * TW]
            rect_bgr = cv2.remap(tile_bgr, m1, m2, cv2.INTER_CUBIC)
            rect_rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)
            native_rgb[i] = rect_rgb
            im256 = cv2.resize(rect_rgb, (256, 256), interpolation=cv2.INTER_AREA)
            vid_256[i] = np.transpose(im256.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
        clips[name] = {
            "native_rgb": native_rgb,
            "vid_256": torch.from_numpy(vid_256),
            "aspect": float(W) / float(H),
            "peak_t": min(peak_t, n_even - 1),
            "desc": desc,
            "tile": [r, c],
            "start_frame": t0,
            "num_frames": n_even,
        }
    return clips


def find_visual_revisit_pairs(native_rgb: np.ndarray, min_gap: int = 150, top_k: int = 20) -> tuple[list[tuple[int, int, float]], float]:
    """Zero-GT loop-closure proxy: find distant frame pairs `(i, j)` (`j - i >= min_gap`) with highest static-image NCC."""
    N = len(native_rgb)
    # Downsample to 48x27 grayscale every 4 frames -> 150x150 similarity matrix (instant!)
    stride = 4
    idxs = np.arange(0, N, stride)
    vecs = []
    for idx in idxs:
        g = cv2.cvtColor(cv2.resize(native_rgb[idx], (48, 27), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Emphasize outer/upper static frame border slightly less sensitive to lower-center hands
        g = g.reshape(-1)
        g = g - g.mean()
        nrm = float(np.linalg.norm(g)) + 1e-6
        vecs.append(g / nrm)
    V = np.stack(vecs, axis=0)  # [M, D]
    S = V @ V.T  # [M, M] NCC in [-1, 1]

    M = len(idxs)
    pairs: list[tuple[float, int, int]] = []
    min_step = max(1, min_gap // stride)
    for a in range(M):
        for b in range(a + min_step, M):
            pairs.append((float(S[a, b]), int(idxs[a]), int(idxs[b])))
    pairs.sort(key=lambda x: x[0], reverse=True)
    # Greedily keep well-spaced distinct pairs (at least 16 frames apart from previously chosen pairs)
    chosen: list[tuple[int, int, float]] = []
    for score, i, j in pairs:
        if score < 0.65 and len(chosen) >= 8:
            break
        if all(abs(i - ci) >= 12 or abs(j - cj) >= 12 for ci, cj, _ in chosen):
            chosen.append((i, j, score))
            if len(chosen) >= top_k:
                break
    mean_ncc = float(np.mean([p[2] for p in chosen])) if chosen else 0.0
    return chosen, mean_ncc


def compute_drift_stats(
    res: dict[str, Any],
    revisit_pairs: list[tuple[int, int, float]],
) -> dict[str, Any]:
    T = res["T_w_cam"].numpy()  # [N, 4, 4]
    pos = T[:, :3, 3]
    R = T[:, :3, :3]
    N = len(pos)

    disp_from_0 = np.linalg.norm(pos - pos[0:1], axis=-1)
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=-1) * 1000.0  # mm
    path_len = float(steps.sum() / 1000.0)

    # Rotation angle from frame 0
    tr = np.einsum("nii->n", np.matmul(R[0].T[None], R))
    rot0_deg = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))

    # Visual revisit camera drift (mm & deg)
    rev_t_mm = []
    rev_r_deg = []
    for i, j, _ in revisit_pairs:
        rev_t_mm.append(float(np.linalg.norm(pos[j] - pos[i]) * 1000.0))
        tr_ij = float(np.trace(R[i].T @ R[j]))
        rev_r_deg.append(float(math.degrees(math.acos(max(-1.0, min(1.0, (tr_ij - 1.0) * 0.5))))))

    # Multi-hand ego-locking stability
    hp = res["hand_prob"].numpy()
    uv_m = res["mano_uv"].numpy()
    uv_q = res["query_uv"].numpy()
    j_cam = res["mano_xyz_cam"].numpy()  # [N, 2, 21, 3]
    valid_h = hp > 0.5
    unity_px = float(np.linalg.norm((uv_m - uv_q) * 255.0, axis=-1).mean(-1)[valid_h].mean()) if valid_h.any() else 0.0

    wrist_jumps_mm = []
    jump_gt10cm = 0
    for side in (0, 1):
        for t in range(1, N):
            if hp[t, side] > 0.5 and hp[t - 1, side] > 0.5:
                d_mm = float(np.linalg.norm(j_cam[t, side, 0] - j_cam[t - 1, side, 0]) * 1000.0)
                wrist_jumps_mm.append(d_mm)
                if d_mm > 100.0:
                    jump_gt10cm += 1

    s_hist = res["s_hist"].numpy()
    s_early = float(s_hist[min(60, N - 1)])
    s_late = float(s_hist[-1])
    cp = res["cam_params"].numpy()
    reapp_pct = float((res["reappear_counts"] > 0).float().mean().item() * 100.0)

    return {
        "frames": int(N),
        "fps": round(float(res["fps"]), 1),
        "max_disp_m": round(float(disp_from_0.max()), 3),
        "end_disp_m": round(float(disp_from_0[-1]), 3),
        "median_disp_m": round(float(np.median(disp_from_0)), 3),
        "path_len_m": round(path_len, 2),
        "step_med_mm": round(float(np.median(steps)), 2),
        "step_p95_mm": round(float(np.percentile(steps, 95)), 2),
        "step_max_mm": round(float(steps.max()), 1),
        "rot_max_deg": round(float(rot0_deg.max()), 1),
        "revisit_drift_med_mm": round(float(np.median(rev_t_mm)), 1) if rev_t_mm else -1.0,
        "revisit_drift_mean_mm": round(float(np.mean(rev_t_mm)), 1) if rev_t_mm else -1.0,
        "revisit_rot_med_deg": round(float(np.median(rev_r_deg)), 2) if rev_r_deg else -1.0,
        "anchors": len(res["promoted_frames"]),
        "promoted_frames": [int(x) for x in res["promoted_frames"]],
        "reapp_pct": round(reapp_pct, 1),
        "hand_L_pct": round(float((hp[:, 0] > 0.5).mean() * 100.0), 1),
        "hand_R_pct": round(float((hp[:, 1] > 0.5).mean() * 100.0), 1),
        "unity_2d_px": round(unity_px, 2),
        "wrist_step_med_mm": round(float(np.median(wrist_jumps_mm)), 1) if wrist_jumps_mm else 0.0,
        "wrist_step_p95_mm": round(float(np.percentile(wrist_jumps_mm, 95)), 1) if wrist_jumps_mm else 0.0,
        "wrist_step_max_mm": round(float(np.max(wrist_jumps_mm)), 1) if wrist_jumps_mm else 0.0,
        "wrist_jump_gt10cm": int(jump_gt10cm),
        "s_metric_early": round(s_early, 3),
        "s_metric_late": round(s_late, 3),
        "s_drift_pct": round(abs(s_late - s_early) / max(s_early, 1e-4) * 100.0, 2),
        "fx_256": round(float(cp[0]), 1),
        "alpha": round(float(cp[4]), 3),
    }


def draw_badge(
    im: Image.Image,
    text: str,
    xy: tuple[int, int],
    font: ImageFont.ImageFont,
    color: tuple[int, int, int] = (255, 255, 255),
    bg: tuple[int, int, int, int] = (10, 14, 22, 185),
) -> None:
    draw = ImageDraw.Draw(im, "RGBA")
    bbox = draw.textbbox(xy, text, font=font)
    pad = 4
    draw.rounded_rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad], radius=4, fill=bg)
    draw.text(xy, text, fill=color, font=font)


def render_skeleton_pil(
    base_rgb: np.ndarray,
    uv_mano: np.ndarray,
    uv_query: np.ndarray | None,
    hand_prob: np.ndarray,
    lw: int = 2,
    r_pt: int = 3,
    prob_thresh: float = 0.45,
) -> Image.Image:
    im = Image.fromarray(base_rgb.copy(), mode="RGB")
    draw = ImageDraw.Draw(im, "RGBA")
    H0, W0 = base_rgb.shape[:2]
    for side in (0, 1):
        if float(hand_prob[side]) < prob_thresh:
            continue
        cols = FINGER_RGB_L if side == 0 else FINGER_RGB_R
        pts = np.stack([uv_mano[side, :, 0] * (W0 - 1), uv_mano[side, :, 1] * (H0 - 1)], axis=-1)
        if uv_query is not None:
            qpts = np.stack([uv_query[side, :, 0] * (W0 - 1), uv_query[side, :, 1] * (H0 - 1)], axis=-1)
            for j in range(21):
                qx, qy = float(qpts[j, 0]), float(qpts[j, 1])
                rq = r_pt + 1
                draw.ellipse([qx - rq, qy - rq, qx + rq, qy + rq], outline=(255, 238, 88, 210), width=1)
        for j in range(1, 21):
            p = OPENPOSE21_PARENTS[j]
            c = cols[(j - 1) // 4]
            draw.line([(float(pts[p, 0]), float(pts[p, 1])), (float(pts[j, 0]), float(pts[j, 1]))], fill=c + (245,), width=lw)
        for j in range(21):
            x, y = float(pts[j, 0]), float(pts[j, 1])
            c = cols[0] if j == 0 else cols[(j - 1) // 4]
            rj = r_pt + 1 if j == 0 else r_pt
            draw.ellipse([x - rj, y - rj, x + rj, y + rj], fill=(255, 255, 255, 255), outline=c + (255,), width=1)
    return im


def render_mesh_overlay_pil(
    base_im: Image.Image,
    mesh_rec: FullMANOMeshReconstructor,
    g_R: np.ndarray,
    p_R: np.ndarray,
    betas: np.ndarray,
    t_wrist: np.ndarray,
    hand_prob: np.ndarray,
    cam_params: torch.Tensor,
    alpha_u8: int = 155,
    prob_thresh: float = 0.45,
) -> Image.Image:
    W0, H0 = base_im.size
    overlay = Image.new("RGBA", (W0, H0), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    light_dir = np.array([0.25, -0.35, -0.90], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    base_rgb = {
        0: np.array([45, 200, 245], dtype=np.float32),
        1: np.array([250, 120, 62], dtype=np.float32),
    }

    tris_all, cols_all, z_all = [], [], []
    for side in (0, 1):
        if float(hand_prob[side]) < prob_thresh:
            continue
        verts, faces = mesh_rec.pose_mesh(side, g_R[side], p_R[side], betas[side], t_wrist[side])
        uv_v = project_universal_camera(torch.from_numpy(verts).unsqueeze(0), cam_params.unsqueeze(0), (256, 256))[0].numpy()
        xy_px = np.stack([uv_v[:, 0] * (W0 - 1), uv_v[:, 1] * (H0 - 1)], axis=-1)

        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        z_m = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
        ok = (v0[:, 2] > 0.05) & (v1[:, 2] > 0.05) & (v2[:, 2] > 0.05)
        normals = np.cross(v1 - v0, v2 - v0)
        normals = normals / (np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8)
        diff = np.clip(np.abs(normals @ light_dir), 0.0, 1.0)
        shade = 0.30 + 0.70 * diff
        rgb = np.clip(base_rgb[side][None, :] * shade[ok, None], 0, 255).astype(np.int32)
        tris_all.append(xy_px[faces[ok]])
        cols_all.append(rgb)
        z_all.append(z_m[ok])

    if not tris_all:
        return base_im.copy()
    tris = np.concatenate(tris_all, axis=0)
    cols = np.concatenate(cols_all, axis=0)
    zs = np.concatenate(z_all, axis=0)
    for idx in np.argsort(-zs):
        p = tris[idx]
        c = cols[idx]
        draw.polygon(
            [(float(p[0, 0]), float(p[0, 1])), (float(p[1, 0]), float(p[1, 1])), (float(p[2, 0]), float(p[2, 1]))],
            fill=(int(c[0]), int(c[1]), int(c[2]), alpha_u8),
        )
    return Image.alpha_composite(base_im.convert("RGBA"), overlay).convert("RGB")


def render_static_conf_panel(
    rgb: np.ndarray,
    uv_grid: np.ndarray,
    conf_anc: np.ndarray,
    no_hand: np.ndarray,
    font: ImageFont.ImageFont,
    title: str,
) -> Image.Image:
    """Visualize the 8x8 learned D4RT static-point confidence overlaid on crowded multi-hand frames."""
    # Slightly darken RGB so green/red static-confidence markers pop clearly
    dark = (rgb.astype(np.float32) * 0.68).astype(np.uint8)
    im = Image.fromarray(dark, mode="RGB")
    draw = ImageDraw.Draw(im, "RGBA")
    H0, W0 = rgb.shape[:2]

    w_eff = conf_anc * no_hand
    for k in range(len(uv_grid)):
        x = float(uv_grid[k, 0] * (W0 - 1))
        y = float(uv_grid[k, 1] * (H0 - 1))
        w = float(w_eff[k])
        c = float(conf_anc[k])
        if w >= 0.50:
            r = int(4 + 5 * min(1.0, w))
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(34, 211, 130, 225), outline=(255, 255, 255, 230), width=1)
        elif w >= 0.25:
            r = 5
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(250, 204, 21, 210), outline=(255, 255, 255, 190), width=1)
        else:
            # Suppressed dynamic / coworker / hand / conveyor point -> crisp red X!
            r = 4
            col = (248, 81, 73, 235) if c < 0.35 else (168, 85, 247, 220)
            draw.line([(x - r, y - r), (x + r, y + r)], fill=col, width=2)
            draw.line([(x - r, y + r), (x + r, y - r)], fill=col, width=2)

    n_hi = int((w_eff >= 0.50).sum())
    n_lo = int((w_eff < 0.25).sum())
    draw_badge(im, f"{title} | Trusted:{n_hi}/64  Suppressed:{n_lo}/64", (8, 8), font)
    draw_badge(im, "Green=Static Anchor  Red X=Net Rejected Dynamic  Purp X=Hand Mask", (8, H0 - 24), font, (215, 225, 240))
    return im


def render_depth_panel(
    depth_map: np.ndarray,
    size_wh: tuple[int, int],
    s_metric: float,
    z_l: float,
    z_r: float,
    font: ImageFont.ImageFont,
    dmin: float = 0.20,
    dmax: float = 2.00,
) -> Image.Image:
    W, H = size_wh
    norm = 1.0 - np.clip((depth_map - dmin) / max(dmax - dmin, 1e-4), 0.0, 1.0)
    rgb = turbo_colormap(norm)
    im = Image.fromarray(rgb, mode="RGB").resize((W, H), Image.BILINEAR)
    bar_w, bar_h = 14, H - 36
    bar_t = np.linspace(1.0, 0.0, bar_h)[:, None]
    bar_rgb = np.repeat(turbo_colormap(bar_t), bar_w, axis=1)
    im.paste(Image.fromarray(bar_rgb, mode="RGB"), (W - bar_w - 8, 18))
    draw = ImageDraw.Draw(im, "RGBA")
    draw.rectangle([W - bar_w - 8, 18, W - 8, 18 + bar_h], outline=(255, 255, 255, 220), width=1)
    draw_badge(im, f"{dmin:.1f}m", (W - 44, 4), font, (255, 220, 150))
    draw_badge(im, f"{dmax:.1f}m", (W - 44, H - 20), font, (170, 200, 255))
    draw_badge(im, f"Metric Depth (s={s_metric:.2f}) | L:{z_l:.2f}m R:{z_r:.2f}m Med:{np.median(depth_map):.2f}m", (8, 8), font)
    return im


def render_3d_world_oblique(
    pts_w: np.ndarray,
    rgb_p: np.ndarray,
    T_all: np.ndarray,
    j_world: np.ndarray,
    hp: np.ndarray,
    promoted_frames: list[int],
    t_show: int,
    size_wh: tuple[int, int],
    font: ImageFont.ImageFont,
    center_override: np.ndarray,
    traj_color: tuple[int, int, int, int],
    title: str,
    elev_deg: float = 26.0,
    azim_deg: float = -32.0,
    r_cam: float = 2.05,
    t_traj_end: int | None = None,
) -> Image.Image:
    W, H = size_wh
    im = Image.new("RGB", (W, H), (15, 19, 28))
    draw = ImageDraw.Draw(im, "RGBA")

    cam_xyz = T_all[:, :3, 3]
    n_draw = len(cam_xyz) if t_traj_end is None else min(len(cam_xyz), t_traj_end + 1)
    center = center_override.astype(np.float32)

    def to_plot(P: np.ndarray) -> np.ndarray:
        Q = P - center[None, :]
        return np.stack([Q[:, 0], -Q[:, 1], Q[:, 2]], axis=-1)

    az, el = math.radians(azim_deg), math.radians(elev_deg)
    eye = np.array(
        [r_cam * math.cos(el) * math.sin(az), r_cam * math.sin(el), -r_cam * math.cos(el) * math.cos(az)],
        dtype=np.float32,
    )
    fwd = -eye / (np.linalg.norm(eye) + 1e-8)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    right /= np.linalg.norm(right) + 1e-8
    up = np.cross(right, fwd)
    f_px = float(min(W, H)) * 1.15

    def proj(P_cv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Q = to_plot(P_cv)
        rel = Q - eye[None, :]
        xc, yc, zc = rel @ right, -(rel @ up), rel @ fwd
        ok = zc > 0.15
        zs = np.maximum(zc, 0.15)
        return np.stack([f_px * (xc / zs) + W * 0.5, f_px * (yc / zs) + H * 0.5], axis=-1), ok, zc

    # 0.25m floor grid
    grid_y = float(center[1] + 0.55)
    for g in np.linspace(-1.0, 1.0, 9):
        a = np.array([[center[0] + g, grid_y, center[2] - 1.0], [center[0] + g, grid_y, center[2] + 1.0]], dtype=np.float32)
        b = np.array([[center[0] - 1.0, grid_y, center[2] + g], [center[0] + 1.0, grid_y, center[2] + g]], dtype=np.float32)
        for seg in (a, b):
            uv, ok, _ = proj(seg)
            if ok.all():
                draw.line([(float(uv[0, 0]), float(uv[0, 1])), (float(uv[1, 0]), float(uv[1, 1]))], fill=(45, 56, 76, 150), width=1)

    if len(pts_w) > 0:
        uv_p, ok_p, z_p = proj(pts_w)
        idx_ok = np.where(ok_p & (uv_p[:, 0] >= 1) & (uv_p[:, 0] < W - 1) & (uv_p[:, 1] >= 1) & (uv_p[:, 1] < H - 1))[0]
        if len(idx_ok) > 0:
            order = idx_ok[np.argsort(-z_p[idx_ok])]
            arr_im = np.asarray(im).copy()
            us = uv_p[order, 0].astype(np.int32)
            vs = uv_p[order, 1].astype(np.int32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    arr_im[vs + dy, us + dx] = (0.35 * arr_im[vs + dy, us + dx] + 0.65 * rgb_p[order]).astype(np.uint8)
            im = Image.fromarray(arr_im, mode="RGB")
            draw = ImageDraw.Draw(im, "RGBA")

    uv_cam, ok_cam, _ = proj(cam_xyz[:n_draw])
    for t in range(n_draw - 1):
        if ok_cam[t] and ok_cam[t + 1]:
            draw.line([(float(uv_cam[t, 0]), float(uv_cam[t, 1])), (float(uv_cam[t + 1, 0]), float(uv_cam[t + 1, 1]))], fill=traj_color, width=2)

    def draw_frustum(T_wc: np.ndarray, sc: float, col: tuple[int, int, int, int], lw: int) -> None:
        w, h, z = sc * 1.15, sc * 0.65, sc * 1.2
        fc = np.array([[0, 0, 0], [-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]], dtype=np.float32)
        fw = (fc @ T_wc[:3, :3].T) + T_wc[:3, 3][None, :]
        uv_f, ok_f, _ = proj(fw)
        for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
            if ok_f[a] and ok_f[b]:
                draw.line([(float(uv_f[a, 0]), float(uv_f[a, 1])), (float(uv_f[b, 0]), float(uv_f[b, 1]))], fill=col, width=lw)

    for tf in range(0, n_draw, 60):
        draw_frustum(T_all[tf], 0.06, traj_color[:3] + (175,), 1)
    for af in promoted_frames:
        if af < n_draw:
            draw_frustum(T_all[af], 0.085, (52, 211, 153, 255), 2)
    draw_frustum(T_all[t_show], 0.095, (255, 255, 255, 255), 2)

    for side in (0, 1):
        if hp[t_show, side] > 0.45:
            uv_j, ok_j, _ = proj(j_world[t_show, side])
            fcols = FINGER_RGB_L if side == 0 else FINGER_RGB_R
            for j in range(1, 21):
                p = OPENPOSE21_PARENTS[j]
                if ok_j[p] and ok_j[j]:
                    c = fcols[(j - 1) // 4]
                    draw.line([(float(uv_j[p, 0]), float(uv_j[p, 1])), (float(uv_j[j, 0]), float(uv_j[j, 1]))], fill=c + (255,), width=3)

    draw_badge(im, title, (8, 8), font, traj_color[:3])
    return im


def render_topdown_and_drift_panel(
    T_no: np.ndarray,
    T_ours: np.ndarray,
    promoted: list[int],
    st_no: dict[str, Any],
    st_ours: dict[str, Any],
    size_wh: tuple[int, int],
    font: ImageFont.ImageFont,
) -> Image.Image:
    """Split panel: top 58% = Shared-Scale Top-Down X-Z Trajectory Overlay; bottom 42% = 600f Drift Curve."""
    W, H = size_wh
    im = Image.new("RGB", (W, H), (15, 19, 28))
    draw = ImageDraw.Draw(im, "RGBA")

    h_top = int(H * 0.58)
    p_no = T_no[:, :3, 3]
    p_ours = T_ours[:, :3, 3]
    all_xz = np.concatenate([p_no[:, [0, 2]], p_ours[:, [0, 2]]], axis=0)
    xmin, xmax = float(all_xz[:, 0].min()), float(all_xz[:, 0].max())
    zmin, zmax = float(all_xz[:, 1].min()), float(all_xz[:, 1].max())
    cx, cz = 0.5 * (xmin + xmax), 0.5 * (zmin + zmax)
    span = max(0.80, max(xmax - xmin, zmax - zmin) * 1.28)

    pad_t, pad_l, pad_r = 28, 14, 14
    pw, ph = W - pad_l - pad_r, h_top - pad_t - 10
    scale = min(pw, ph) / span

    def map_xz(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = pad_l + pw * 0.5 + (x - cx) * scale
        v = pad_t + ph * 0.5 - (z - cz) * scale
        return u, v

    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(55, 68, 90, 255), width=1)
    # 0.25m or 0.5m metric grid lines
    step_g = 0.25 if span <= 1.8 else 0.50
    for g in np.arange(math.floor((cx - span) / step_g) * step_g, cx + span, step_g):
        u0, _ = map_xz(np.array([g]), np.array([cz]))
        if pad_l < float(u0[0]) < pad_l + pw:
            draw.line([(float(u0[0]), pad_t), (float(u0[0]), pad_t + ph)], fill=(38, 48, 66, 160), width=1)
    for g in np.arange(math.floor((cz - span) / step_g) * step_g, cz + span, step_g):
        _, v0 = map_xz(np.array([cx]), np.array([g]))
        if pad_t < float(v0[0]) < pad_t + ph:
            draw.line([(pad_l, float(v0[0])), (pad_l + pw, float(v0[0]))], fill=(38, 48, 66, 160), width=1)

    # Origin star
    u0, v0 = map_xz(np.array([0.0]), np.array([0.0]))
    draw.ellipse([float(u0[0]) - 5, float(v0[0]) - 5, float(u0[0]) + 5, float(v0[0]) + 5], fill=(255, 255, 255, 255))

    # No-Anchor (RED) & Ours (CYAN) trajectories
    un, vn = map_xz(p_no[:, 0], p_no[:, 2])
    uo, vo = map_xz(p_ours[:, 0], p_ours[:, 2])
    for t in range(len(p_no) - 1):
        draw.line([(float(un[t]), float(vn[t])), (float(un[t + 1]), float(vn[t + 1]))], fill=(248, 81, 73, 225), width=2)
    for t in range(len(p_ours) - 1):
        draw.line([(float(uo[t]), float(vo[t])), (float(uo[t + 1]), float(vo[t + 1]))], fill=(34, 211, 238, 245), width=2)
    for af in promoted:
        x, y = float(uo[af]), float(vo[af])
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(52, 211, 153, 255), outline=(255, 255, 255, 255), width=1)

    draw_badge(im, f"Top-Down ({step_g:.2f}m grid) | RED:No-Anc  CYAN:Ours", (8, 5), font)

    # Bottom 42%: 600-frame Displacement from Origin ||t(t) - t(0)|| (m)
    y_top2 = h_top + 14
    y_bot2 = H - 20
    x_l2, x_r2 = 40, W - 14
    pw2, ph2 = x_r2 - x_l2, y_bot2 - y_top2
    draw.rectangle([x_l2, y_top2, x_r2, y_bot2], outline=(55, 68, 90, 255), width=1)

    d_no = np.linalg.norm(p_no - p_no[0:1], axis=-1)
    d_ours = np.linalg.norm(p_ours - p_ours[0:1], axis=-1)
    ymax = max(0.5, float(max(d_no.max(), d_ours.max())) * 1.15)
    for frac in (0.0, 0.5, 1.0):
        yy = y_bot2 - int(frac * ph2)
        draw.line([(x_l2, yy), (x_r2, yy)], fill=(40, 50, 68, 150), width=1)
        draw.text((4, yy - 6), f"{ymax * frac:.2f}m", fill=(160, 175, 195), font=font)

    N = len(d_no)
    pts_no = [(x_l2 + int((t / max(1, N - 1)) * pw2), y_bot2 - int(np.clip(d_no[t] / ymax, 0, 1) * ph2)) for t in range(N)]
    pts_ours = [(x_l2 + int((t / max(1, N - 1)) * pw2), y_bot2 - int(np.clip(d_ours[t] / ymax, 0, 1) * ph2)) for t in range(N)]
    draw.line(pts_no, fill=(248, 81, 73, 235), width=2)
    draw.line(pts_ours, fill=(34, 211, 238, 255), width=2)
    draw.text(
        (x_l2, H - 17),
        f"||t-t0|| 0->600f | Revisit Drift: NoAnc {st_no['revisit_drift_med_mm']:.0f}mm -> Ours {st_ours['revisit_drift_med_mm']:.0f}mm",
        fill=(220, 230, 245),
        font=font,
    )
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp4", type=Path, default=Path("/global/scratch/users/ghr/zqy/dataset/buildai_sample/readme_sample.mp4"))
    ap.add_argument("--ckpt", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt"))
    ap.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/viz_buildai_multiperson"))
    ap.add_argument("--final-soma4d", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = int(payload.get("step", 0))
    is_final = bool(args.final_soma4d or payload.get("cfg", {}).get("hard_solve_ik", False))
    cfg = (
        HandD4RTUCPEConfig.final_soma4d(mano_dir=args.mano_dir, use_grad_ckpt=False)
        if is_final
        else HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=False)
    )
    model = HandD4RTMaster(cfg, num_anchor_tubelets=6)
    load_soma4d_state_dict(model, payload["ema"], strict=True)
    model = model.to(device).eval()
    if device.type == "cuda":
        model.d4rt.encoder.to(torch.bfloat16)
        model.d4rt.decoder.to(torch.bfloat16)
    print(f"[MultiPerson-BuildAI] Loaded EMA step={step} from {args.ckpt}", flush=True)

    clips = extract_buildai_mosaic_clips(args.mp4, MULTIPERSON_SPECS)
    mesh_rec = FullMANOMeshReconstructor(args.mano_dir)
    font_sm = load_font(12)
    font_md = load_font(14)
    font_lg = load_font(18)

    # Pre-build dense depth query grid (80x45 = 3600 pts) & 8x8 static grid on GPU
    DW, DH = 80, 45
    gy_d, gx_d = torch.meshgrid(
        (torch.arange(DH, device=device, dtype=torch.float32) + 0.5) / float(DH),
        (torch.arange(DW, device=device, dtype=torch.float32) + 0.5) / float(DW),
        indexing="ij",
    )
    u_dense = gx_d.reshape(1, -1)
    v_dense = gy_d.reshape(1, -1)
    ix_d = np.clip((gx_d.cpu().numpy() * 255.0).round().astype(int), 0, 255)
    iy_d = np.clip((gy_d.cpu().numpy() * 255.0).round().astype(int), 0, 255)

    G = model.cfg.static_grid_size
    gy_s, gx_s = torch.meshgrid(
        (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G),
        (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G),
        indexing="ij",
    )
    u_stat = gx_s.reshape(1, -1)
    v_stat = gy_s.reshape(1, -1)
    uv_stat_np = torch.stack([u_stat[0], v_stat[0]], dim=-1).cpu().numpy()

    all_data: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {"step": step, "ckpt": str(args.ckpt), "clips": {}}

    for name, _, _, _, _, _, desc in MULTIPERSON_SPECS:
        c = clips[name]
        vid_256 = c["vid_256"]
        native_rgb = c["native_rgb"]
        aspect = c["aspect"]
        N = c["num_frames"]
        peak_t = c["peak_t"]

        revisit_pairs, mean_ncc = find_visual_revisit_pairs(native_rgb, min_gap=150, top_k=20)
        kf_set = set(range(0, N, 50))
        kf_set.add(peak_t)

        kf_cam_pcds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        peak_depth_map: list[np.ndarray] = []
        peak_conf_anc: list[np.ndarray] = []
        peak_no_hand: list[np.ndarray] = []
        cb_overhead = [0.0]

        def on_frame_cb(
            g_frame: int,
            f_slot: int,
            slot_video: torch.Tensor,
            kv_engine: Any,
            T_w_cur: torch.Tensor,
            s_metric: torch.Tensor,
            cam_params: torch.Tensor,
            hand_prob: torch.Tensor,
            mano_uv: torch.Tensor,
        ) -> None:
            if g_frame not in kf_set:
                return
            t_cb0 = time.perf_counter()
            s_val = float(s_metric.item())
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                # 1. Dense 80x45 camera-space metric point cloud & depth from live KV cache!
                t_q = torch.full((1, DW * DH), int(f_slot), device=device, dtype=torch.long)
                q_tok = model.d4rt.query_embedder(slot_video, u_dense, v_dense, t_q, t_q, t_q)
                xyz_chunks, conf_chunks = [], []
                for k0 in range(0, q_tok.shape[1], 1024):
                    dec = kv_engine.decode_queries(q_tok[:, k0 : k0 + 1024])
                    xyz_chunks.append(model.d4rt.heads.xyz_head(dec).float())
                    conf_chunks.append(torch.sigmoid(model.d4rt.heads.confidence_head(dec).squeeze(-1).float()))
                pts_c = (torch.cat(xyz_chunks, dim=1)[0] * s_val).cpu().numpy()
                c_d = torch.cat(conf_chunks, dim=1)[0].cpu().numpy()

                img_f = vid_256[g_frame].permute(1, 2, 0).numpy()
                rgb_p = (img_f[iy_d, ix_d].reshape(-1, 3) * 255.0).clip(0, 255).astype(np.uint8)

                # Mask out pixels close to predicted wearer hands so fused static map stays clean
                hp_np = hand_prob.detach().cpu().numpy()
                muv_np = mano_uv.detach().cpu().numpy()  # [2, 21, 2]
                grid_uv = np.stack([gx_d.cpu().numpy().reshape(-1), gy_d.cpu().numpy().reshape(-1)], axis=-1)
                hand_far = np.ones((DW * DH,), dtype=bool)
                for sd in (0, 1):
                    if hp_np[sd] > 0.45:
                        d2 = ((grid_uv[:, None, :] - muv_np[sd][None, :, :]) ** 2).sum(axis=-1).min(axis=-1)
                        hand_far &= (d2 > 0.055 ** 2)

                ok_p = (pts_c[:, 2] > 0.18) & (pts_c[:, 2] < 2.60) & (c_d > 0.30) & hand_far
                kf_cam_pcds[g_frame] = (pts_c[ok_p].astype(np.float32), rgb_p[ok_p])

                if g_frame == peak_t:
                    peak_depth_map.append(pts_c[:, 2].reshape(DH, DW))
                    # 2. Exact 8x8 static confidence against Anchor 0 (`t_cam = 0`)!
                    t_qs = torch.full((1, G * G), int(f_slot), device=device, dtype=torch.long)
                    t_c0 = torch.zeros_like(t_qs)
                    q_st = model.d4rt.query_embedder(slot_video, u_stat, v_stat, t_qs, t_qs, t_c0)
                    dec_st = kv_engine.decode_queries(q_st)
                    c_anc = torch.sigmoid(model.d4rt.heads.confidence_head(dec_st)[0].squeeze(-1).float()).cpu().numpy()
                    peak_conf_anc.append(c_anc)
                    # Hand exclusion mask on 8x8 grid
                    nh = np.ones((G * G,), dtype=np.float32)
                    for sd in (0, 1):
                        if hp_np[sd] > 0.45:
                            d2s = ((uv_stat_np[:, None, :] - muv_np[sd][None, :, :]) ** 2).sum(axis=-1)
                            nh = np.minimum(nh, 1.0 - np.exp(-d2s / (2.0 * 0.06 ** 2)).max(axis=-1) * float(hp_np[sd]))
                    peak_no_hand.append(np.clip(nh, 0.0, 1.0))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            cb_overhead[0] += time.perf_counter() - t_cb0

        # Run 1: Ours (Static-Anchor, K_a=6)
        runner_ours = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=True, device=device)
        res_ours = runner_ours.run_sequence(vid_256, aspect_ratio=aspect, return_extra=True, on_frame_callback=on_frame_cb)
        pure_sec = max(res_ours["elapsed_sec"] - cb_overhead[0], 1e-4)
        res_ours["fps"] = float(N) / pure_sec

        # Run 2: No Anchor (Live-Only Odometry)
        runner_no = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=False, device=device)
        res_no = runner_no.run_sequence(vid_256, aspect_ratio=aspect, return_extra=True)

        st_ours = compute_drift_stats(res_ours, revisit_pairs)
        st_no = compute_drift_stats(res_no, revisit_pairs)

        print(
            f"[{name:24s}] Ours({st_ours['fps']:4.1f}FPS) vs NoAnc | "
            f"MaxDisp: {st_no['max_disp_m']:.2f}m -> {st_ours['max_disp_m']:.2f}m | "
            f"Revisit({len(revisit_pairs)}p,NCC={mean_ncc:.2f}): {st_no['revisit_drift_med_mm']:.0f}mm/{st_no['revisit_rot_med_deg']:.1f}deg -> "
            f"{st_ours['revisit_drift_med_mm']:.0f}mm/{st_ours['revisit_rot_med_deg']:.1f}deg | "
            f"Anc={st_ours['anchors']} Reapp={st_ours['reapp_pct']:.0f}% | "
            f"HandJump>10cm={st_ours['wrist_jump_gt10cm']} Unity={st_ours['unity_2d_px']:.1f}px",
            flush=True,
        )

        # Fuse 12 keyframes into BOTH 3D world point clouds using each method's own camera trajectory
        kf_sorted = sorted(k for k in kf_cam_pcds.keys() if k % 50 == 0)
        T_ours_np = res_ours["T_w_cam"].numpy()
        T_no_np = res_no["T_w_cam"].numpy()

        pts_w_ours, rgb_w_ours = [], []
        pts_w_no, rgb_w_no = [], []
        for tk in kf_sorted:
            pc, col = kf_cam_pcds[tk]
            # Subsample lightly so 12 keyframes = ~25k crisp points
            pc_s, col_s = pc[::2], col[::2]
            To, Tn = T_ours_np[tk], T_no_np[tk]
            pts_w_ours.append((pc_s @ To[:3, :3].T) + To[:3, 3][None, :])
            rgb_w_ours.append(col_s)
            pts_w_no.append((pc_s @ Tn[:3, :3].T) + Tn[:3, 3][None, :])
            rgb_w_no.append(col_s)

        all_data[name] = {
            "desc": desc,
            "native_rgb": native_rgb,
            "peak_t": peak_t,
            "res_ours": res_ours,
            "res_no": res_no,
            "st_ours": st_ours,
            "st_no": st_no,
            "mean_ncc": round(mean_ncc, 3),
            "pts_w_ours": np.concatenate(pts_w_ours, axis=0),
            "rgb_w_ours": np.concatenate(rgb_w_ours, axis=0),
            "pts_w_no": np.concatenate(pts_w_no, axis=0),
            "rgb_w_no": np.concatenate(rgb_w_no, axis=0),
            "peak_depth": peak_depth_map[0],
            "peak_conf_anc": peak_conf_anc[0],
            "peak_no_hand": peak_no_hand[0],
        }
        summary["clips"][name] = {
            "desc": desc,
            "revisit_mean_ncc": round(mean_ncc, 3),
            "revisit_pairs_n": len(revisit_pairs),
            "ours_static_anchor": st_ours,
            "no_anchor": st_no,
        }

    (args.out_dir / "multiperson_stats.json").write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # SHEET 1: 6 Multi-Person Clips x 8 Frames across 600f (20s) Timeline
    # =========================================================================
    sample_ts = [20, 100, 180, 260, 340, 420, 500, 580]
    tw, th = 320, 180
    left_w, head_h, gap = 205, 58, 6
    names = [sp[0] for sp in MULTIPERSON_SPECS]
    canvas1 = Image.new("RGB", (left_w + len(sample_ts) * (tw + gap) + gap, head_h + len(names) * (th + gap) + gap), (14, 17, 24))
    d1 = ImageDraw.Draw(canvas1)
    d1.text(
        (16, 10),
        f"HandD4RTMaster (Step {step} EMA) — 600-Frame (20s) Blind Streaming on Multi-Person / Multi-Hand BuildAI Scenes",
        fill=(255, 255, 255),
        font=font_lg,
    )
    d1.text(
        (16, 35),
        "Cyan=Wearer Left, Orange=Wearer Right (3D MANO Mesh + Skeleton) | Testing Ego-Hand Lock vs Coworkers' Hands across Full 20s",
        fill=(185, 205, 225),
        font=font_md,
    )
    for r, name in enumerate(names):
        d = all_data[name]
        res = d["res_ours"]
        st = d["st_ours"]
        rgb_all = d["native_rgb"]
        uv_m = res["mano_uv"].numpy()
        hp = res["hand_prob"].numpy()
        g_R = res["mano_g_R"].numpy()
        p_R = res["mano_p_R"].numpy()
        betas = res["mano_betas"].numpy()
        t_w = res["mano_t_wrist"].numpy()
        cp = res["cam_params"]

        y0 = head_h + r * (th + gap)
        d1.text((10, y0 + 10), f"{name}", fill=(255, 255, 255), font=font_md)
        d1.text((10, y0 + 30), f"{d['desc']}", fill=(165, 185, 210), font=font_sm)
        d1.text((10, y0 + 52), f"{st['fps']:.1f} FPS | s={st['s_metric_late']:.2f} ({st['s_drift_pct']:.1f}%)", fill=(110, 231, 183), font=font_sm)
        d1.text((10, y0 + 72), f"Unity: {st['unity_2d_px']:.1f}px | Anc: {st['anchors']}", fill=(253, 224, 71), font=font_sm)
        d1.text((10, y0 + 92), f"Wrist P95: {st['wrist_step_p95_mm']:.0f}mm/f", fill=(125, 211, 252), font=font_sm)
        d1.text((10, y0 + 112), f"Jumps >10cm: {st['wrist_jump_gt10cm']}/600", fill=(251, 146, 60) if st["wrist_jump_gt10cm"] > 10 else (110, 231, 183), font=font_sm)
        d1.text((10, y0 + 132), f"Revisit: {st['revisit_drift_med_mm']:.0f}mm (NoAnc {d['st_no']['revisit_drift_med_mm']:.0f})", fill=(220, 230, 245), font=font_sm)

        for ci, t in enumerate(sample_ts):
            im_t = render_mesh_overlay_pil(Image.fromarray(rgb_all[t]), mesh_rec, g_R[t], p_R[t], betas[t], t_w[t], hp[t], cp, alpha_u8=140)
            im_t = render_skeleton_pil(np.asarray(im_t), uv_m[t], None, hp[t], lw=2, r_pt=2)
            im_t = im_t.resize((tw, th), Image.BILINEAR)
            draw_badge(im_t, f"t={t:03d} ({t/30.0:.1f}s) L:{hp[t,0]:.2f} R:{hp[t,1]:.2f}", (5, 5), font_sm)
            canvas1.paste(im_t, (left_w + ci * (tw + gap), y0))

    p1 = args.out_dir / "mp_1_2d_multihand_grid.png"
    canvas1.save(p1, optimize=True)
    print(f"[Saved] {p1}", flush=True)

    # =========================================================================
    # SHEET 2: Static-Point Dynamic Rejection Diagnostic on Peak Crowded Frames
    # =========================================================================
    cw, ch = 448, 252
    head2_h, gap2 = 66, 10
    canvas2 = Image.new("RGB", (4 * (cw + gap2) + gap2, head2_h + len(names) * (ch + gap2) + gap2), (14, 17, 24))
    d2 = ImageDraw.Draw(canvas2)
    d2.text(
        (16, 10),
        f"Dynamic Coworker / Moving Conveyor Rejection & Metric Depth on Crowded Multi-Hand Frames (Step {step} EMA)",
        fill=(255, 255, 255),
        font=font_lg,
    )
    for ci, ct in enumerate([
        "1. Crowded Multi-Hand Frame + Ego MANO Overlay",
        "2. Learned 8x8 Static-Anchor Weight (Green=Keep, Red X=Reject)",
        "3. Tight Auto-Zoom on Ego Hands (Check Coworker Confusion)",
        "4. Unified Metric Depth Map (Turbo, 0.2m - 2.0m)",
    ]):
        d2.text((gap2 + ci * (cw + gap2) + 8, 40), ct, fill=(185, 210, 240), font=font_md)

    for r, name in enumerate(names):
        d = all_data[name]
        t_pk = d["peak_t"]
        res = d["res_ours"]
        rgb_pk = d["native_rgb"][t_pk]
        hp_pk = res["hand_prob"][t_pk].numpy()
        uv_m = res["mano_uv"][t_pk].numpy()
        uv_q = res["query_uv"][t_pk].numpy()
        g_R = res["mano_g_R"][t_pk].numpy()
        p_R = res["mano_p_R"][t_pk].numpy()
        betas = res["mano_betas"][t_pk].numpy()
        t_w = res["mano_t_wrist"][t_pk].numpy()
        cp = res["cam_params"]
        y0 = head2_h + r * (ch + gap2)

        im0 = render_mesh_overlay_pil(Image.fromarray(rgb_pk), mesh_rec, g_R, p_R, betas, t_w, hp_pk, cp, alpha_u8=145)
        im0 = render_skeleton_pil(np.asarray(im0), uv_m, uv_q, hp_pk, lw=2, r_pt=3)
        draw_badge(im0, f"{name} t={t_pk} ({d['desc']})", (8, 8), font_sm)
        canvas2.paste(im0, (gap2 + 0 * (cw + gap2), y0))

        im1 = render_static_conf_panel(rgb_pk, uv_stat_np, d["peak_conf_anc"], d["peak_no_hand"], font_sm, f"t={t_pk}->Anc0")
        canvas2.paste(im1, (gap2 + 1 * (cw + gap2), y0))

        # Tight zoom
        H0, W0 = rgb_pk.shape[:2]
        vis_pts = [np.stack([uv_m[s, :, 0] * (W0 - 1), uv_m[s, :, 1] * (H0 - 1)], axis=-1) for s in (0, 1) if hp_pk[s] > 0.45]
        if vis_pts:
            vp = np.concatenate(vis_pts, axis=0)
            cx_b, cy_b = float(np.median(vp[:, 0])), float(np.median(vp[:, 1]))
            bh = min(float(H0), max(110.0, max(float(vp[:, 1].max() - vp[:, 1].min()) * 1.65, float(vp[:, 0].max() - vp[:, 0].min()) * 1.45 * (H0 / W0))))
            bw = min(float(W0), bh * (float(W0) / float(H0)))
            x0 = max(0.0, min(cx_b - bw * 0.5, W0 - bw))
            yy0 = max(0.0, min(cy_b - bh * 0.5, H0 - bh))
            im2 = im0.crop((int(x0), int(yy0), int(x0 + bw), int(yy0 + bh))).resize((cw, ch), Image.BICUBIC)
        else:
            im2 = im0.copy()
        draw_badge(im2, f"Zoom | Unity={d['st_ours']['unity_2d_px']:.1f}px  Jumps>10cm={d['st_ours']['wrist_jump_gt10cm']}", (8, 8), font_sm)
        canvas2.paste(im2, (gap2 + 2 * (cw + gap2), y0))

        zl = float(res["mano_xyz_cam"][t_pk, 0, 0, 2].item())
        zr = float(res["mano_xyz_cam"][t_pk, 1, 0, 2].item())
        im3 = render_depth_panel(d["peak_depth"], (cw, ch), float(res["s_metric"]), zl, zr, font_sm)
        canvas2.paste(im3, (gap2 + 3 * (cw + gap2), y0))

    p2 = args.out_dir / "mp_2_static_conf_rejection.png"
    canvas2.save(p2, optimize=True)
    print(f"[Saved] {p2}", flush=True)

    # =========================================================================
    # SHEET 3: 600-Frame (20s) 3D World Drift Showdown (No Anchor vs Ours Static-Anchor)
    # =========================================================================
    w3, h3 = 448, 300
    head3_h, gap3 = 66, 10
    canvas3 = Image.new("RGB", (4 * (w3 + gap3) + gap3, head3_h + len(names) * (h3 + gap3) + gap3), (12, 15, 22))
    d3 = ImageDraw.Draw(canvas3)
    d3.text(
        (16, 10),
        f"600-Frame (20s) BuildAI Multi-Person Drift Showdown: No Anchor (RED) vs Ours Static-Anchor K_a=6 (CYAN) — Step {step} EMA",
        fill=(255, 255, 255),
        font=font_lg,
    )
    for ci, ct in enumerate([
        "1. Scene Keyframe & Quantitative Drift Scorecard",
        "2. 12-Keyframe Fused 3D Map — No Anchor (Live-Only, RED)",
        "3. 12-Keyframe Fused 3D Map — Ours Static-Anchor (CYAN+GRN)",
        "4. Shared-Scale Top-Down Overlay & 600f Drift Curve",
    ]):
        d3.text((gap3 + ci * (w3 + gap3) + 8, 40), ct, fill=(185, 210, 240), font=font_md)

    for r, name in enumerate(names):
        d = all_data[name]
        res_o, res_n = d["res_ours"], d["res_no"]
        sto, stn = d["st_ours"], d["st_no"]
        t_pk = d["peak_t"]
        T_o = res_o["T_w_cam"].numpy()
        T_n = res_n["T_w_cam"].numpy()
        y0 = head3_h + r * (h3 + gap3)

        # Shared 3D scene center locked to Ours workspace so drift in No-Anchor is apples-to-apples visible!
        center_shared = np.median(T_o[:, :3, 3], axis=0) + np.array([0.0, 0.08, 0.45], dtype=np.float32)

        # Col 0: Keyframe + Scorecard
        card = Image.new("RGB", (w3, h3), (16, 20, 30))
        im_kf = render_mesh_overlay_pil(
            Image.fromarray(d["native_rgb"][t_pk]), mesh_rec,
            res_o["mano_g_R"][t_pk].numpy(), res_o["mano_p_R"][t_pk].numpy(),
            res_o["mano_betas"][t_pk].numpy(), res_o["mano_t_wrist"][t_pk].numpy(),
            res_o["hand_prob"][t_pk].numpy(), res_o["cam_params"], alpha_u8=145,
        )
        im_kf = render_skeleton_pil(np.asarray(im_kf), res_o["mano_uv"][t_pk].numpy(), None, res_o["hand_prob"][t_pk].numpy(), lw=2, r_pt=2)
        im_kf = im_kf.resize((w3, 198), Image.BILINEAR)
        card.paste(im_kf, (0, 0))
        draw_badge(card, f"{name} (600f = 20s) | {d['desc']}", (6, 6), font_sm)
        dc = ImageDraw.Draw(card)
        dc.text((10, 205), f"Revisit Drift (NCC={d['mean_ncc']:.2f}):  NoAnc {stn['revisit_drift_med_mm']:.0f}mm/{stn['revisit_rot_med_deg']:.1f}deg  ->  Ours {sto['revisit_drift_med_mm']:.0f}mm/{sto['revisit_rot_med_deg']:.1f}deg", fill=(253, 224, 71), font=font_sm)
        dc.text((10, 226), f"Max Disp ||t-t0||:  NoAnc {stn['max_disp_m']:.2f}m (End {stn['end_disp_m']:.2f}m)  ->  Ours {sto['max_disp_m']:.2f}m (End {sto['end_disp_m']:.2f}m)", fill=(125, 211, 252), font=font_sm)
        dc.text((10, 247), f"Cam Jump P95/Max: NoAnc {stn['step_p95_mm']:.0f}/{stn['step_max_mm']:.0f}mm  |  Ours {sto['step_p95_mm']:.0f}/{sto['step_max_mm']:.0f}mm | Anc={sto['anchors']} ({sto['reapp_pct']:.0f}%)", fill=(200, 215, 230), font=font_sm)
        dc.text((10, 268), f"Scale s={sto['s_metric_late']:.2f} (drift {sto['s_drift_pct']:.1f}%) | fx={sto['fx_256']:.0f} a={sto['alpha']:.2f} | HandJump>10cm={sto['wrist_jump_gt10cm']}", fill=(110, 231, 183), font=font_sm)
        canvas3.paste(card, (gap3 + 0 * (w3 + gap3), y0))

        # Col 1: No Anchor 3D
        im_n3 = render_3d_world_oblique(
            d["pts_w_no"], d["rgb_w_no"], T_n, res_n["mano_xyz_world"].numpy(), res_n["hand_prob"].numpy(),
            [], t_pk, (w3, h3), font_sm, center_shared, (248, 81, 73, 245),
            f"NO ANCHOR | MaxDisp={stn['max_disp_m']:.2f}m | Revisit={stn['revisit_drift_med_mm']:.0f}mm",
        )
        canvas3.paste(im_n3, (gap3 + 1 * (w3 + gap3), y0))

        # Col 2: Ours Static-Anchor 3D
        im_o3 = render_3d_world_oblique(
            d["pts_w_ours"], d["rgb_w_ours"], T_o, res_o["mano_xyz_world"].numpy(), res_o["hand_prob"].numpy(),
            res_o["promoted_frames"], t_pk, (w3, h3), font_sm, center_shared, (34, 211, 238, 250),
            f"OURS STATIC-ANCHOR (Anc={sto['anchors']}) | MaxDisp={sto['max_disp_m']:.2f}m | Revisit={sto['revisit_drift_med_mm']:.0f}mm",
        )
        canvas3.paste(im_o3, (gap3 + 2 * (w3 + gap3), y0))

        # Col 3: Top-Down + 600f Drift Curve
        im_td = render_topdown_and_drift_panel(T_n, T_o, res_o["promoted_frames"], stn, sto, (w3, h3), font_sm)
        canvas3.paste(im_td, (gap3 + 3 * (w3 + gap3), y0))

    p3 = args.out_dir / "mp_3_drift_showdown_3d.png"
    canvas3.save(p3, optimize=True)
    print(f"[Saved] {p3}", flush=True)

    # =========================================================================
    # BONUS: 3 Side-by-Side 3-Panel Animated Videos [RGB+MANO | No Anchor 3D | Ours 3D]
    # =========================================================================
    ffmpeg_bin = shutil.which("ffmpeg")
    for name in VIDEO_CLIPS:
        if name not in all_data:
            continue
        d = all_data[name]
        res_o, res_n = d["res_ours"], d["res_no"]
        sto, stn = d["st_ours"], d["st_no"]
        rgb_all = d["native_rgb"]
        T_o = res_o["T_w_cam"].numpy()
        T_n = res_n["T_w_cam"].numpy()
        jw_o = res_o["mano_xyz_world"].numpy()
        jw_n = res_n["mano_xyz_world"].numpy()
        hp_o = res_o["hand_prob"].numpy()
        hp_n = res_n["hand_prob"].numpy()
        uv_o = res_o["mano_uv"].numpy()
        g_R_o = res_o["mano_g_R"].numpy()
        p_R_o = res_o["mano_p_R"].numpy()
        bt_o = res_o["mano_betas"].numpy()
        tw_o = res_o["mano_t_wrist"].numpy()
        cp_o = res_o["cam_params"]
        center_shared = np.median(T_o[:, :3, 3], axis=0) + np.array([0.0, 0.08, 0.45], dtype=np.float32)

        vw, vh = 448, 252
        frames_pil: list[Image.Image] = []
        # Step=3 -> 200 frames at 10 FPS = exact 20s real-time playback!
        for t in range(0, len(rgb_all), 3):
            imL = render_mesh_overlay_pil(Image.fromarray(rgb_all[t]), mesh_rec, g_R_o[t], p_R_o[t], bt_o[t], tw_o[t], hp_o[t], cp_o, alpha_u8=145)
            imL = render_skeleton_pil(np.asarray(imL), uv_o[t], None, hp_o[t], lw=2, r_pt=2)
            draw_badge(imL, f"BuildAI/{name} t={t:03d}/600 ({t/30.0:.1f}s) | {sto['fps']:.0f}FPS Blind", (6, 6), font_sm)

            imM = render_3d_world_oblique(
                d["pts_w_no"], d["rgb_w_no"], T_n, jw_n, hp_n, [], t, (vw, vh), font_sm,
                center_shared, (248, 81, 73, 245),
                f"NO ANCHOR | ||t-t0||={np.linalg.norm(T_n[t,:3,3]-T_n[0,:3,3]):.2f}m", t_traj_end=t,
            )
            imR = render_3d_world_oblique(
                d["pts_w_ours"], d["rgb_w_ours"], T_o, jw_o, hp_o, res_o["promoted_frames"], t, (vw, vh), font_sm,
                center_shared, (34, 211, 238, 250),
                f"OURS STATIC-ANCHOR | ||t-t0||={np.linalg.norm(T_o[t,:3,3]-T_o[0,:3,3]):.2f}m", t_traj_end=t,
            )
            row = Image.new("RGB", (vw * 3 + 8, vh), (10, 13, 20))
            row.paste(imL, (0, 0))
            row.paste(imM, (vw + 4, 0))
            row.paste(imR, (vw * 2 + 8, 0))
            frames_pil.append(row)

        # Save lightweight 2x-downscaled GIF for inline Markdown preview + full-res MP4!
        gif_p = args.out_dir / f"mp_{name}.gif"
        gif_small = [f.resize((900, 168), Image.BILINEAR) for f in frames_pil[::2]]  # 100 frames @ 5 FPS = 20s, compact ~3MB!
        gif_small[0].save(str(gif_p), save_all=True, append_images=gif_small[1:], duration=200, loop=0)
        print(f"[Saved GIF] {gif_p} ({len(gif_small)} frames)", flush=True)

        mp4_p = args.out_dir / f"mp_{name}.mp4"
        W_vid, H_vid = frames_pil[0].size
        try:
            import imageio_ffmpeg
            ff_bin = imageio_ffmpeg.get_ffmpeg_exe()
            p_ff = subprocess.Popen(
                [ff_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                 "-s", f"{W_vid}x{H_vid}", "-pix_fmt", "rgb24", "-r", "10", "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
                 "-movflags", "+faststart", str(mp4_p)],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            assert p_ff.stdin is not None
            for fr in frames_pil:
                p_ff.stdin.write(np.asarray(fr, dtype=np.uint8).tobytes())
            p_ff.stdin.close()
            p_ff.communicate()
            assert p_ff.returncode == 0
        except Exception:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_p), fourcc, 10.0, (W_vid, H_vid))
            for fr in frames_pil:
                writer.write(cv2.cvtColor(np.asarray(fr), cv2.COLOR_RGB2BGR))
            writer.release()
        print(f"[Saved MP4] {mp4_p} ({len(frames_pil)} frames, {W_vid}x{H_vid})", flush=True)

    print("[Done] Multi-person BuildAI 600-frame drift stress test finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
