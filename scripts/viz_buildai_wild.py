#!/usr/bin/env python3
"""Comprehensive Zero-Shot In-the-Wild Visualization of HandD4RTMaster on BuildAI Egocentric-10K Samples.

100% Pure PIL + NumPy + PyTorch (zero matplotlib dependency, blazing fast, pixel-exact):
1. `buildai_1_2d_reprojection_grid.png`: All 8 diverse factory clips x 6 frames on crisp native 448x252 RGB
   with blind-projected 21-joint MANO skeletons (Cyan=Left, Orange=Right) + yellow Pass-2 query_uv rings.
2. `buildai_2_closeup_mesh_depth.png`: 4 hero clips side-by-side:
   [2D Skeleton + Query Rings] | [Shaded 3D MANO Mesh Overlay] | [Tight 2x Hand Zoom Crop] | [Unified Metric Depth Map].
3. `buildai_3_world_4d_overview.png`: 4 hero clips side-by-side:
   [Keyframe Mesh Overlay] | [3D World Scene Point Cloud + Cam Traj + Frustums + Anchors + Hands (Oblique 3D)] |
   [Top-Down Bird's-Eye Metric Map (m)] | [160-Frame Streaming Scale / Alpha / Prob / Unity Curves].
4. Smooth side-by-side animated MP4/GIF videos for `red_parts` & `sewing_machine`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.hand_d4rt import OPENPOSE21_PARENTS
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig, project_universal_camera
from hand_d4rt.mano_layer import _ChumpySafeUnpickler, _to_numpy
from hand_d4rt.streaming_anchor import PersistentStaticAnchorStream, encode_video_anchor_causal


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

BUILD_CLIPS: list[tuple[str, str]] = [
    ("red_parts", "clips/red_parts"),
    ("blue_tray", "clips/blue_tray"),
    ("cream_sleeves", "clips/cream_sleeves"),
    ("purple_device", "clips/purple_device"),
    ("assemble_dark", "clips/assemble_dark"),
    ("sewing_machine", "clips_extra/sewing_machine"),
    ("pink_boxes", "clips_extra/pink_boxes"),
    ("white_table", "clips_more/white_table"),
]


def load_font(size: int = 14) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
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
    """Smooth Turbo-like perceptual colormap mapping `x in [0, 1]` -> uint8 RGB `[..., 3]`."""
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
    """Computes full 778-vertex posed MANO meshes + 1538 faces from MANO_LEFT/RIGHT.pkl."""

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


def load_clip_frames(clip_dir: Path, max_frames: int = 160) -> tuple[np.ndarray, torch.Tensor, float]:
    jpgs = sorted(clip_dir.glob("*.jpg"))[:max_frames]
    n_even = (len(jpgs) // 2) * 2
    jpgs = jpgs[:n_even]
    native_list = []
    model_list = []
    for p in jpgs:
        with Image.open(p) as im:
            im_rgb = im.convert("RGB")
            native_list.append(np.asarray(im_rgb, dtype=np.uint8))
            im_256 = im_rgb.resize((256, 256), Image.BILINEAR)
            arr = np.asarray(im_256, dtype=np.float32) / 255.0
            model_list.append(arr.transpose(2, 0, 1))
    native_np = np.stack(native_list, axis=0)
    H0, W0 = native_np.shape[1], native_np.shape[2]
    return native_np, torch.from_numpy(np.stack(model_list, axis=0)), float(W0) / float(H0)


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
                draw.ellipse([qx - rq, qy - rq, qx + rq, qy + rq], outline=(255, 238, 88, 220), width=1)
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
    alpha_u8: int = 175,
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

    tris_all = []
    cols_all = []
    z_all = []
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
    order = np.argsort(-zs)
    for idx in order:
        p = tris[idx]
        c = cols[idx]
        draw.polygon(
            [(float(p[0, 0]), float(p[0, 1])), (float(p[1, 0]), float(p[1, 1])), (float(p[2, 0]), float(p[2, 1]))],
            fill=(int(c[0]), int(c[1]), int(c[2]), alpha_u8),
        )
    return Image.alpha_composite(base_im.convert("RGBA"), overlay).convert("RGB")


def draw_badge(im: Image.Image, text: str, xy: tuple[int, int], font: ImageFont.ImageFont, color=(255, 255, 255)) -> None:
    draw = ImageDraw.Draw(im, "RGBA")
    bbox = draw.textbbox(xy, text, font=font)
    pad = 4
    draw.rounded_rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        radius=4,
        fill=(10, 14, 22, 175),
    )
    draw.text(xy, text, fill=color, font=font)


@torch.no_grad()
def query_dense_metric_depth_and_pcd(
    model: HandD4RTMaster,
    video_256: torch.Tensor,
    aspect_ratio: float,
    s_metric: float,
    center_frame: int,
    grid_res: int = 64,
    device: torch.device = torch.device("cuda"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = video_256.shape[0]
    s0 = max(0, min(center_frame - 16, N - 32))
    clip32 = video_256[s0 : s0 + 32].unsqueeze(0).to(device)
    local_t = center_frame - s0
    ar_t = torch.tensor([[aspect_ratio]], device=device, dtype=torch.float32)

    gy_lin = (torch.arange(grid_res, device=device, dtype=torch.float32) + 0.5) / float(grid_res)
    gx_lin = (torch.arange(grid_res, device=device, dtype=torch.float32) + 0.5) / float(grid_res)
    gy, gx = torch.meshgrid(gy_lin, gx_lin, indexing="ij")
    u_q = gx.reshape(1, -1)
    v_q = gy.reshape(1, -1)
    t_q = torch.full((1, grid_res * grid_res), local_t, device=device, dtype=torch.long)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        c_in = clip32.to(torch.bfloat16) if device.type == "cuda" else clip32
        ar_in = ar_t.to(torch.bfloat16) if device.type == "cuda" else ar_t
        mem = encode_video_anchor_causal(model.d4rt, c_in, aspect_ratio=ar_in, num_anchor_tubelets=6)
        q_tok = model.d4rt.query_embedder(clip32, u_q, v_q, t_q, t_q, t_q)
        if device.type == "cuda":
            mem = mem.to(torch.bfloat16)
            q_tok = q_tok.to(torch.bfloat16)
        outs = []
        for i in range(0, q_tok.shape[1], 1024):
            dec = model.d4rt.decoder(q_tok[:, i : i + 1024], mem)
            outs.append(model.d4rt.heads.xyz_head(dec).float())
        pts_cam = (torch.cat(outs, dim=1)[0] * float(s_metric)).cpu().numpy()

    img_f = video_256[center_frame].permute(1, 2, 0).numpy()
    ix = np.clip((gx.cpu().numpy() * 255).round().astype(int), 0, 255)
    iy = np.clip((gy.cpu().numpy() * 255).round().astype(int), 0, 255)
    rgb_pts = (img_f[iy, ix].reshape(-1, 3) * 255.0).clip(0, 255).astype(np.uint8)
    return pts_cam[:, 2].reshape(grid_res, grid_res), pts_cam, rgb_pts


def render_depth_panel(
    depth_map: np.ndarray,
    size_wh: tuple[int, int],
    s_metric: float,
    z_l: float,
    z_r: float,
    font: ImageFont.ImageFont,
    dmin: float = 0.20,
    dmax: float = 1.80,
) -> Image.Image:
    W, H = size_wh
    # Near=hot red/yellow, Far=deep blue/purple (inverted turbo)
    norm = 1.0 - np.clip((depth_map - dmin) / max(dmax - dmin, 1e-4), 0.0, 1.0)
    rgb = turbo_colormap(norm)
    im = Image.fromarray(rgb, mode="RGB").resize((W, H), Image.BILINEAR)
    # Add clean colorbar on right edge
    bar_w = 16
    bar_h = H - 36
    bar_t = np.linspace(1.0, 0.0, bar_h)[:, None]
    bar_rgb = np.repeat(turbo_colormap(bar_t), bar_w, axis=1)
    im.paste(Image.fromarray(bar_rgb, mode="RGB"), (W - bar_w - 8, 18))
    draw = ImageDraw.Draw(im, "RGBA")
    draw.rectangle([W - bar_w - 8, 18, W - 8, 18 + bar_h], outline=(255, 255, 255, 220), width=1)
    draw_badge(im, f"{dmin:.1f}m", (W - 46, 4), font, (255, 220, 150))
    draw_badge(im, f"{dmax:.1f}m", (W - 46, H - 20), font, (170, 200, 255))
    draw_badge(
        im,
        f"Metric Depth (s={s_metric:.2f}) | Wrist Z: L={z_l:.2f}m R={z_r:.2f}m | Med={np.median(depth_map):.2f}m",
        (8, 8),
        font,
    )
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
    elev_deg: float = 24.0,
    azim_deg: float = -35.0,
    t_traj_end: int | None = None,
) -> Image.Image:
    """Fast pure-NumPy/PIL perspective 3D world-space renderer (point cloud + cam frustums + anchors + 3D hands)."""
    W, H = size_wh
    im = Image.new("RGB", (W, H), (18, 22, 32))
    draw = ImageDraw.Draw(im, "RGBA")

    cam_xyz = T_all[:, :3, 3]
    n_draw = len(cam_xyz) if t_traj_end is None else min(len(cam_xyz), t_traj_end + 1)
    # Center scene around full-clip camera median + active workspace so video camera stays rock-solid
    center = np.median(cam_xyz, axis=0) + np.array([0.0, 0.08, 0.38], dtype=np.float32)

    # Convert OpenCV world (X right, Y down, Z fwd) -> plot coords (X right, Y up = -Y_cv, Z fwd)
    def to_plot(P: np.ndarray) -> np.ndarray:
        Q = P - center[None, :]
        return np.stack([Q[:, 0], -Q[:, 1], Q[:, 2]], axis=-1)

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Orbit camera looking at origin from distance R_cam
    R_cam = 1.65
    eye = np.array(
        [
            R_cam * math.cos(el) * math.sin(az),
            R_cam * math.sin(el),
            -R_cam * math.cos(el) * math.cos(az),
        ],
        dtype=np.float32,
    )
    fwd = -eye / (np.linalg.norm(eye) + 1e-8)
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up_w)
    right /= np.linalg.norm(right) + 1e-8
    up = np.cross(right, fwd)
    f_px = float(min(W, H)) * 1.15

    def proj(P_cv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Q = to_plot(P_cv)
        rel = Q - eye[None, :]
        xc = rel @ right
        yc = -(rel @ up)
        zc = rel @ fwd
        ok = zc > 0.15
        zs = np.maximum(zc, 0.15)
        u = f_px * (xc / zs) + W * 0.5
        v = f_px * (yc / zs) + H * 0.5
        return np.stack([u, v], axis=-1), ok, zc

    # 1. Floor reference grid at y_cv = +0.55m below center (0.25m squares)
    grid_y = float(center[1] + 0.45)
    for g in np.linspace(-0.75, 0.75, 7):
        a = np.array([[center[0] + g, grid_y, center[2] - 0.75], [center[0] + g, grid_y, center[2] + 0.75]], dtype=np.float32)
        b = np.array([[center[0] - 0.75, grid_y, center[2] + g], [center[0] + 0.75, grid_y, center[2] + g]], dtype=np.float32)
        for seg in (a, b):
            uv, ok, _ = proj(seg)
            if ok.all():
                draw.line([(float(uv[0, 0]), float(uv[0, 1])), (float(uv[1, 0]), float(uv[1, 1]))], fill=(50, 62, 84, 150), width=1)

    # 2. Colored 3D scene point cloud (depth-sorted back-to-front!)
    if len(pts_w) > 0:
        uv_p, ok_p, z_p = proj(pts_w)
        idx_ok = np.where(ok_p & (uv_p[:, 0] >= 0) & (uv_p[:, 0] < W) & (uv_p[:, 1] >= 0) & (uv_p[:, 1] < H))[0]
        order = idx_ok[np.argsort(-z_p[idx_ok])]
        arr_im = np.asarray(im).copy()
        us = uv_p[order, 0].astype(np.int32)
        vs = uv_p[order, 1].astype(np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                uu = np.clip(us + dx, 0, W - 1)
                vv = np.clip(vs + dy, 0, H - 1)
                arr_im[vv, uu] = (0.45 * arr_im[vv, uu] + 0.55 * rgb_p[order]).astype(np.uint8)
        im = Image.fromarray(arr_im, mode="RGB")
        draw = ImageDraw.Draw(im, "RGBA")

    # 3. Camera trajectory (yellow) & frustums (every 25f yellow, anchors bright green, current frame white)
    uv_cam, ok_cam, _ = proj(cam_xyz[:n_draw])
    for t in range(n_draw - 1):
        if ok_cam[t] and ok_cam[t + 1]:
            draw.line(
                [(float(uv_cam[t, 0]), float(uv_cam[t, 1])), (float(uv_cam[t + 1, 0]), float(uv_cam[t + 1, 1]))],
                fill=(250, 204, 21, 240),
                width=2,
            )

    def draw_frustum(T_wc: np.ndarray, sc: float, col: tuple[int, int, int, int], lw: int) -> None:
        w, h, z = sc * 1.15, sc * 0.65, sc * 1.2
        fc = np.array([[0, 0, 0], [-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]], dtype=np.float32)
        fw = (fc @ T_wc[:3, :3].T) + T_wc[:3, 3][None, :]
        uv_f, ok_f, _ = proj(fw)
        for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
            if ok_f[a] and ok_f[b]:
                draw.line([(float(uv_f[a, 0]), float(uv_f[a, 1])), (float(uv_f[b, 0]), float(uv_f[b, 1]))], fill=col, width=lw)

    for tf in range(0, n_draw, 25):
        draw_frustum(T_all[tf], 0.055, (250, 204, 21, 175), 1)
    for af in promoted_frames:
        if af < n_draw:
            draw_frustum(T_all[af], 0.075, (52, 211, 153, 255), 2)
    draw_frustum(T_all[t_show], 0.085, (255, 255, 255, 255), 2)

    # 4. World-space hand wrist trajectories + 3D MANO skeletons at t_show
    for side, col in ((0, (0, 229, 255, 220)), (1, (255, 110, 64, 220))):
        ok_h = hp[:n_draw, side] > 0.5
        if ok_h.sum() >= 2:
            uv_w, ok_w, _ = proj(j_world[:n_draw][ok_h, side, 0])
            for k in range(len(uv_w) - 1):
                if ok_w[k] and ok_w[k + 1]:
                    draw.line([(float(uv_w[k, 0]), float(uv_w[k, 1])), (float(uv_w[k + 1, 0]), float(uv_w[k + 1, 1]))], fill=col, width=2)
        if hp[t_show, side] > 0.45:
            uv_j, ok_j, _ = proj(j_world[t_show, side])
            fcols = FINGER_RGB_L if side == 0 else FINGER_RGB_R
            for j in range(1, 21):
                p = OPENPOSE21_PARENTS[j]
                if ok_j[p] and ok_j[j]:
                    c = fcols[(j - 1) // 4]
                    draw.line([(float(uv_j[p, 0]), float(uv_j[p, 1])), (float(uv_j[j, 0]), float(uv_j[j, 1]))], fill=c + (255,), width=3)

    draw_badge(im, f"3D World Scene + Cam (Yel) + Anchors (Grn={len(promoted_frames)}) + Hands", (8, 8), font)
    return im


def render_topdown_map(
    pts_w: np.ndarray,
    rgb_p: np.ndarray,
    T_all: np.ndarray,
    j_world: np.ndarray,
    hp: np.ndarray,
    promoted_frames: list[int],
    size_wh: tuple[int, int],
    font: ImageFont.ImageFont,
) -> Image.Image:
    W, H = size_wh
    im = Image.new("RGB", (W, H), (18, 22, 32))
    draw = ImageDraw.Draw(im, "RGBA")
    cam_xyz = T_all[:, :3, 3]
    cx0 = float(np.median(cam_xyz[:, 0]))
    cz0 = float(np.median(cam_xyz[:, 2])) + 0.35
    span = 1.65  # 1.65 m window

    def map_xz(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = (x - (cx0 - span * 0.5)) / span * (W - 24) + 12
        v = H - 12 - (z - (cz0 - span * 0.45)) / span * (H - 24)
        return u, v

    # Metric 0.25m grid
    for d in np.arange(-1.0, 1.25, 0.25):
        u0, v0 = map_xz(np.array([cx0 + d, cx0 + d]), np.array([cz0 - 1.0, cz0 + 1.5]))
        draw.line([(float(u0[0]), float(v0[0])), (float(u0[1]), float(v0[1]))], fill=(45, 55, 75, 160), width=1)
        u1, v1 = map_xz(np.array([cx0 - 1.0, cx0 + 1.0]), np.array([cz0 + d, cz0 + d]))
        draw.line([(float(u1[0]), float(v1[0])), (float(u1[1]), float(v1[1]))], fill=(45, 55, 75, 160), width=1)

    if len(pts_w) > 0:
        us, vs = map_xz(pts_w[:, 0], pts_w[:, 2])
        ok = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
        arr_im = np.asarray(im).copy()
        ui, vi = us[ok].astype(np.int32), vs[ok].astype(np.int32)
        arr_im[vi, ui] = (0.45 * arr_im[vi, ui] + 0.55 * rgb_p[ok]).astype(np.uint8)
        im = Image.fromarray(arr_im, mode="RGB")
        draw = ImageDraw.Draw(im, "RGBA")

    uc, vc = map_xz(cam_xyz[:, 0], cam_xyz[:, 2])
    for t in range(len(cam_xyz) - 1):
        draw.line([(float(uc[t]), float(vc[t])), (float(uc[t + 1]), float(vc[t + 1]))], fill=(250, 204, 21, 255), width=2)
    for af in promoted_frames:
        x, y = float(uc[af]), float(vc[af])
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(52, 211, 153, 255), outline=(255, 255, 255, 255), width=1)

    for side, col in ((0, (0, 229, 255, 230)), (1, (255, 110, 64, 230))):
        ok_h = hp[:, side] > 0.5
        if ok_h.sum() >= 2:
            uh, vh = map_xz(j_world[ok_h, side, 0, 0], j_world[ok_h, side, 0, 2])
            for k in range(len(uh) - 1):
                draw.line([(float(uh[k]), float(vh[k])), (float(uh[k + 1]), float(vh[k + 1]))], fill=col, width=2)

    draw_badge(im, "Top-Down Metric Map (0.25m/grid | Cam / L / R)", (8, 8), font)
    return im


def render_diag_chart(
    s_h: np.ndarray,
    a_h: np.ndarray,
    fx_h: np.ndarray,
    hp: np.ndarray,
    unity_t: np.ndarray,
    max_disp: float,
    n_anc: int,
    size_wh: tuple[int, int],
    font: ImageFont.ImageFont,
) -> Image.Image:
    W, H = size_wh
    im = Image.new("RGB", (W, H), (18, 22, 32))
    draw = ImageDraw.Draw(im, "RGBA")
    pad_l, pad_r, pad_t, pad_b = 34, 14, 34, 28
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    N = len(s_h)

    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(70, 82, 105, 255), width=1)
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        py = pad_t + ph - int((yv / 1.30) * ph)
        draw.line([(pad_l, py), (pad_l + pw, py)], fill=(45, 55, 72, 140), width=1)
        draw.text((4, py - 6), f"{yv:.2f}", fill=(160, 175, 195), font=font)

    def plot_curve(vals: np.ndarray, ymax: float, col: tuple[int, int, int, int], lw: int = 2) -> None:
        pts = []
        for t in range(N):
            x = pad_l + int((t / max(1, N - 1)) * pw)
            y = pad_t + ph - int(np.clip(vals[t] / ymax, 0.0, 1.0) * ph)
            pts.append((x, y))
        draw.line(pts, fill=col, width=lw)

    plot_curve(s_h, 1.30, (56, 189, 248, 255), 3)       # s_metric (blue)
    plot_curve(a_h, 1.30, (167, 139, 250, 255), 2)      # alpha (purple)
    plot_curve(hp[:, 0], 1.30, (34, 211, 238, 170), 1)  # P(L)
    plot_curve(hp[:, 1], 1.30, (251, 146, 60, 170), 1)  # P(R)
    plot_curve(unity_t / 15.0, 1.30, (253, 224, 71, 210), 2)  # unity / 15px (yellow)

    draw_badge(
        im,
        f"s={s_h[-1]:.2f} | fx={fx_h[-1]:.0f}px(ref~137) | a={a_h[-1]:.2f} | disp={max_disp:.2f}m | anc={n_anc}",
        (8, 6),
        font,
    )
    draw.text(
        (pad_l, H - 20),
        f"Blue:s_metric  Purp:alpha  Yel:2D_unity({np.median(unity_t):.1f}px med)  Cyan/Org:P(L/R)",
        fill=(210, 220, 235),
        font=font,
    )
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/dataset/buildai_sample"))
    ap.add_argument("--ckpt", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_latest.pt"))
    ap.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/viz_buildai_wild"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = int(payload.get("step", 0))
    model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=False), num_anchor_tubelets=6)
    model.load_state_dict(payload["ema"], strict=True)
    model = model.to(device).eval()
    if device.type == "cuda":
        model.d4rt.encoder.to(torch.bfloat16)
        model.d4rt.decoder.to(torch.bfloat16)
    print(f"[Viz-BuildAI] Loaded EMA step={step} from {args.ckpt}", flush=True)

    mesh_rec = FullMANOMeshReconstructor(args.mano_dir)
    font_sm = load_font(12)
    font_md = load_font(14)
    font_lg = load_font(18)

    results: dict[str, dict[str, Any]] = {}
    summary_stats: dict[str, Any] = {"step": step, "clips": {}}

    for name, rel_path in BUILD_CLIPS:
        cdir = args.data_root / rel_path
        if not cdir.exists():
            continue
        native_rgb, vid_256, aspect = load_clip_frames(cdir, max_frames=160)
        runner = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=True, device=device)
        res = runner.run_sequence(vid_256, aspect_ratio=aspect, return_extra=True)

        hp = res["hand_prob"].numpy()
        uv_m = res["mano_uv"].numpy()
        uv_q = res["query_uv"].numpy()
        valid_h = hp > 0.5
        unity_px = float(np.linalg.norm((uv_m - uv_q) * 255.0, axis=-1).mean(-1)[valid_h].mean()) if valid_h.any() else 0.0
        cp = res["cam_params"].numpy()
        reapp_n = int((res["reappear_counts"] > 0).sum().item())
        traj = res["T_w_cam"][:, :3, 3].numpy()
        path_len = float(np.linalg.norm(np.diff(traj, axis=0), axis=-1).sum())
        max_disp = float(np.linalg.norm(traj - traj[0:1], axis=-1).max())

        results[name] = {
            "native_rgb": native_rgb,
            "vid_256": vid_256,
            "aspect": aspect,
            "res": res,
            "unity_px": unity_px,
            "path_len_m": path_len,
            "max_disp_m": max_disp,
        }
        summary_stats["clips"][name] = {
            "frames": int(res["num_frames"]),
            "fps": round(float(res["fps"]), 1),
            "s_metric": round(float(res["s_metric"]), 3),
            "fx_256": round(float(cp[0]), 1),
            "fy_256": round(float(cp[1]), 1),
            "cx_256": round(float(cp[2]), 1),
            "cy_256": round(float(cp[3]), 1),
            "alpha": round(float(cp[4]), 3),
            "anchors": len(res["promoted_frames"]),
            "reapp": f"{reapp_n}/{res['num_frames']}",
            "hand_L_pct": round(float((hp[:, 0] > 0.5).mean() * 100.0), 1),
            "hand_R_pct": round(float((hp[:, 1] > 0.5).mean() * 100.0), 1),
            "unity_2d_px": round(unity_px, 2),
            "cam_path_m": round(path_len, 3),
            "cam_max_disp_m": round(max_disp, 3),
        }
        print(
            f"[BuildAI/{name:14s}] {res['fps']:4.1f} FPS | s={res['s_metric']:.3f} | "
            f"blind K=({cp[0]:.1f},{cp[1]:.1f}, a={cp[4]:.2f}) | anc={len(res['promoted_frames'])} reapp={reapp_n}/{res['num_frames']} | "
            f"L/R={hp[:,0].mean():.2f}/{hp[:,1].mean():.2f} | unity={unity_px:.2f}px | cam_disp={max_disp:.2f}m",
            flush=True,
        )

    (args.out_dir / "buildai_wild_stats.json").write_text(json.dumps(summary_stats, indent=2))

    # =========================================================================
    # SHEET 1: 8 Clips x 6 Frames — Crisp Native 448x252 2D Reprojection Grid
    # =========================================================================
    clip_names = list(results.keys())
    sample_ts = [0, 30, 60, 90, 120, 150]
    tw, th = 360, 202
    left_w, head_h, gap = 175, 58, 6
    canvas1 = Image.new("RGB", (left_w + len(sample_ts) * (tw + gap) + gap, head_h + len(clip_names) * (th + gap) + gap), (16, 19, 26))
    d1 = ImageDraw.Draw(canvas1)
    d1.text(
        (16, 12),
        f"HandD4RTMaster (Step {step} EMA) — 100% Zero-Shot Blind Online Streaming on BuildAI Wild Factory Videos",
        fill=(255, 255, 255),
        font=font_lg,
    )
    d1.text(
        (16, 36),
        "Solid Skeleton = Blind-Projected 3D MANO (Cyan=Left, Orange=Right)   |   Yellow Rings = Native D4RT Pass-2 2D Queries",
        fill=(185, 200, 220),
        font=font_md,
    )
    for r, name in enumerate(clip_names):
        item = results[name]
        rgb_all = item["native_rgb"]
        res = item["res"]
        uv_m = res["mano_uv"].numpy()
        uv_q = res["query_uv"].numpy()
        hp = res["hand_prob"].numpy()
        cp = res["cam_params"].numpy()
        y0 = head_h + r * (th + gap)
        d1.text((12, y0 + 28), f"{name}", fill=(255, 255, 255), font=font_md)
        d1.text((12, y0 + 52), f"Speed: {res['fps']:.1f} FPS", fill=(110, 231, 183), font=font_sm)
        d1.text((12, y0 + 72), f"Scale s: {res['s_metric']:.2f}", fill=(125, 211, 252), font=font_sm)
        d1.text((12, y0 + 92), f"fx={cp[0]:.0f} fy={cp[1]:.0f}", fill=(203, 213, 225), font=font_sm)
        d1.text((12, y0 + 112), f"alpha={cp[4]:.2f} anc={len(res['promoted_frames'])}", fill=(203, 213, 225), font=font_sm)
        d1.text((12, y0 + 132), f"2D unity: {item['unity_px']:.1f} px", fill=(253, 224, 71), font=font_sm)
        for c, t in enumerate(sample_ts):
            t_use = min(t, len(rgb_all) - 1)
            tile = render_skeleton_pil(rgb_all[t_use], uv_m[t_use], uv_q[t_use], hp[t_use], lw=2, r_pt=3)
            tile = tile.resize((tw, th), Image.BILINEAR)
            draw_badge(tile, f"t={t_use:03d}  L:{hp[t_use,0]:.2f} R:{hp[t_use,1]:.2f}", (6, 6), font_sm)
            canvas1.paste(tile, (left_w + c * (tw + gap), y0))
    p1 = args.out_dir / "buildai_1_2d_reprojection_grid.png"
    canvas1.save(p1, optimize=True)
    print(f"[Saved] {p1}", flush=True)

    # =========================================================================
    # SHEET 2: Close-Up 2D Skeleton + 3D Shaded MANO Mesh + Zoom Crop + Metric Depth
    # =========================================================================
    hero_clips = [n for n in ("red_parts", "sewing_machine", "blue_tray", "assemble_dark") if n in results]
    cw, ch = 448, 252
    head2_h, gap2 = 66, 10
    canvas2 = Image.new("RGB", (4 * (cw + gap2) + gap2, head2_h + len(hero_clips) * (ch + gap2) + gap2), (16, 19, 26))
    d2 = ImageDraw.Draw(canvas2)
    d2.text(
        (16, 10),
        f"BuildAI In-the-Wild Pixel-Level 2D Alignment, 3D MANO Mesh & Unified Metric Depth (Step {step} EMA, 100% Blind)",
        fill=(255, 255, 255),
        font=font_lg,
    )
    col_titles2 = [
        "1. 2D MANO Skeleton + Pass-2 Query Rings",
        "2. Shaded 3D MANO Mesh Overlay (Blind Camera)",
        "3. Tight Auto-Zoom Hand Crop (Fingertip Alignment)",
        "4. Unified D4RT Hand-Locked Metric Depth (m)",
    ]
    for ci, ct in enumerate(col_titles2):
        d2.text((gap2 + ci * (cw + gap2) + 8, 40), ct, fill=(185, 210, 240), font=font_md)

    dense_cache: dict[str, dict[str, Any]] = {}
    for r, name in enumerate(hero_clips):
        item = results[name]
        rgb_all = item["native_rgb"]
        res = item["res"]
        H0, W0 = rgb_all.shape[1], rgb_all.shape[2]
        hp = res["hand_prob"].numpy()
        t_best = 30 + int(np.argmax(hp[30:130].sum(axis=-1)))

        depth_map, pts_cam_dense, rgb_pts_dense = query_dense_metric_depth_and_pcd(
            model, item["vid_256"], item["aspect"], res["s_metric"], t_best, grid_res=64, device=device
        )
        dense_cache[name] = {
            "t_best": t_best,
            "depth_map": depth_map,
            "pts_cam": pts_cam_dense,
            "rgb_pts": rgb_pts_dense,
        }

        uv_m = res["mano_uv"][t_best].numpy()
        uv_q = res["query_uv"][t_best].numpy()
        g_R = res["mano_g_R"][t_best].numpy()
        p_R = res["mano_p_R"][t_best].numpy()
        betas = res["mano_betas"][t_best].numpy()
        t_w = res["mano_t_wrist"][t_best].numpy()
        cp_t = res["cam_params"]
        y0 = head2_h + r * (ch + gap2)

        # Col 0: 2D skeleton + query rings
        im0 = render_skeleton_pil(rgb_all[t_best], uv_m, uv_q, hp[t_best], lw=2, r_pt=3)
        draw_badge(im0, f"{name} (t={t_best}) | L:{hp[t_best,0]:.2f} R:{hp[t_best,1]:.2f}", (8, 8), font_sm)
        canvas2.paste(im0, (gap2 + 0 * (cw + gap2), y0))

        # Col 1: Shaded 3D MANO Mesh Overlay
        im1 = render_mesh_overlay_pil(Image.fromarray(rgb_all[t_best]), mesh_rec, g_R, p_R, betas, t_w, hp[t_best], cp_t, alpha_u8=185)
        draw_badge(im1, f"3D MANO Mesh | blind fx={cp_t[0].item():.0f} a={cp_t[4].item():.2f}", (8, 8), font_sm)
        canvas2.paste(im1, (gap2 + 1 * (cw + gap2), y0))

        # Col 2: Tight Auto-Zoom Hand Crop
        im2_full = render_mesh_overlay_pil(Image.fromarray(rgb_all[t_best]), mesh_rec, g_R, p_R, betas, t_w, hp[t_best], cp_t, alpha_u8=95)
        im2_full = render_skeleton_pil(np.asarray(im2_full), uv_m, uv_q, hp[t_best], lw=2, r_pt=3)
        vis_pts = [
            np.stack([uv_m[s, :, 0] * (W0 - 1), uv_m[s, :, 1] * (H0 - 1)], axis=-1)
            for s in (0, 1)
            if hp[t_best, s] > 0.45
        ]
        if vis_pts:
            vp = np.concatenate(vis_pts, axis=0)
            cx_b, cy_b = float(np.median(vp[:, 0])), float(np.median(vp[:, 1]))
            box_h = max(90.0, max(float(vp[:, 1].max() - vp[:, 1].min()) * 1.45, float(vp[:, 0].max() - vp[:, 0].min()) * 1.35 * (H0 / W0)))
            box_h = min(box_h, float(H0))
            box_w = min(float(W0), box_h * (float(W0) / float(H0)))
            x0 = max(0.0, min(cx_b - box_w * 0.5, W0 - box_w))
            yy0 = max(0.0, min(cy_b - box_h * 0.5, H0 - box_h))
            im2 = im2_full.crop((int(x0), int(yy0), int(x0 + box_w), int(yy0 + box_h))).resize((cw, ch), Image.BICUBIC)
        else:
            im2 = im2_full
        draw_badge(im2, f"Zoomed Hands | unity={item['unity_px']:.1f}px", (8, 8), font_sm)
        canvas2.paste(im2, (gap2 + 2 * (cw + gap2), y0))

        # Col 3: Unified Metric Depth Map
        z_l = float(res["mano_xyz_cam"][t_best, 0, 0, 2].item())
        z_r = float(res["mano_xyz_cam"][t_best, 1, 0, 2].item())
        im3 = render_depth_panel(depth_map, (cw, ch), res["s_metric"], z_l, z_r, font_sm)
        canvas2.paste(im3, (gap2 + 3 * (cw + gap2), y0))

    p2 = args.out_dir / "buildai_2_closeup_mesh_depth.png"
    canvas2.save(p2, optimize=True)
    print(f"[Saved] {p2}", flush=True)

    # =========================================================================
    # SHEET 3: Full 4D World-Space Reconstruction + Streaming Diagnostics
    # =========================================================================
    w3, h3 = 448, 300
    head3_h, gap3 = 66, 10
    canvas3 = Image.new("RGB", (4 * (w3 + gap3) + gap3, head3_h + len(hero_clips) * (h3 + gap3) + gap3), (14, 17, 23))
    d3 = ImageDraw.Draw(canvas3)
    d3.text(
        (16, 10),
        f"HandD4RTMaster 4D World Reconstruction on Unseen BuildAI Factory Videos (Step {step} EMA, 100% Blind Streaming)",
        fill=(255, 255, 255),
        font=font_lg,
    )
    col_titles3 = [
        "1. Keyframe 2D Mesh + Skeleton",
        "2. 3D World Scene + Camera Trajectory + Anchors + Hands",
        "3. Top-Down Bird's-Eye Metric Map (m)",
        "4. Online Streaming Scale, Intrinsics & Unity Curves",
    ]
    for ci, ct in enumerate(col_titles3):
        d3.text((gap3 + ci * (w3 + gap3) + 8, 40), ct, fill=(185, 210, 240), font=font_md)

    for r, name in enumerate(hero_clips):
        item = results[name]
        res = item["res"]
        dc = dense_cache[name]
        t_best = dc["t_best"]
        rgb_all = item["native_rgb"]
        T_all = res["T_w_cam"].numpy()
        j_world = res["mano_xyz_world"].numpy()
        hp = res["hand_prob"].numpy()

        T_b = T_all[t_best]
        pts_c = dc["pts_cam"]
        ok_p = (pts_c[:, 2] > 0.15) & (pts_c[:, 2] < 2.3)
        pts_w = (pts_c[ok_p] @ T_b[:3, :3].T) + T_b[:3, 3][None, :]
        rgb_ok = dc["rgb_pts"][ok_p]
        y0 = head3_h + r * (h3 + gap3)

        # Col 0: Keyframe mesh+skeleton letterboxed cleanly in w3 x h3
        im0_raw = render_mesh_overlay_pil(
            Image.fromarray(rgb_all[t_best]), mesh_rec,
            res["mano_g_R"][t_best].numpy(), res["mano_p_R"][t_best].numpy(),
            res["mano_betas"][t_best].numpy(), res["mano_t_wrist"][t_best].numpy(),
            hp[t_best], res["cam_params"], alpha_u8=150,
        )
        im0_raw = render_skeleton_pil(np.asarray(im0_raw), res["mano_uv"][t_best].numpy(), None, hp[t_best], lw=2, r_pt=2)
        im0_box = Image.new("RGB", (w3, h3), (18, 22, 32))
        im0_box.paste(im0_raw, (0, (h3 - im0_raw.size[1]) // 2))
        draw_badge(im0_box, f"{name} (t={t_best}) | {res['fps']:.1f} FPS Blind", (8, 8), font_sm)
        canvas3.paste(im0_box, (gap3 + 0 * (w3 + gap3), y0))

        # Col 1: 3D World Oblique
        im1 = render_3d_world_oblique(pts_w, rgb_ok, T_all, j_world, hp, res["promoted_frames"], t_best, (w3, h3), font_sm)
        canvas3.paste(im1, (gap3 + 1 * (w3 + gap3), y0))

        # Col 2: Top-Down Metric Map
        im2 = render_topdown_map(pts_w, rgb_ok, T_all, j_world, hp, res["promoted_frames"], (w3, h3), font_sm)
        canvas3.paste(im2, (gap3 + 2 * (w3 + gap3), y0))

        # Col 3: Streaming Temporal Curves
        unity_t = np.linalg.norm((res["mano_uv"].numpy() - res["query_uv"].numpy()) * 255.0, axis=-1).mean(axis=(1, 2))
        im3 = render_diag_chart(
            res["s_hist"].numpy(),
            res["cam_hist"][:, 4].numpy(),
            res["cam_hist"][:, 0].numpy(),
            hp,
            unity_t,
            item["max_disp_m"],
            len(res["promoted_frames"]),
            (w3, h3),
            font_sm,
        )
        canvas3.paste(im3, (gap3 + 3 * (w3 + gap3), y0))

    p3 = args.out_dir / "buildai_3_world_4d_overview.png"
    canvas3.save(p3, optimize=True)
    print(f"[Saved] {p3}", flush=True)

    # =========================================================================
    # BONUS: Fast Side-by-Side Animated Videos (2D Mesh+Skeleton | Live 3D World)
    # =========================================================================
    ffmpeg_bin = shutil.which("ffmpeg")
    for name in ("red_parts", "sewing_machine"):
        if name not in results or name not in dense_cache:
            continue
        item = results[name]
        res = item["res"]
        dc = dense_cache[name]
        rgb_all = item["native_rgb"]
        T_all = res["T_w_cam"].numpy()
        j_world = res["mano_xyz_world"].numpy()
        hp = res["hand_prob"].numpy()
        uv_m = res["mano_uv"].numpy()
        uv_q = res["query_uv"].numpy()
        g_R_all = res["mano_g_R"].numpy()
        p_R_all = res["mano_p_R"].numpy()
        betas_all = res["mano_betas"].numpy()
        tw_all = res["mano_t_wrist"].numpy()
        cp_t = res["cam_params"]

        T_b = T_all[dc["t_best"]]
        pts_c = dc["pts_cam"]
        ok_p = (pts_c[:, 2] > 0.15) & (pts_c[:, 2] < 2.3)
        pts_w = (pts_c[ok_p] @ T_b[:3, :3].T) + T_b[:3, 3][None, :]
        rgb_ok = dc["rgb_pts"][ok_p]

        frames_pil = []
        vw, vh = 448, 252
        for t in range(0, len(rgb_all), 2):
            imL = render_mesh_overlay_pil(
                Image.fromarray(rgb_all[t]), mesh_rec, g_R_all[t], p_R_all[t], betas_all[t], tw_all[t], hp[t], cp_t, alpha_u8=150
            )
            imL = render_skeleton_pil(np.asarray(imL), uv_m[t], uv_q[t], hp[t], lw=2, r_pt=2)
            draw_badge(imL, f"BuildAI/{name} t={t:03d}/160 ({res['fps']:.1f} FPS Blind)", (6, 6), font_sm)
            imR = render_3d_world_oblique(
                pts_w, rgb_ok, T_all, j_world, hp, res["promoted_frames"], t, (vw, vh), font_sm, t_traj_end=t
            )
            pair_im = Image.new("RGB", (vw * 2 + 4, vh), (12, 15, 22))
            pair_im.paste(imL, (0, 0))
            pair_im.paste(imR, (vw + 4, 0))
            frames_pil.append(pair_im)

        gif_p = args.out_dir / f"buildai_{name}.gif"
        frames_pil[0].save(str(gif_p), save_all=True, append_images=frames_pil[1:], duration=67, loop=0)
        print(f"[Saved GIF] {gif_p} ({len(frames_pil)} frames)", flush=True)
        if ffmpeg_bin:
            mp4_p = args.out_dir / f"buildai_{name}.mp4"
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(gif_p), "-movflags", "faststart", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(mp4_p)],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if mp4_p.exists():
                print(f"[Saved MP4] {mp4_p}", flush=True)

    print("[Done] All BuildAI in-the-wild visualizations generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
