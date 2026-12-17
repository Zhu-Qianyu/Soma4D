#!/usr/bin/env python3
"""Render a crisp 2x3 6-Camera Diverse-Optics Blind Reprojection HD MP4 Demo (1620x1080, 30 FPS, H.264).

Reads `multicam_reproj_s*.npz` exported by `scripts/export_multicam_reproj_demo.py` and renders:
  - Soft Phong-lit translucent 3D MANO bimanual meshes (Left = electric cyan-blue, Right = warm coral-amber)
    projected strictly through Soma4D's BLIND predicted universal camera `project_universal_camera(verts, cam_pred)`.
  - Clean 21-joint hand skeleton + fingertip highlights overlaid on crisp RGB frames.
  - Per-panel top camera badge & bottom live blind-optics telemetry bar (`Pred f / α` vs `GT f / α`, `2D px`, `3D mm`).
  - Top banner explaining: Single Blind Soma4D-Final Model · 0 GT Intrinsics · 6 Cameras & Lenses · 30 FPS.
  - Saves both H.264 MP4 AND a high-res contact sheet PNG for instant visual QA.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OPENPOSE21_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (0, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
]

LIGHT_DIR = np.array([0.22, -0.45, -0.86], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def _get_font(px: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    cands = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    ]
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, px, index=1 if (bold and p.endswith(".ttc")) else 0)
            except Exception:
                try:
                    return ImageFont.truetype(p, px)
                except Exception:
                    pass
    return ImageFont.load_default()


def _rasterize_shaded_mano(
    canvas_rgb: np.ndarray,
    verts_3d: np.ndarray,
    uv_norm: np.ndarray,
    faces: np.ndarray,
    base_rgb: tuple[int, int, int],
    alpha: float = 0.54,
) -> np.ndarray:
    """Fast painter's-algorithm Z-sorted Lambertian+rim shaded 3D MANO mesh overlay."""
    H, W = canvas_rgb.shape[:2]
    v0 = verts_3d[faces[:, 0]]
    v1 = verts_3d[faces[:, 1]]
    v2 = verts_3d[faces[:, 2]]

    # Face depths & normals
    z_mean = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    valid_f = (v0[:, 2] > 0.05) & (v1[:, 2] > 0.05) & (v2[:, 2] > 0.05)
    if not valid_f.any():
        return canvas_rgb

    e1 = v1 - v0
    e2 = v2 - v0
    nrm = np.cross(e1, e2)
    n_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm / np.maximum(n_len, 1e-8)

    # 2D projected triangle pixels
    pts_2d = np.empty((len(uv_norm), 2), dtype=np.float32)
    pts_2d[:, 0] = uv_norm[:, 0] * float(W - 1)
    pts_2d[:, 1] = uv_norm[:, 1] * float(H - 1)

    p0 = pts_2d[faces[:, 0]]
    p1 = pts_2d[faces[:, 1]]
    p2 = pts_2d[faces[:, 2]]

    # Quick screen bounds & backface cull (signed 2D area check keeps front-facing or double-sided shaded)
    in_x = np.maximum.reduce([p0[:, 0], p1[:, 0], p2[:, 0]]) >= -20
    in_x &= np.minimum.reduce([p0[:, 0], p1[:, 0], p2[:, 0]]) <= W + 20
    in_y = np.maximum.reduce([p0[:, 1], p1[:, 1], p2[:, 1]]) >= -20
    in_y &= np.minimum.reduce([p0[:, 1], p1[:, 1], p2[:, 1]]) <= H + 20
    keep = valid_f & in_x & in_y
    idx = np.where(keep)[0]
    if len(idx) == 0:
        return canvas_rgb

    # Painter sort back-to-front (largest Z first)
    order = idx[np.argsort(-z_mean[idx])]
    # Two-sided diffuse shading (since left/right MANO winding differs in mirror)
    ndotl = np.abs(np.sum(nrm[order] * LIGHT_DIR[None, :], axis=-1))
    shade = 0.42 + 0.58 * ndotl
    spec = 0.22 * (ndotl ** 8)

    overlay = canvas_rgb.copy()
    mask = np.zeros((H, W), dtype=np.uint8)
    br, bg, bb = float(base_rgb[0]), float(base_rgb[1]), float(base_rgb[2])

    for k, fi in enumerate(order):
        tri = np.array([p0[fi], p1[fi], p2[fi]], dtype=np.int32)
        s = float(shade[k])
        sp = float(spec[k]) * 255.0
        col = (
            int(min(255, br * s + sp)),
            int(min(255, bg * s + sp)),
            int(min(255, bb * s + sp)),
        )
        cv2.fillConvexPoly(overlay, tri, col, lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(mask, tri, 255)

    m = mask > 0
    out = canvas_rgb.copy()
    out[m] = np.clip(
        out[m].astype(np.float32) * (1.0 - alpha) + overlay[m].astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)
    # Subtle crisp silhouette rim around hand mesh
    edges = cv2.Canny(mask, 80, 180)
    rim_col = (min(255, int(br * 1.15)), min(255, int(bg * 1.15)), min(255, int(bb * 1.15)))
    out[edges > 0] = rim_col
    return out


def _draw_skeleton(
    img: np.ndarray,
    uv_j: np.ndarray,
    line_col: tuple[int, int, int],
    dot_col: tuple[int, int, int],
) -> None:
    H, W = img.shape[:2]
    pts = np.stack([uv_j[:, 0] * (W - 1), uv_j[:, 1] * (H - 1)], axis=-1)
    for a, b in OPENPOSE21_EDGES:
        pa, pb = pts[a], pts[b]
        if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
            continue
        if (-40 <= pa[0] <= W + 40 and -40 <= pa[1] <= H + 40 and -40 <= pb[0] <= W + 40 and -40 <= pb[1] <= H + 40):
            cv2.line(img, (int(round(pa[0])), int(round(pa[1]))), (int(round(pb[0])), int(round(pb[1]))), line_col, 2, cv2.LINE_AA)
    for j in range(21):
        p = pts[j]
        if np.all(np.isfinite(p)) and (0 <= p[0] < W and 0 <= p[1] < H):
            r = 4 if j in (0, 4, 8, 12, 16, 20) else 3
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), max(1, r - 1), dot_col, -1, cv2.LINE_AA)


# Worker globals for fast multiprocessing
_G: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    _G.update(payload)
    _G["f_hdr"] = _get_font(20, bold=True)
    _G["f_sub"] = _get_font(12, bold=False)
    _G["f_title"] = _get_font(15, bold=True)
    _G["f_badge"] = _get_font(11, bold=False)
    _G["f_tel"] = _get_font(11, bold=True)


def _render_frame(t: int) -> np.ndarray:
    meta_list = _G["meta"]
    faces_L = _G["faces_L"]
    faces_R = _G["faces_R"]
    data = _G["data"]
    step_val = _G["step"]

    # 1620 x 1080 layout:
    # Top header: 74 px
    # 2 rows x 3 cols of panels: each panel = 524 x 484 (with 12px gaps, 12px outer margins)
    W_OUT, H_OUT = 1620, 1080
    HDR_H = 72
    GAP = 12
    PW, PH = 524, 486
    canvas = np.full((H_OUT, W_OUT, 3), 246, dtype=np.uint8)

    # Panel accent colors (Left hand = azure cyan, Right hand = warm coral)
    L_MESH = (56, 178, 224)
    L_LINE = (24, 130, 185)
    R_MESH = (242, 122, 82)
    R_LINE = (212, 78, 42)

    for pi, m in enumerate(meta_list):
        key = m["key"]
        row = pi // 3
        col = pi % 3
        x0 = GAP + col * (PW + GAP)
        y0 = HDR_H + GAP + row * (PH + GAP)

        rgb256 = data[f"{key}_rgb_u8"][t]
        panel = cv2.resize(rgb256, (PW, PH), interpolation=cv2.INTER_CUBIC)

        vis = data[f"{key}_h_vis"][t]
        if vis[0]:
            panel = _rasterize_shaded_mano(
                panel,
                data[f"{key}_vL_cam"][t].astype(np.float32),
                data[f"{key}_uv_vL"][t],
                faces_L,
                L_MESH,
                alpha=0.50,
            )
            _draw_skeleton(panel, data[f"{key}_uv_jL"][t], L_LINE, (18, 96, 150))
        if vis[1]:
            panel = _rasterize_shaded_mano(
                panel,
                data[f"{key}_vR_cam"][t].astype(np.float32),
                data[f"{key}_uv_vR"][t],
                faces_R,
                R_MESH,
                alpha=0.50,
            )
            _draw_skeleton(panel, data[f"{key}_uv_jR"][t], R_LINE, (180, 52, 24))

        # Top translucent badge + bottom translucent telemetry strip
        top_bar = panel[:54].astype(np.float32)
        panel[:54] = np.clip(top_bar * 0.34 + np.array([15, 28, 46], dtype=np.float32) * 0.66, 0, 255).astype(np.uint8)
        bot_bar = panel[PH - 46 :].astype(np.float32)
        panel[PH - 46 :] = np.clip(bot_bar * 0.32 + np.array([14, 24, 38], dtype=np.float32) * 0.68, 0, 255).astype(np.uint8)

        # Crisp border (highlight Fisheye & OOD panels subtly)
        border_col = (20, 148, 136) if key in ("hot3d_fish", "ace", "buildai_raw") else (38, 72, 118)
        cv2.rectangle(panel, (0, 0), (PW - 1, PH - 1), border_col, 2)

        canvas[y0 : y0 + PH, x0 : x0 + PW] = panel

    # Draw crisp antialiased typography via PIL once per frame
    pil_im = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_im)

    # Top global header bar (clean white-studio navy banner)
    draw.rectangle([0, 0, W_OUT, HDR_H], fill=(17, 45, 78))
    draw.rectangle([0, HDR_H - 3, W_OUT, HDR_H], fill=(20, 160, 148))
    draw.text(
        (18, 12),
        f"Soma4D-Final (Step {step_val:,} EMA) — Single Blind Model Across 6 Diverse Cameras & Lenses",
        fill=(255, 255, 255),
        font=_G["f_hdr"],
    )
    draw.text(
        (18, 43),
        "100% Blind Inference (0 GT Intrinsics K · 0 Distortion · 0 Detector) · keep_n=4 + Zero-Phase 2nd-Order Accel Smooth (λ=6) · Universal Camera (fx, fy, cx, cy, α)",
        fill=(196, 224, 242),
        font=_G["f_sub"],
    )
    # Right-side hand legend + frame counter
    draw.ellipse([W_OUT - 375, 22, W_OUT - 361, 36], fill=(56, 178, 224), outline=(255, 255, 255))
    draw.text((W_OUT - 355, 19), "Left Hand", fill=(224, 244, 255), font=_G["f_sub"])
    draw.ellipse([W_OUT - 260, 22, W_OUT - 246, 36], fill=(242, 122, 82), outline=(255, 255, 255))
    draw.text((W_OUT - 240, 19), "Right Hand", fill=(255, 232, 224), font=_G["f_sub"])
    draw.text((W_OUT - 132, 19), f"f={t:03d}/240 ({t/30.0:4.1f}s)", fill=(165, 243, 235), font=_G["f_sub"])

    for pi, m in enumerate(meta_list):
        key = m["key"]
        row = pi // 3
        col = pi % 3
        x0 = GAP + col * (PW + GAP)
        y0 = HDR_H + GAP + row * (PH + GAP)

        draw.text((x0 + 12, y0 + 6), m["title"], fill=(255, 255, 255), font=_G["f_title"])
        draw.text((x0 + 12, y0 + 30), m["subtitle"], fill=(195, 222, 240), font=_G["f_badge"])

        # Top-right tag pill
        if key == "ace":
            pill_txt, pill_bg = "ZERO-SHOT OOD", (180, 83, 9)
        elif key == "hot3d_fish":
            pill_txt, pill_bg = "FISHEYE α=0.00", (13, 148, 136)
        elif key == "buildai_raw":
            pill_txt, pill_bg = "WILD RAW LENS", (13, 148, 136)
        else:
            pill_txt, pill_bg = "BLIND PINHOLE", (30, 64, 110)
        pw_box = int(draw.textlength(pill_txt, font=_G["f_badge"])) + 14
        draw.rounded_rectangle([x0 + PW - pw_box - 10, y0 + 10, x0 + PW - 10, y0 + 32], radius=5, fill=pill_bg)
        draw.text((x0 + PW - pw_box - 3, y0 + 13), pill_txt, fill=(255, 255, 255), font=_G["f_badge"])

        # Live blind camera prediction for frame t
        cp_t = data[f"{key}_cam_hist"][t]
        fx_p, fy_p, cx_p, cy_p, a_p = float(cp_t[0]), float(cp_t[1]), float(cp_t[2]), float(cp_t[3]), float(cp_t[4])
        if m["has_gt"]:
            gt = m["cp_gt"]
            line1 = f"Blind Pred: fx={fx_p:.1f} α={a_p:.2f}  |  GT: fx={gt[0]:.1f} α={gt[4]:.2f} (f err {m['f_err_pct']:.1f}%)"
            line2 = f"Reproj 2D: {m['err_2d_px']:.1f} px  ·  3D Cam: {m['err_3d_mm']:.1f} mm  ·  {m['fps']:.0f} FPS"
        else:
            line1 = f"Blind Pred: fx={fx_p:.1f}, fy={fy_p:.1f}, c=({cx_p:.0f},{cy_p:.0f}), α={a_p:.2f}"
            line2 = f"GT: Unknown Wild Lens  ·  fy/fx={fy_p/max(1.0,fx_p):.2f}  ·  {m['fps']:.0f} FPS"

        draw.text((x0 + 10, y0 + PH - 42), line1, fill=(140, 245, 230), font=_G["f_tel"])
        draw.text((x0 + 10, y0 + PH - 22), line2, fill=(235, 242, 248), font=_G["f_badge"])

    return np.asarray(pil_im, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out-mp4", type=Path, default=Path("/Users/zhuqianyu/selfguage/paper/demos/soma4d_s4500_multicam_reproj_demo.mp4"))
    ap.add_argument("--out-grid", type=Path, default=Path("/Users/zhuqianyu/selfguage/paper/demos/soma4d_s4500_multicam_reproj_preview.png"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    z = np.load(args.npz, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    step_val = int(z["step"])
    data = {k: z[k] for k in z.files if k not in ("meta_json", "step", "faces_L", "faces_R")}
    T = int(data[f"{meta[0]['key']}_rgb_u8"].shape[0])
    print(f"[RenderMultiCam] Loaded {len(meta)} cameras x {T} frames (step={step_val}) in {time.time()-t0:.1f}s", flush=True)

    payload = {
        "meta": meta,
        "step": step_val,
        "faces_L": z["faces_L"],
        "faces_R": z["faces_R"],
        "data": data,
    }

    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Prefer imageio_ffmpeg H.264 (clean, small ~6-10 MB, universal QuickTime/PPT/Chrome playback)
    ff_proc = None
    writer = None
    try:
        import subprocess
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1620x1080", "-pix_fmt", "rgb24", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(args.out_mp4),
        ]
        ff_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        print(f"[RenderMultiCam] Encoding H.264 via {ffmpeg_exe}", flush=True)
    except Exception as e:
        print(f"[RenderMultiCam] imageio_ffmpeg fallback to cv2 ({e})", flush=True)
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(str(args.out_mp4), fourcc, 30.0, (1620, 1080))
        if not writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(args.out_mp4), fourcc, 30.0, (1620, 1080))

    preview_frame = None
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(payload,)) as ex:
        for t, frame_rgb in enumerate(ex.map(_render_frame, range(T), chunksize=8)):
            if ff_proc is not None and ff_proc.stdin is not None:
                ff_proc.stdin.write(np.ascontiguousarray(frame_rgb).tobytes())
            elif writer is not None:
                writer.write(frame_rgb[:, :, ::-1])
            if t == 120:
                preview_frame = frame_rgb
            if (t + 1) % 60 == 0 or t == T - 1:
                print(f"[RenderMultiCam] {t+1}/{T} frames ({time.time()-t0:.1f}s)", flush=True)
    if ff_proc is not None:
        if ff_proc.stdin is not None:
            ff_proc.stdin.close()
        ff_proc.wait()
    if writer is not None:
        writer.release()

    if preview_frame is not None:
        Image.fromarray(preview_frame).save(args.out_grid)
    print(f"[RenderMultiCam] Done -> {args.out_mp4} ({args.out_mp4.stat().st_size/1e6:.2f} MB) & {args.out_grid}", flush=True)


if __name__ == "__main__":
    main()
