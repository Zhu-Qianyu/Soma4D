#!/usr/bin/env python3
"""Visual & Numerical Forensic Diagnostics for 10k-Step HandD4RT (`exp3_v1_10k`).

Pure PIL + NumPy high-resolution renderer (zero matplotlib dependency!):
1. `vis_1_typical_frames.png`: Median (P50) frames across H2O, HOT3D, ARCTIC, ACE
   (Full 256x256 RGB + Zoomed Hand Crop + Front 3D X-Y + Top-Down Optical Depth X-Z).
2. `vis_2_failure_modes.png`: Hard / Failure frames (P95) across H2O, HOT3D, ARCTIC, ACE.
3. `vis_3_error_breakdown.png`: Quantitative bar & scatter breakdown (Lateral XY vs Depth Z, Median vs Mean vs P90, Hand px size vs RR).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.dataset import HandD4RTClipDataset
from hand_d4rt.hand_d4rt import HandD4RT, HandD4RTConfig, OPENPOSE21_PARENTS, unify_mano_wrist_2d_3d


BONES = [(OPENPOSE21_PARENTS[j], j) for j in range(1, 21)]


def axis_angle_to_matrix_np(aa: torch.Tensor) -> torch.Tensor:
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    axis = aa / angle
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zeros = torch.zeros_like(x)
    K = torch.stack([zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=-1).reshape(*aa.shape[:-1], 3, 3)
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(K)
    s = torch.sin(angle).unsqueeze(-1)
    c = torch.cos(angle).unsqueeze(-1)
    return eye + s * K + (1.0 - c) * (K @ K)


def compute_pa_single(jp: np.ndarray, jg: np.ndarray) -> float:
    pc = jp - jp.mean(axis=0, keepdims=True)
    gc = jg - jg.mean(axis=0, keepdims=True)
    H = pc.T @ gc / 21.0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    var_p = max((pc ** 2).sum() / 21.0, 1e-10)
    sc = np.trace(np.diag(S) @ D) / var_p
    aligned = sc * (pc @ R.T)
    return float(np.linalg.norm(aligned - gc, axis=-1).mean() * 1000.0)


def _draw_skeleton_pil(
    draw: ImageDraw.ImageDraw,
    pts_xy: np.ndarray,
    color: tuple[int, int, int],
    lw: int = 3,
    r_joint: int = 4,
    dashed: bool = False,
) -> None:
    for p, c in BONES:
        x0, y0 = float(pts_xy[p, 0]), float(pts_xy[p, 1])
        x1, y1 = float(pts_xy[c, 0]), float(pts_xy[c, 1])
        if dashed:
            for k in (0.0, 0.4, 0.8):
                xa = x0 + (x1 - x0) * k
                ya = y0 + (y1 - y0) * k
                xb = x0 + (x1 - x0) * min(1.0, k + 0.22)
                yb = y0 + (y1 - y0) * min(1.0, k + 0.22)
                draw.line([(xa, ya), (xb, yb)], fill=color, width=lw)
        else:
            draw.line([(x0, y0), (x1, y1)], fill=color, width=lw)
    for j in range(21):
        cx, cy = float(pts_xy[j, 0]), float(pts_xy[j, 1])
        rad = r_joint + 2 if j == 0 else r_joint
        if j == 0:
            draw.rectangle([cx - rad, cy - rad, cx + rad, cy + rad], fill=color, outline=(255, 255, 255))
        else:
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=color)


def _render_rgb_tile(rgb01: np.ndarray, uv_g: np.ndarray, uv_q: np.ndarray, uv_m: np.ndarray, zoom: bool) -> Image.Image:
    S = 360
    canvas = Image.new("RGB", (S, S), (22, 24, 30))
    rgb_u8 = (np.clip(rgb01, 0.0, 1.0) * 255.0).astype(np.uint8)
    im_raw = Image.fromarray(rgb_u8)

    if not zoom:
        # Map [-24, 279] -> [0, S] so off-screen joints up to 24px beyond border are clearly visible!
        lo, hi = -24.0, 279.0
        span = hi - lo
        im_scaled = im_raw.resize((int(round(255.0 / span * S)), int(round(255.0 / span * S))), Image.BILINEAR)
        ox = int(round((0.0 - lo) / span * S))
        oy = int(round((0.0 - lo) / span * S))
        canvas.paste(im_scaled, (ox, oy))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([ox, oy, ox + im_scaled.width, oy + im_scaled.height], outline=(255, 230, 80), width=2)

        def map_pt(uv: np.ndarray) -> np.ndarray:
            return (uv - lo) / span * S
    else:
        all_u = np.concatenate([np.clip(uv_g[:, 0], -20, 275), np.clip(uv_m[:, 0], -20, 275)])
        all_v = np.concatenate([np.clip(uv_g[:, 1], -20, 275), np.clip(uv_m[:, 1], -20, 275)])
        cx = 0.5 * (all_u.min() + all_u.max())
        cy = 0.5 * (all_v.min() + all_v.max())
        half = max(26.0, 0.65 * max(all_u.max() - all_u.min(), all_v.max() - all_v.min()) + 12.0)
        x0, x1 = cx - half, cx + half
        y0, y1 = cy - half, cy + half

        # Nearest-neighbor upscale so we see exact 256x256 pixel blocks!
        pad = 40
        padded = np.pad(rgb_u8, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=25)
        ix0 = max(0, int(round(x0 + pad)))
        iy0 = max(0, int(round(y0 + pad)))
        ix1 = min(padded.shape[1], int(round(x1 + pad)))
        iy1 = min(padded.shape[0], int(round(y1 + pad)))
        crop = Image.fromarray(padded[iy0:iy1, ix0:ix1]).resize((S, S), Image.NEAREST)
        canvas.paste(crop, (0, 0))
        draw = ImageDraw.Draw(canvas)

        def map_pt(uv: np.ndarray) -> np.ndarray:
            out = np.empty_like(uv)
            out[:, 0] = (uv[:, 0] + pad - ix0) / max(ix1 - ix0, 1) * S
            out[:, 1] = (uv[:, 1] + pad - iy0) / max(iy1 - iy0, 1) * S
            return out

    _draw_skeleton_pil(draw, map_pt(uv_g), (0, 230, 118), lw=4, r_joint=4, dashed=False)
    _draw_skeleton_pil(draw, map_pt(uv_q), (0, 215, 255), lw=2, r_joint=3, dashed=True)
    _draw_skeleton_pil(draw, map_pt(uv_m), (255, 75, 75), lw=3, r_joint=4, dashed=False)
    return canvas


def _render_3d_tile(jg: np.ndarray, jq: np.ndarray, jp: np.ndarray, dims: tuple[int, int], invert_y: bool) -> Image.Image:
    S = 360
    canvas = Image.new("RGB", (S, S), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    d0, d1 = dims
    all_pts = np.concatenate([jg[:, [d0, d1]], jq[:, [d0, d1]], jp[:, [d0, d1]]], axis=0)
    c0 = 0.5 * (all_pts[:, 0].min() + all_pts[:, 0].max())
    c1 = 0.5 * (all_pts[:, 1].min() + all_pts[:, 1].max())
    half = max(65.0, 0.58 * max(all_pts[:, 0].max() - all_pts[:, 0].min(), all_pts[:, 1].max() - all_pts[:, 1].min()) + 22.0)

    # Grid lines every 50 mm
    for g in range(-1500, 3500, 50):
        gx = (g - (c0 - half)) / (2 * half) * (S - 40) + 20
        if 20 <= gx <= S - 20:
            draw.line([(gx, 20), (gx, S - 20)], fill=(226, 232, 240), width=1)
        gy_raw = (g - (c1 - half)) / (2 * half)
        gy = ((1.0 - gy_raw) if not invert_y else gy_raw) * (S - 40) + 20
        if 20 <= gy <= S - 20:
            draw.line([(20, gy), (S - 20, gy)], fill=(226, 232, 240), width=1)
            if g % 100 == 0:
                draw.text((24, max(20, int(gy) - 12)), f"{g}mm", fill=(120, 130, 145))

    draw.rectangle([20, 20, S - 20, S - 20], outline=(180, 190, 205), width=2)

    def map_3d(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((21, 2), dtype=np.float32)
        out[:, 0] = (arr[:, d0] - (c0 - half)) / (2 * half) * (S - 40) + 20
        ny = (arr[:, d1] - (c1 - half)) / (2 * half)
        out[:, 1] = (ny if invert_y else (1.0 - ny)) * (S - 40) + 20
        return out

    _draw_skeleton_pil(draw, map_3d(jg), (0, 165, 80), lw=4, r_joint=4, dashed=False)
    _draw_skeleton_pil(draw, map_3d(jq), (0, 160, 235), lw=2, r_joint=3, dashed=True)
    _draw_skeleton_pil(draw, map_3d(jp), (235, 40, 55), lw=3, r_joint=4, dashed=False)
    return canvas


def _assemble_4x4_grid(sample_dict: dict[str, dict[str, Any]], header_title: str, out_path: Path) -> None:
    tile_s = 360
    hdr_h = 68
    row_hdr = 44
    W_tot = 4 * tile_s + 5 * 16
    H_tot = hdr_h + 4 * (tile_s + row_hdr + 14) + 16
    page = Image.new("RGB", (W_tot, H_tot), (255, 255, 255))
    draw = ImageDraw.Draw(page)

    draw.rectangle([0, 0, W_tot, hdr_h], fill=(30, 41, 59))
    draw.text((20, 14), header_title, fill=(255, 255, 255))
    draw.text((20, 40), "Legend:  [GREEN Solid] = Ground Truth   |   [CYAN Dashed] = Raw D4RT Query   |   [RED Solid] = Unified MANO   (Square = Wrist Joint 0)", fill=(186, 230, 253))

    for row, ds in enumerate(("h2o", "hot3d", "arctic", "ace")):
        r = sample_dict[ds]
        y_top = hdr_h + 12 + row * (tile_s + row_hdr + 14)

        t0 = _render_rgb_tile(r["rgb"], r["uv_g"], r["uv_q"], r["uv_m"], zoom=False)
        t1 = _render_rgb_tile(r["rgb"], r["uv_g"], r["uv_q"], r["uv_m"], zoom=True)
        t2 = _render_3d_tile(r["jg"], r["jq"], r["jp"], dims=(0, 1), invert_y=True)
        t3 = _render_3d_tile(r["jg"], r["jq"], r["jp"], dims=(0, 2), invert_y=False)

        caps = [
            f"{ds.upper()} Full 256px (t={r['t']}, in={r['n_in']}/21, box={r['bbox_px']:.0f}px) | 2D(q/m)={r['err_2d_q']:.1f}/{r['err_2d_m']:.1f}px",
            f"Zoomed 256px Pixels | PA={r['pa_mm']:.1f}mm | Local RR={r['rr_mm']:.1f}mm",
            f"3D Front (X-Y mm) | Lateral Err={r['err_xy']:.1f}mm (|dX|={r['err_x']:.1f}, |dY|={r['err_y']:.1f})",
            f"Top-Down Depth (X-Z mm) | Total 3D={r['err_3d']:.1f}mm | Depth |dZ|={r['err_z']:.1f}mm!",
        ]
        for col, (tile, cap) in enumerate(zip([t0, t1, t2, t3], caps)):
            x_left = 16 + col * (tile_s + 16)
            bg_col = (254, 226, 226) if (col == 3 and r["err_z"] > 35.0) else (241, 245, 249)
            txt_col = (153, 27, 27) if (col == 3 and r["err_z"] > 35.0) else (15, 23, 42)
            draw.rectangle([x_left, y_top, x_left + tile_s, y_top + row_hdr - 4], fill=bg_col)
            draw.text((x_left + 8, y_top + 12), cap, fill=txt_col)
            page.paste(tile, (x_left, y_top + row_hdr))

    page.save(out_path)


def _render_breakdown_charts(summary_stats: dict[str, Any], all_records_by_ds: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    W_tot, H_tot = 1560, 520
    img = Image.new("RGB", (W_tot, H_tot), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W_tot, 52], fill=(30, 41, 59))
    draw.text((20, 18), "HandD4RT (Pure V1 10k) — Quantitative Forensic Error Anatomy Across H2O, HOT3D, ARCTIC (s10), & ACE (OOD)", fill=(255, 255, 255))

    ds_list = ["h2o", "hot3d", "arctic"]  # Plot in-domain/holdout on clean 0..100mm scale + annotate ACE!

    # Panel A (Left): Total 3D vs Depth |dZ| vs Lateral XY vs RR vs PA (0..80 mm scale)
    xA0, yA0, wA, hA = 60, 95, 430, 350
    draw.text((xA0, 68), "A. Where is the 3D error? (Depth |dZ| vs Lateral XY vs Local Pose)", fill=(15, 23, 42))
    draw.rectangle([xA0, yA0, xA0 + wA, yA0 + hA], outline=(180, 190, 205), width=2)
    max_yA = 75.0
    for gv in range(0, 76, 15):
        gy = yA0 + hA - int(gv / max_yA * hA)
        draw.line([(xA0, gy), (xA0 + wA, gy)], fill=(226, 232, 240), width=1)
        draw.text((xA0 - 38, gy - 6), f"{gv}mm", fill=(100, 116, 139))

    series_A = [
        ("mean_3d_mm", "Total 3D", (55, 71, 79)),
        ("depth_Z_abs_mm", "Depth |dZ|", (229, 57, 53)),
        ("lateral_XY_mm", "Lateral XY", (30, 136, 229)),
        ("RR_local_mm", "Local RR", (251, 140, 0)),
        ("PA_shape_mm", "PA-MPJPE", (67, 160, 71)),
    ]
    for lx, (_, lab, col) in enumerate(series_A):
        bx = xA0 + 8 + lx * 84
        draw.rectangle([bx, yA0 + 10, bx + 12, yA0 + 22], fill=col)
        draw.text((bx + 15, yA0 + 10), lab, fill=(30, 41, 59))

    for di, ds in enumerate(ds_list):
        gx_base = xA0 + 28 + di * 138
        st = summary_stats["datasets"][ds]
        for si, (k, _, col) in enumerate(series_A):
            val = float(st[k])
            bh = min(hA - 35, int(val / max_yA * hA))
            bx0 = gx_base + si * 21
            draw.rectangle([bx0, yA0 + hA - bh, bx0 + 17, yA0 + hA], fill=col)
            draw.text((bx0, yA0 + hA - bh - 14), f"{val:.0f}", fill=col)
        draw.text((gx_base + 24, yA0 + hA + 10), ds.upper(), fill=(15, 23, 42))

    # Panel B (Middle): Full-In Median (P50) vs Mean vs P90 Outliers (0..115 mm scale)
    xB0, yB0, wB, hB = 565, 95, 430, 350
    draw.text((xB0, 68), "B. Bulk Accuracy vs Long-Tail Outliers (Median P50 vs Mean vs P90)", fill=(15, 23, 42))
    draw.rectangle([xB0, yB0, xB0 + wB, yB0 + hB], outline=(180, 190, 205), width=2)
    max_yB = 115.0
    for gv in range(0, 116, 25):
        gy = yB0 + hB - int(gv / max_yB * hB)
        draw.line([(xB0, gy), (xB0 + wB, gy)], fill=(226, 232, 240), width=1)
        draw.text((xB0 - 40, gy - 6), f"{gv}mm", fill=(100, 116, 139))

    series_B = [
        ("full_in_median_3d_mm", "In-Frame P50", (46, 125, 50)),
        ("median_p50_3d_mm", "All P50", (102, 187, 106)),
        ("mean_3d_mm", "All Mean", (255, 152, 0)),
        ("p90_3d_mm", "P90 Tail", (239, 83, 80)),
    ]
    for lx, (_, lab, col) in enumerate(series_B):
        bx = xB0 + 10 + lx * 104
        draw.rectangle([bx, yB0 + 10, bx + 12, yB0 + 22], fill=col)
        draw.text((bx + 15, yB0 + 10), lab, fill=(30, 41, 59))

    for di, ds in enumerate(ds_list):
        gx_base = xB0 + 30 + di * 138
        st = summary_stats["datasets"][ds]
        for si, (k, _, col) in enumerate(series_B):
            val = float(st[k])
            bh = min(hB - 35, int(val / max_yB * hB))
            bx0 = gx_base + si * 25
            draw.rectangle([bx0, yB0 + hB - bh, bx0 + 20, yB0 + hB], fill=col)
            draw.text((bx0, yB0 + hB - bh - 14), f"{val:.0f}", fill=col)
        draw.text((gx_base + 24, yB0 + hB + 10), ds.upper(), fill=(15, 23, 42))

    # Panel C (Right): Hand Pixel Box Size inside 256x256 vs Root-Relative Error RR (mm)
    xC0, yC0, wC, hC = 1070, 95, 450, 350
    draw.text((xC0, 68), "C. Hand Pixel Resolution in 256x256 (px) vs Local Pose Error RR (mm)", fill=(15, 23, 42))
    draw.rectangle([xC0, yC0, xC0 + wC, yC0 + hC], outline=(180, 190, 205), width=2)
    max_xC, max_yC = 140.0, 65.0
    for gv in range(0, 66, 15):
        gy = yC0 + hC - int(gv / max_yC * hC)
        draw.line([(xC0, gy), (xC0 + wC, gy)], fill=(226, 232, 240), width=1)
        draw.text((xC0 - 38, gy - 6), f"{gv}mm", fill=(100, 116, 139))
    for gx_v in range(20, 141, 20):
        gx = xC0 + int(gx_v / max_xC * wC)
        draw.line([(gx, yC0), (gx, yC0 + hC)], fill=(226, 232, 240), width=1)
        draw.text((gx - 12, yC0 + hC + 8), f"{gx_v}px", fill=(100, 116, 139))

    cols_C = {"h2o": (30, 136, 229), "hot3d": (67, 160, 71), "arctic": (251, 140, 0)}
    for li, ds in enumerate(("h2o", "hot3d", "arctic")):
        col = cols_C[ds]
        avg_b = summary_stats["datasets"][ds]["mean_hand_bbox_px_in_256"]
        draw.rectangle([xC0 + 14, yC0 + 12 + li * 18, xC0 + 26, yC0 + 24 + li * 18], fill=col)
        draw.text((xC0 + 32, yC0 + 12 + li * 18), f"{ds.upper()} (mean hand width = {avg_b} px in 256x256)", fill=(30, 41, 59))
        for r in all_records_by_ds[ds][::2]:
            if r["bbox_px"] <= 4:
                continue
            px = xC0 + int(min(max_xC, r["bbox_px"]) / max_xC * wC)
            py = yC0 + hC - int(min(max_yC, r["rr_mm"]) / max_yC * hC)
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=col)

    ace_st = summary_stats["datasets"]["ace"]
    draw.text(
        (60, 480),
        f"Note on Zero-Shot ACE (OOD Ultra-Wide fx=100px): Mean 3D={ace_st['mean_3d_mm']}mm (Depth |dZ|={ace_st['depth_Z_abs_mm']}mm, Lateral XY={ace_st['lateral_XY_mm']}mm, PA={ace_st['PA_shape_mm']}mm, Mean Hand Box={ace_st['mean_hand_bbox_px_in_256']}px).",
        fill=(153, 27, 27),
    )
    img.save(out_path)


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = "/global/scratch/users/ghr/zqy/fe2_data"
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    ckpt_p = "/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp3_v1_10k/ckpt_latest.pt"
    out_dir = Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp3_v1_10k/vis_diag")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = HandD4RTConfig(mano_dir=mano_dir, use_grad_ckpt=False)
    model = HandD4RT(cfg).to(device)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["ema_model"], strict=True)
    model.eval()
    print(f"[Diag] Loaded exp3_v1_10k EMA @ step={ck['step']} on {device}", flush=True)

    # 1. Check GT MANO layer anatomical regressor consistency against `J_cam` in fe2_data!
    mano_reg_diffs: dict[str, float] = {}
    for ds in ("h2o", "hot3d", "arctic"):
        npz_files = sorted((Path(data_root) / ds / "units").glob("*.npz"))[:3]
        diffs = []
        for nf in npz_files:
            z = np.load(nf)
            if "go" in z and "hp_R" in z and "betas" in z:
                hv = z["hand_valid"]
                if not hv.any():
                    continue
                go = torch.from_numpy(z["go"]).float()
                gR = axis_angle_to_matrix_np(go) if (go.shape[-1] == 3 and go.ndim == 3) else go.reshape(go.shape[0], 2, 3, 3)
                hp_raw = torch.from_numpy(z["hp_R"]).float()
                hp = axis_angle_to_matrix_np(hp_raw) if hp_raw.shape[-1] == 3 and hp_raw.ndim == 4 else hp_raw.reshape(go.shape[0], 2, 15, 3, 3)
                bt = torch.from_numpy(z["betas"]).float().unsqueeze(0).expand(go.shape[0], 2, 10)
                jm = model.mano.cpu()(gR, hp, bt).numpy()
                jg = z["J_cam"]
                d_local = np.linalg.norm((jm - jm[..., 0:1, :]) - (jg - jg[..., 0:1, :]), axis=-1)[hv] * 1000.0
                diffs.append(float(d_local.mean()))
        if diffs:
            mano_reg_diffs[ds] = round(float(np.mean(diffs)), 2)
    model.to(device)
    print(f"[Diag] MANO Layer Regressor vs fe2_data GT J_cam local discrepancy (mm): {mano_reg_diffs}", flush=True)

    summary_stats: dict[str, Any] = {"mano_regressor_floor_mm": mano_reg_diffs, "datasets": {}}
    typical_samples: dict[str, dict[str, Any]] = {}
    worst_samples: dict[str, dict[str, Any]] = {}
    all_records_by_ds: dict[str, list[dict[str, Any]]] = {}

    H, W = 256, 256
    for ds in ("h2o", "hot3d", "arctic", "ace"):
        sp = "holdout" if ds in ("h2o", "hot3d", "arctic") else "val"
        eval_ds = HandD4RTClipDataset(
            data_root=data_root, split=sp, virtual_size=16, datasets_weights={ds: 1.0}, fov_aug=False, seed=777
        )

        recs: list[dict[str, Any]] = []
        fx_errs, fy_errs, cx_biases, cy_biases = [], [], [], []
        oracle_K_3d_list = []

        for idx in range(16):
            item = eval_ds[idx]
            batch = torch.utils.data.default_collate([item])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(
                    video=batch["video"].to(device),
                    aspect_ratio=batch["aspect_ratio"].to(device),
                    ref_cam_idx=0,
                )

            K_gt = batch["K_gt"][0].numpy()
            K_pr = pred["K_px"][0].cpu().numpy()
            fx_errs.append(abs(K_pr[0, 0] - K_gt[0, 0]) / max(K_gt[0, 0], 1.0) * 100.0)
            fy_errs.append(abs(K_pr[1, 1] - K_gt[1, 1]) / max(K_gt[1, 1], 1.0) * 100.0)
            cx_biases.append(abs(K_pr[0, 2] - K_gt[0, 2]))
            cy_biases.append(abs(K_pr[1, 2] - K_gt[1, 2]))

            j_vis = torch.sigmoid(pred["query_vis_logits"])
            hand_prob = torch.sigmoid(pred["hand_exist_logits"])
            wj = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
            t_w_oracleK = unify_mano_wrist_2d_3d(
                pred["mano_xyz_local"], pred["query_xyz_cam"], pred["query_uv"],
                batch["K_gt"].to(device).float(), wj, (H, W)
            )
            j_cam_oracleK = (pred["mano_xyz_local"] + t_w_oracleK.unsqueeze(-2))[0].cpu().numpy()

            J_gt = batch["J_cam_gt"][0].numpy()
            hv = batch["hand_valid"][0].numpy()
            J_pr = pred["mano_xyz_cam"][0].cpu().numpy()
            J_qr = pred["query_xyz_cam"][0].cpu().numpy()
            uv_q = pred["query_uv"][0].cpu().numpy() * 255.0
            uv_m = pred["mano_uv"][0].cpu().numpy() * 255.0
            vid = batch["video"][0].numpy()

            for t in range(32):
                for s in range(2):
                    if not hv[t, s]:
                        continue
                    jg = J_gt[t, s]
                    jp = J_pr[t, s]
                    jq = J_qr[t, s]
                    j_ok = j_cam_oracleK[t, s]

                    zs = np.maximum(jg[:, 2], 0.05)
                    ug = K_gt[0, 0] * (jg[:, 0] / zs) + K_gt[0, 2]
                    vg = K_gt[1, 1] * (jg[:, 1] / zs) + K_gt[1, 2]
                    uv_g = np.stack([ug, vg], axis=-1)
                    in_frame = (ug >= 0) & (ug <= 255) & (vg >= 0) & (vg <= 255) & (jg[:, 2] > 0.08)
                    n_in = int(in_frame.sum())

                    diff = (jp - jg) * 1000.0
                    err_3d = float(np.linalg.norm(diff, axis=-1).mean())
                    err_q3d = float(np.linalg.norm((jq - jg) * 1000.0, axis=-1).mean())
                    err_ok3d = float(np.linalg.norm((j_ok - jg) * 1000.0, axis=-1).mean())
                    err_x = float(np.abs(diff[:, 0]).mean())
                    err_y = float(np.abs(diff[:, 1]).mean())
                    err_xy = float(np.linalg.norm(diff[:, :2], axis=-1).mean())
                    err_z = float(np.abs(diff[:, 2]).mean())
                    signed_dz = float(diff[:, 2].mean())

                    wrist_diff = diff[0]
                    wrist_3d = float(np.linalg.norm(wrist_diff))
                    wrist_z = float(abs(wrist_diff[2]))

                    rr_mm = float(np.linalg.norm(((jp - jp[0:1]) - (jg - jg[0:1])) * 1000.0, axis=-1).mean())
                    pa_mm = compute_pa_single(jp, jg)

                    len_g = np.linalg.norm(jg[1:] - jg[list(OPENPOSE21_PARENTS)[1:]], axis=-1).sum()
                    len_p = np.linalg.norm(jp[1:] - jp[list(OPENPOSE21_PARENTS)[1:]], axis=-1).sum()
                    len_q = np.linalg.norm(jq[1:] - jq[list(OPENPOSE21_PARENTS)[1:]], axis=-1).sum()
                    bone_scale_pct = float((len_p / max(len_g, 1e-4) - 1.0) * 100.0)
                    q_bone_scale_pct = float((len_q / max(len_g, 1e-4) - 1.0) * 100.0)

                    err_2d_m = float(np.linalg.norm(uv_m[t, s] - uv_g, axis=-1)[in_frame].mean()) if n_in > 0 else 0.0
                    err_2d_q = float(np.linalg.norm(uv_q[t, s] - uv_g, axis=-1)[in_frame].mean()) if n_in > 0 else 0.0
                    bbox_px = float(max(ug.max() - ug.min(), vg.max() - vg.min())) if n_in >= 5 else 0.0

                    oracle_K_3d_list.append(err_ok3d)
                    recs.append({
                        "clip": idx, "unit_id": item["unit_id"], "t": t, "side": s, "n_in": n_in,
                        "err_3d": err_3d, "err_q3d": err_q3d, "err_ok3d": err_ok3d,
                        "err_x": err_x, "err_y": err_y, "err_xy": err_xy, "err_z": err_z, "signed_dz": signed_dz,
                        "wrist_3d": wrist_3d, "wrist_z": wrist_z, "rr_mm": rr_mm, "pa_mm": pa_mm,
                        "bone_scale_pct": bone_scale_pct, "q_bone_scale_pct": q_bone_scale_pct,
                        "err_2d_m": err_2d_m, "err_2d_q": err_2d_q, "bbox_px": bbox_px,
                        "rgb": np.transpose(vid[t], (1, 2, 0)),
                        "uv_g": uv_g, "uv_m": uv_m[t, s], "uv_q": uv_q[t, s],
                        "jg": jg * 1000.0, "jp": jp * 1000.0, "jq": jq * 1000.0,
                    })

        all_records_by_ds[ds] = recs
        e3 = np.array([r["err_3d"] for r in recs])
        in_recs = [r for r in recs if r["n_in"] == 21]
        e3_in = np.array([r["err_3d"] for r in in_recs]) if in_recs else e3

        sorted_in = sorted(in_recs if in_recs else recs, key=lambda r: r["err_3d"])
        typical_samples[ds] = sorted_in[len(sorted_in) // 2]
        sorted_all = sorted(recs, key=lambda r: r["err_3d"])
        worst_samples[ds] = sorted_all[min(len(sorted_all) - 1, int(len(sorted_all) * 0.95))]

        st = {
            "N_hands": len(recs),
            "N_full_in": len(in_recs),
            "mean_3d_mm": round(float(e3.mean()), 2),
            "query_raw_3d_mm": round(float(np.mean([r["err_q3d"] for r in recs])), 2),
            "oracle_K_3d_mm": round(float(np.mean(oracle_K_3d_list)), 2),
            "p25_3d_mm": round(float(np.percentile(e3, 25)), 2),
            "median_p50_3d_mm": round(float(np.percentile(e3, 50)), 2),
            "p90_3d_mm": round(float(np.percentile(e3, 90)), 2),
            "p95_3d_mm": round(float(np.percentile(e3, 95)), 2),
            "max_3d_mm": round(float(e3.max()), 2),
            "full_in_mean_3d_mm": round(float(e3_in.mean()), 2),
            "full_in_median_3d_mm": round(float(np.percentile(e3_in, 50)), 2),
            "lateral_XY_mm": round(float(np.mean([r["err_xy"] for r in recs])), 2),
            "depth_Z_abs_mm": round(float(np.mean([r["err_z"] for r in recs])), 2),
            "depth_Z_signed_bias_mm": round(float(np.mean([r["signed_dz"] for r in recs])), 2),
            "wrist_3d_mm": round(float(np.mean([r["wrist_3d"] for r in recs])), 2),
            "wrist_Z_mm": round(float(np.mean([r["wrist_z"] for r in recs])), 2),
            "RR_local_mm": round(float(np.mean([r["rr_mm"] for r in recs])), 2),
            "PA_shape_mm": round(float(np.mean([r["pa_mm"] for r in recs])), 2),
            "mano_bone_len_bias_pct": round(float(np.mean([r["bone_scale_pct"] for r in recs])), 2),
            "d4rt_s045_bone_len_bias_pct": round(float(np.mean([r["q_bone_scale_pct"] for r in recs])), 2),
            "fx_err_pct": round(float(np.mean(fx_errs)), 2),
            "fy_err_pct": round(float(np.mean(fy_errs)), 2),
            "cx_bias_px": round(float(np.mean(cx_biases)), 2),
            "cy_bias_px": round(float(np.mean(cy_biases)), 2),
            "mean_hand_bbox_px_in_256": round(float(np.mean([r["bbox_px"] for r in in_recs])) if in_recs else 0.0, 1),
        }
        summary_stats["datasets"][ds] = st
        print(f"[Summary {ds.upper()}] {json.dumps(st)}", flush=True)

    (out_dir / "forensic_summary.json").write_text(json.dumps(summary_stats, indent=2))
    _assemble_4x4_grid(typical_samples, "HandD4RT (Pure V1 10k) — Typical Median (P50) Frames Across Datasets", out_dir / "vis_1_typical_frames.png")
    _assemble_4x4_grid(worst_samples, "HandD4RT (Pure V1 10k) — Hard / High-Error (P95) Failure Cases", out_dir / "vis_2_failure_modes.png")
    _render_breakdown_charts(summary_stats, all_records_by_ds, out_dir / "vis_3_error_breakdown.png")
    print(f"[Diag] Saved all 3 pure-PIL PNGs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
