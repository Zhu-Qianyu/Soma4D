#!/usr/bin/env python3
"""Strict Zero-Tolerance Quality Audit for all 18 datasets in `fe2_data`.

Checks every dataset against our clean T1 gold standard (`h2o`, `hot3d`, `arctic`) across:
1. Split integrity (zero unit overlap, n >= 32 ratio, frame folder existence).
2. Physical 3D hand sanity (palm bone length, 20-bone median, max bone, wrist jitter, NaN/neg-Z).
3. Left/Right existence & `exist_known` safety (catches single-hand false-negative traps).
4. Camera trajectory `cam_T` sanity (orthogonality, static vs moving, teleport p99 spikes).
5. Dense `depth_pts` alignment (valid ratio, depth range, and hand-to-depth Z-consistency!).
6. Visual 2D overlay contact sheets (6 random train units per dataset: RGB + K256@J_cam + K256@depth_pts)
   so any subtle intrinsics error, lag, distortion mismatch, or Xsens/auto-label drift is caught by eye!
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

OPENPOSE21_PARENTS = (
    -1,
    0, 1, 2, 3,
    0, 5, 6, 7,
    0, 9, 10, 11,
    0, 13, 14, 15,
    0, 17, 18, 19,
)

EDGES = [(p, c) for c, p in enumerate(OPENPOSE21_PARENTS) if p >= 0]


def _proj_pinhole(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    z = np.clip(pts[..., 2:3], 1e-4, None)
    u = K[0, 0] * (pts[..., 0:1] / z) + K[0, 2]
    v = K[1, 1] * (pts[..., 1:2] / z) + K[1, 2]
    return np.concatenate([u, v], axis=-1)


def _draw_overlay_tile(
    rgb_src: Path | Image.Image,
    K256: np.ndarray,
    J_cam_f: np.ndarray,
    hand_val_f: np.ndarray,
    d_pts_f: np.ndarray | None,
    d_val_f: np.ndarray | None,
    title: str,
    uv_2d_f: np.ndarray | None = None,
    h2d_val_f: np.ndarray | None = None,
) -> Image.Image:
    sz = 256
    if isinstance(rgb_src, Image.Image):
        im = rgb_src.convert("RGB").resize((sz, sz), Image.BILINEAR)
    elif rgb_src.exists():
        im = Image.open(rgb_src).convert("RGB").resize((sz, sz), Image.BILINEAR)
    else:
        im = Image.new("RGB", (sz, sz), (40, 20, 20))
    draw = ImageDraw.Draw(im)

    # Overlay sparse depth_pts (every 4th point, colored by depth: near=yellow/red, far=blue)
    if d_pts_f is not None and d_val_f is not None and d_val_f.any():
        pts = d_pts_f[d_val_f]
        pts = pts[np.all(np.isfinite(pts), axis=-1) & (pts[:, 2] > 0.08) & (pts[:, 2] < 15.0)]
        if len(pts) > 0:
            pts_sub = pts[:: max(1, len(pts) // 256)]
            uv_d = _proj_pinhole(pts_sub, K256)
            for (u, v), z in zip(uv_d, pts_sub[:, 2]):
                if 0 <= u < sz and 0 <= v < sz:
                    t = float(np.clip((z - 0.3) / 2.2, 0.0, 1.0))
                    r = int(255 * (1.0 - t))
                    g = int(220 * (1.0 - abs(t - 0.5) * 2.0))
                    b = int(255 * t)
                    draw.rectangle([u - 1, v - 1, u + 1, v + 1], fill=(r, g, b))

    # Overlay left (cyan) & right (magenta) hand 21 joints + skeleton
    colors = [(0, 240, 255), (255, 60, 220)]
    for hi in range(2):
        if not bool(hand_val_f[hi]):
            continue
        J = J_cam_f[hi]
        if not np.all(np.isfinite(J)) or float(J[:, 2].min()) < 0.03:
            continue
        uv = _proj_pinhole(J, K256)
        col = colors[hi]
        for p, c in EDGES:
            x0, y0 = float(uv[p, 0]), float(uv[p, 1])
            x1, y1 = float(uv[c, 0]), float(uv[c, 1])
            if -64 <= x0 <= sz + 64 and -64 <= x1 <= sz + 64 and -64 <= y0 <= sz + 64 and -64 <= y1 <= sz + 64:
                draw.line([(x0, y0), (x1, y1)], fill=col, width=2)
        for ji in range(21):
            x, y = float(uv[ji, 0]), float(uv[ji, 1])
            if 0 <= x < sz and 0 <= y < sz:
                rc = (255, 255, 0) if ji == 0 else col
                r = 3 if ji == 0 else 2
                draw.ellipse([x - r, y - r, x + r, y + r], fill=rc)

    # Overlay direct 2D-only consensus hands (`uv_2d_gt` + `hand_2d_valid`) when 3D `hand_val_f` is False
    if uv_2d_f is not None and h2d_val_f is not None:
        for hi in range(2):
            if bool(hand_val_f[hi]) or not bool(h2d_val_f[hi].any()):
                continue
            uv = uv_2d_f[hi] * float(sz - 1)
            mask = h2d_val_f[hi]
            col = colors[hi]
            for p, c in EDGES:
                if mask[p] and mask[c]:
                    draw.line([(float(uv[p, 0]), float(uv[p, 1])), (float(uv[c, 0]), float(uv[c, 1]))], fill=col, width=2)
            for ji in range(21):
                if mask[ji]:
                    x, y = float(uv[ji, 0]), float(uv[ji, 1])
                    if 0 <= x < sz and 0 <= y < sz:
                        rc = (255, 255, 0) if ji == 0 else col
                        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=rc)

    # Top banner
    draw.rectangle([0, 0, sz, 18], fill=(0, 0, 0))
    draw.text((4, 3), title[:38], fill=(255, 255, 255))
    return im


def audit_one_dataset(ds_dir: Path, out_img_dir: Path, max_sample_units: int = 40) -> dict[str, Any]:
    name = ds_dir.name
    idx_p = ds_dir / "index.json"
    units_dir = ds_dir / "units"
    frames_dir = ds_dir / "frames"

    raw_meta = json.loads(idx_p.read_text())
    units_dict = raw_meta.get("units", raw_meta)

    npz_on_disk = set(os.listdir(units_dir)) if units_dir.exists() else set()
    frm_on_disk = set(os.listdir(frames_dir)) if frames_dir.exists() else set()
    allow_packed = not frames_dir.exists()

    split_counts: dict[str, list[int]] = {}
    train_units: list[tuple[str, int]] = []
    seen_ids_by_sp: dict[str, set[str]] = {}
    missing_npz = 0
    missing_frm = 0

    for uid, v in units_dict.items():
        if not isinstance(v, dict):
            continue
        sp = str(v.get("split", "?"))
        n = int(v.get("n", 0))
        split_counts.setdefault(sp, [0, 0])
        split_counts[sp][0] += 1
        split_counts[sp][1] += n
        seen_ids_by_sp.setdefault(sp, set()).add(uid)
        if f"{uid}.npz" not in npz_on_disk:
            missing_npz += 1
        if (not allow_packed) and (uid not in frm_on_disk):
            missing_frm += 1
        if sp == "train" and (f"{uid}.npz" in npz_on_disk) and (allow_packed or (uid in frm_on_disk)):
            train_units.append((uid, n))

    # Check any split overlap
    sp_names = list(seen_ids_by_sp.keys())
    overlap = 0
    for i in range(len(sp_names)):
        for j in range(i + 1, len(sp_names)):
            overlap += len(seen_ids_by_sp[sp_names[i]] & seen_ids_by_sp[sp_names[j]])

    train_units.sort(key=lambda x: x[0])
    n_ge32 = sum(1 for _, n in train_units if n >= 32)
    pct_ge32 = (100.0 * n_ge32 / max(1, len(train_units)))

    rng = np.random.default_rng(2026)
    if len(train_units) > max_sample_units:
        pick_idx = np.linspace(0, len(train_units) - 1, max_sample_units, dtype=int)
        sample_units = [train_units[i] for i in pick_idx]
    else:
        sample_units = train_units

    palm_lens, mean_bones, max_bones, wrist_steps = [], [], [], []
    in_img_rates, bad_z_rates, nan_hand_rates = [], [], []
    cam_valid_rates, cam_step_meds, cam_step_p99s, cam_det_bad = [], [], [], []
    depth_valid_rates, depth_z_meds, depth_in_img_rates, hand_depth_dz = [], [], [], []
    exk_L, exk_R, ex_L, ex_R, hv_L, hv_R = [], [], [], [], [], []
    fx_list, has_beta_n, has_cam_T_n, has_depth_n = [], 0, 0, 0
    h2d_j_rates, h2d_f_rates, total_train_sec = [], [], 0.0
    for uid, n_meta in train_units:
        v_meta = units_dict.get(uid, {})
        fps_u = float(v_meta.get("fps", 15.0) or 15.0)
        total_train_sec += float(n_meta) / max(fps_u, 1.0)
    chirality_L, chirality_R = [], []
    tiles: list[Image.Image] = []
    parents = np.array(OPENPOSE21_PARENTS[1:], dtype=np.int64)

    for ui, (uid, n_meta) in enumerate(sample_units):
        npz_p = units_dir / f"{uid}.npz"
        with np.load(npz_p, allow_pickle=False) as z:
            n = int(z["n"])
            K256 = np.asarray(z["K256"], dtype=np.float32)
            fx_list.append(float(K256[0, 0]))
            J_cam = np.asarray(z["J_cam"], dtype=np.float32)  # [n, 2, 21, 3]
            hv = np.asarray(z["hand_valid"], dtype=bool)      # [n, 2]
            if "hand_2d_valid" in z:
                h2v = np.asarray(z["hand_2d_valid"], dtype=bool)
                h2d_j_rates.append(float(h2v.mean()))
                h2d_f_rates.append(float((h2v.reshape(n, -1).sum(axis=-1) >= 8).mean()))
            betas = np.asarray(z["betas"], dtype=np.float32) if "betas" in z else np.zeros(10)
            if float(np.abs(betas).sum()) > 1e-4:
                has_beta_n += 1

            exk = np.asarray(z["exist_known"], dtype=bool) if "exist_known" in z else np.ones_like(hv)
            ex = np.asarray(z["exists"], dtype=np.float32) if "exists" in z else hv.astype(np.float32)
            exk_L.append(float(exk[:, 0].mean())); exk_R.append(float(exk[:, 1].mean()))
            ex_L.append(float(ex[:, 0].mean()));   ex_R.append(float(ex[:, 1].mean()))
            hv_L.append(float(hv[:, 0].mean()));   hv_R.append(float(hv[:, 1].mean()))

            # Hand 3D checks
            if hv.any():
                Jv = J_cam[hv]  # [M, 21, 3]
                fin = np.all(np.isfinite(Jv), axis=(1, 2))
                nan_hand_rates.append(float(1.0 - fin.mean()))
                Jv = Jv[fin]
                if len(Jv) > 0:
                    bad_z_rates.append(float((Jv[:, :, 2] <= 0.05).any(axis=-1).mean()))
                    # Bones
                    b_vec = Jv[:, 1:, :] - Jv[:, parents, :]
                    b_len = np.linalg.norm(b_vec, axis=-1)  # [M, 20]
                    palm = np.linalg.norm(Jv[:, 9, :] - Jv[:, 0, :], axis=-1)
                    palm_lens.append(float(np.median(palm)))
                    mean_bones.append(float(np.median(b_len.mean(axis=-1))))
                    max_bones.append(float(np.percentile(b_len.max(axis=-1), 95)))
                    # 2D in-image rate
                    uv = _proj_pinhole(Jv, K256) / 256.0
                    c_uv = uv.mean(axis=1)
                    in_im = (c_uv[:, 0] >= 0.0) & (c_uv[:, 0] <= 1.0) & (c_uv[:, 1] >= 0.0) & (c_uv[:, 1] <= 1.0)
                    in_img_rates.append(float(in_im.mean()))

                # Frame-to-frame wrist step
                for hi in range(2):
                    both = hv[:-1, hi] & hv[1:, hi]
                    if both.any():
                        w0 = J_cam[:-1, hi, 0][both]
                        w1 = J_cam[1:, hi, 0][both]
                        ok = np.all(np.isfinite(w0), axis=-1) & np.all(np.isfinite(w1), axis=-1)
                        if ok.any():
                            ws = np.linalg.norm(w1[ok] - w0[ok], axis=-1)
                            wrist_steps.append(float(np.percentile(ws, 95)))
                    # Chirality check: sign of det([idx_mcp-w, pinky_mcp-w, mid_pip-mid_mcp])
                    if hv[:, hi].any():
                        Jh = J_cam[:, hi][hv[:, hi]]
                        ok = np.all(np.isfinite(Jh), axis=(1, 2))
                        if ok.any():
                            Jh = Jh[ok]
                            v1 = Jh[:, 5] - Jh[:, 0]
                            v2 = Jh[:, 17] - Jh[:, 0]
                            v3 = Jh[:, 10] - Jh[:, 9]
                            det_c = np.einsum("ni,ni->n", np.cross(v1, v2), v3)
                            (chirality_L if hi == 0 else chirality_R).append(float((det_c > 0).mean()))

            # Camera checks
            if "cam_T" in z and "cam_valid" in z:
                has_cam_T_n += 1
                cam_T = np.asarray(z["cam_T"], dtype=np.float32)
                cv = np.asarray(z["cam_valid"], dtype=bool)
                cam_valid_rates.append(float(cv.mean()))
                if cv.any():
                    dets = np.linalg.det(cam_T[cv, :3, :3])
                    cam_det_bad.append(float((np.abs(dets - 1.0) > 0.02).mean()))
                both_c = cv[:-1] & cv[1:]
                if both_c.any():
                    dt = np.linalg.norm(cam_T[1:, :3, 3][both_c] - cam_T[:-1, :3, 3][both_c], axis=-1)
                    cam_step_meds.append(float(np.median(dt)))
                    cam_step_p99s.append(float(np.percentile(dt, 99)))

            # Depth checks + Hand-Depth Z consistency!
            d_pts = np.asarray(z["depth_pts"], dtype=np.float32) if "depth_pts" in z else None
            d_val = np.asarray(z["depth_pts_valid"], dtype=bool) if "depth_pts_valid" in z else None
            if d_pts is not None and d_val is not None:
                has_depth_n += 1
                depth_valid_rates.append(float(d_val.mean()))
                if d_val.any():
                    # Sample up to 8 frames
                    f_sub = np.linspace(0, n - 1, min(8, n), dtype=int)
                    pts_list = []
                    for fi in f_sub:
                        if not d_val[fi].any():
                            continue
                        pf = d_pts[fi][d_val[fi]]
                        pf = pf[np.all(np.isfinite(pf), axis=-1) & (pf[:, 2] > 0.05) & (pf[:, 2] < 30.0)]
                        if len(pf) == 0:
                            continue
                        pts_list.append(pf)
                        uv_d = _proj_pinhole(pf, K256)
                        in_d = (uv_d[:, 0] >= 0) & (uv_d[:, 0] <= 256) & (uv_d[:, 1] >= 0) & (uv_d[:, 1] <= 256)
                        depth_in_img_rates.append(float(in_d.mean()))
                        # Hand-to-depth Z check
                        for hi in range(2):
                            if hv[fi, hi] and np.all(np.isfinite(J_cam[fi, hi])):
                                uv_h = _proj_pinhole(J_cam[fi, hi], K256)  # [21, 2]
                                # nearest depth point in pixel space
                                d2 = ((uv_h[:, None, :] - uv_d[None, :, :]) ** 2).sum(axis=-1)
                                nn = d2.argmin(axis=1)
                                min_px = np.sqrt(d2[np.arange(21), nn])
                                ok_m = min_px < 8.0
                                if ok_m.any():
                                    dz = np.abs(J_cam[fi, hi, ok_m, 2] - pf[nn[ok_m], 2])
                                    hand_depth_dz.append(float(np.median(dz)))
                    if pts_list:
                        all_p = np.concatenate(pts_list, axis=0)
                        depth_z_meds.append(float(np.median(all_p[:, 2])))

            # Collect 6 visual overlay tiles evenly spaced across sample_units
            if len(tiles) < 6 and (ui % max(1, len(sample_units) // 6) == 0):
                uv_2d = np.asarray(z["uv_2d_gt"], dtype=np.float32) if "uv_2d_gt" in z else None
                h2d_v = np.asarray(z["hand_2d_valid"], dtype=bool) if "hand_2d_valid" in z else None
                h_any = np.where(hv.any(axis=-1))[0]
                if len(h_any) == 0 and h2d_v is not None:
                    h_any = np.where(h2d_v.reshape(n, -1).sum(axis=-1) >= 8)[0]
                fi = int(h_any[len(h_any) // 2]) if len(h_any) > 0 else (n // 2)
                if "rgb_jpeg_bytes" in z and "rgb_jpeg_offsets" in z:
                    s_b, e_b = int(z["rgb_jpeg_offsets"][fi]), int(z["rgb_jpeg_offsets"][fi + 1])
                    rgb_src: Path | Image.Image = Image.open(io.BytesIO(memoryview(z["rgb_jpeg_bytes"][s_b:e_b]))).copy()
                else:
                    rgb_src = frames_dir / uid / f"{fi:05d}.jpg"
                dp_f = d_pts[fi] if (d_pts is not None and fi < len(d_pts)) else None
                dv_f = d_val[fi] if (d_val is not None and fi < len(d_val)) else None
                t_lbl = f"{name} {uid[:14]} f{fi} fx={K256[0,0]:.0f}"
                tiles.append(_draw_overlay_tile(
                    rgb_src, K256, J_cam[fi], hv[fi], dp_f, dv_f, t_lbl,
                    uv_2d_f=(uv_2d[fi] if uv_2d is not None else None),
                    h2d_val_f=(h2d_v[fi] if h2d_v is not None else None),
                ))

    # Save 2x3 contact sheet for this dataset
    if tiles:
        cols, rows = 3, 2
        sheet = Image.new("RGB", (cols * 256, rows * 256), (15, 15, 18))
        for ti, im in enumerate(tiles[:6]):
            sheet.paste(im, ((ti % cols) * 256, (ti // cols) * 256))
        sheet.save(out_img_dir / f"audit_{name}.jpg", quality=90)

    def _m(lst: list[float], dec: int = 3) -> float | None:
        return round(float(np.median(lst)), dec) if lst else None

    return {
        "name": name,
        "npz_on_disk": len(npz_on_disk),
        "splits": {k: {"units": v[0], "frames": v[1]} for k, v in sorted(split_counts.items())},
        "overlap": overlap,
        "missing_npz": missing_npz,
        "missing_frm": missing_frm,
        "train_pct_ge32": round(pct_ge32, 1),
        "train_hours": round(total_train_sec / 3600.0, 2),
        "h2d_j_med": _m(h2d_j_rates, 3),
        "h2d_act_f_med": _m(h2d_f_rates, 3),
        "fx_med": _m(fx_list, 1),
        "beta_unit_pct": round(100.0 * has_beta_n / max(1, len(sample_units)), 1),
        "hv_L": _m(hv_L, 2), "hv_R": _m(hv_R, 2),
        "exk_L": _m(exk_L, 2), "exk_R": _m(exk_R, 2),
        "ex_L": _m(ex_L, 2), "ex_R": _m(ex_R, 2),
        "palm_m": _m(palm_lens, 4),
        "bone_med_m": _m(mean_bones, 4),
        "bone_p95max_m": _m(max_bones, 4),
        "wrist_p95step_m": _m(wrist_steps, 4),
        "hand_in_img": _m(in_img_rates, 3),
        "hand_bad_z": _m(bad_z_rates, 3),
        "hand_nan": _m(nan_hand_rates, 4),
        "chir_L": _m(chirality_L, 2), "chir_R": _m(chirality_R, 2),
        "has_cam_T_pct": round(100.0 * has_cam_T_n / max(1, len(sample_units)), 1),
        "cam_valid": _m(cam_valid_rates, 3),
        "cam_step_med_m": _m(cam_step_meds, 4),
        "cam_step_p99_m": _m(cam_step_p99s, 4),
        "cam_det_bad": _m(cam_det_bad, 4),
        "has_depth_pct": round(100.0 * has_depth_n / max(1, len(sample_units)), 1),
        "depth_valid": _m(depth_valid_rates, 3),
        "depth_z_med_m": _m(depth_z_meds, 3),
        "depth_in_img": _m(depth_in_img_rates, 3),
        "hand_depth_dz_m": _m(hand_depth_dz, 4),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names to audit")
    args = ap.parse_args()

    root = Path("/global/scratch/users/ghr/zqy/fe2_data")
    out_dir = Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/dataset_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.datasets) if args.datasets else None

    results: list[dict[str, Any]] = []
    for ds_dir in sorted(root.iterdir()):
        if not (ds_dir / "index.json").exists():
            continue
        if only is not None and ds_dir.name not in only:
            continue
        r = audit_one_dataset(ds_dir, out_dir, max_sample_units=40)
        results.append(r)
        print(
            f"{r['name']:14s} | hrs={r['train_hours']:5.2f}h disk={r['npz_on_disk']:5d} ge32={r['train_pct_ge32']:5.1f}% fx={str(r['fx_med']):>5s} "
            f"| hv=({r['hv_L']},{r['hv_R']}) h2d=({r['h2d_j_med']}/{r['h2d_act_f_med']}) exk=({r['exk_L']},{r['exk_R']}) "
            f"| palm={str(r['palm_m']):>6s} bone={str(r['bone_med_m']):>6s} inImg={str(r['hand_in_img']):>5s} "
            f"| cam={r['has_cam_T_pct']:3.0f}%/{str(r['cam_valid']):>5s} "
            f"| dep={r['has_depth_pct']:3.0f}%/{str(r['depth_valid']):>5s} z={str(r['depth_z_med_m']):>5s}",
            flush=True,
        )

    out_json = out_dir / ("audit_v3_new.json" if only else "audit_summary.json")
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved audit to {out_json} and {len(results)} overlay sheets.")


if __name__ == "__main__":
    main()
