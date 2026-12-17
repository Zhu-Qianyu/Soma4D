#!/usr/bin/env python3
"""Convert Pillar-4 Metric 4D Geometry Datasets (`VKITTI2` & `ARKitScenes`) into Lustre-Safe `fe2_data` Units.

Both datasets provide dense metric depth + exact 6-DoF camera trajectories + exact calibrated intrinsics
(`hand_valid = False`, `exist_known = False`, `has_cam_params_gt = True`).
RGB frames are packed directly inside each unit `.npz` as `(rgb_jpeg_bytes, rgb_jpeg_offsets)` to avoid
Lustre inode bloat while keeping `allow_pickle=False`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _pack_jpegs(jpegs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros((len(jpegs) + 1,), dtype=np.int64)
    for i, b in enumerate(jpegs):
        offsets[i + 1] = offsets[i] + len(b)
    blob = np.frombuffer(b"".join(jpegs), dtype=np.uint8).copy()
    return blob, offsets


def _encode_rgb_256(rgb_path: Path, quality: int = 92) -> tuple[bytes, float]:
    with Image.open(rgb_path) as im:
        im = im.convert("RGB")
        w0, h0 = im.size
        im256 = im.resize((256, 256), Image.BILINEAR)
        buf = io.BytesIO()
        im256.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), float(w0) / float(max(1, h0))


def _sample_depth_points(
    depth_m: np.ndarray,
    K_orig: np.ndarray,
    num_pts: int = 512,
    z_min: float = 0.15,
    z_max: float = 25.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `num_pts` stratified metric 3D camera-frame points `[P, 3]` from a depth map in meters."""
    if rng is None:
        rng = np.random.default_rng(42)
    H, W = depth_m.shape
    pts = np.zeros((num_pts, 3), dtype=np.float32)
    val = np.zeros((num_pts,), dtype=bool)

    ys, xs = np.where(np.isfinite(depth_m) & (depth_m >= z_min) & (depth_m <= z_max))
    if len(ys) < 16:
        return pts, val

    n_pick = min(num_pts, len(ys))
    idx = rng.choice(len(ys), size=n_pick, replace=False)
    u = xs[idx].astype(np.float32)
    v = ys[idx].astype(np.float32)
    z = depth_m[ys[idx], xs[idx]].astype(np.float32)
    fx, fy = float(K_orig[0, 0]), float(K_orig[1, 1])
    cx, cy = float(K_orig[0, 2]), float(K_orig[1, 2])

    pts[:n_pick, 0] = (u - cx) * z / max(fx, 1e-3)
    pts[:n_pick, 1] = (v - cy) * z / max(fy, 1e-3)
    pts[:n_pick, 2] = z
    val[:n_pick] = True
    return pts, val


def _save_geom_unit(
    out_units: Path,
    uid: str,
    jpegs: list[bytes],
    aspect: float,
    K256: np.ndarray,
    cam_T: np.ndarray,
    cam_valid: np.ndarray,
    depth_pts: np.ndarray,
    depth_valid: np.ndarray,
    fps: float,
) -> dict[str, Any]:
    n = len(jpegs)
    blob, offsets = _pack_jpegs(jpegs)
    tmp_p = out_units / f"{uid}.npz.tmp"
    dst_p = out_units / f"{uid}.npz"
    with open(tmp_p, "wb") as f_out:
        np.savez(
            f_out,
            n=np.int32(n),
            fps=np.float32(fps),
            aspect=np.float32(aspect),
            K256=K256.astype(np.float32),
            has_cam_params_gt=np.bool_(True),
            cam_T=cam_T.astype(np.float32),
            cam_valid=cam_valid.astype(bool),
            hand_valid=np.zeros((n, 2), dtype=bool),
            hand_3d_valid=np.zeros((n, 2), dtype=bool),
            hand_2d_valid=np.zeros((n, 2, 21), dtype=bool),
            J_cam=np.zeros((n, 2, 21, 3), dtype=np.float32),
            uv_2d_gt=np.zeros((n, 2, 21, 2), dtype=np.float32),
            betas=np.zeros((2, 10), dtype=np.float32),
            exist_known=np.zeros((n, 2), dtype=bool),
            exists=np.zeros((n, 2), dtype=np.float32),
            depth_pts=depth_pts.astype(np.float32),
            depth_pts_valid=depth_valid.astype(bool),
            rgb_jpeg_bytes=blob,
            rgb_jpeg_offsets=offsets,
        )
    os.replace(tmp_p, dst_p)
    return {"split": "train", "n": int(n), "fps": float(fps)}


def convert_vkitti2(raw_root: Path, out_dir: Path, num_pts: int = 512) -> None:
    """Convert Virtual KITTI 2 (`Scene01..Scene20` x variations, Camera_0) to `fe2_data/vkitti2`."""
    out_units = out_dir / "units"
    out_units.mkdir(parents=True, exist_ok=True)
    rgb_root = raw_root / "vkitti_2.0.3_rgb"
    dep_root = raw_root / "vkitti_2.0.3_depth"
    txt_root = raw_root / "vkitti_2.0.3_textgt"
    if not rgb_root.exists() and any(raw_root.glob("Scene*")):
        rgb_root = dep_root = txt_root = raw_root
    if not rgb_root.exists():
        print(f"[VKITTI2] Not found at {rgb_root}", flush=True)
        return

    rng = np.random.default_rng(2026)
    units_meta: dict[str, Any] = {}
    tot_f = 0

    for scene_dir in sorted(rgb_root.glob("Scene*")):
        sc = scene_dir.name
        # Keep clean diverse lighting/weather conditions (skip redundant heavy fog/rain only if desired; all have exact GT!)
        for var_dir in sorted(scene_dir.iterdir()):
            if not var_dir.is_dir():
                continue
            var = var_dir.name
            cam_rgb_dir = var_dir / "frames" / "rgb" / "Camera_0"
            cam_dep_dir = dep_root / sc / var / "frames" / "depth" / "Camera_0"
            ext_p = txt_root / sc / var / "extrinsic.txt"
            int_p = txt_root / sc / var / "intrinsic.txt"
            if not (cam_rgb_dir.exists() and cam_dep_dir.exists() and ext_p.exists() and int_p.exists()):
                continue

            # Parse Camera_0 intrinsics (frame 0) and extrinsics (`T_{cam <- world}` -> invert to `T_{world <- cam}`)
            K_orig = None
            for line in int_p.read_text().splitlines()[1:]:
                ps = line.split()
                if len(ps) >= 6 and int(ps[1]) == 0:
                    fx, fy, cx, cy = map(float, ps[2:6])
                    K_orig = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
                    break
            if K_orig is None:
                continue

            ext_map: dict[int, np.ndarray] = {}
            for line in ext_p.read_text().splitlines()[1:]:
                ps = line.split()
                if len(ps) >= 18 and int(ps[1]) == 0:
                    fi = int(ps[0])
                    M_cw = np.array([float(x) for x in ps[2:18]], dtype=np.float64).reshape(4, 4)
                    R = M_cw[:3, :3]
                    t = M_cw[:3, 3]
                    M_wc = np.eye(4, dtype=np.float32)
                    M_wc[:3, :3] = R.T.astype(np.float32)
                    M_wc[:3, 3] = (-(R.T @ t)).astype(np.float32)
                    ext_map[fi] = M_wc

            rgb_files = sorted(cam_rgb_dir.glob("rgb_*.jpg"))
            if len(rgb_files) < 32:
                continue

            # Get original image WH for exact K256 scaling
            with Image.open(rgb_files[0]) as im0:
                W0, H0 = im0.size
            K256 = K_orig.copy()
            K256[0, 0] *= 256.0 / float(W0); K256[0, 2] *= 256.0 / float(W0)
            K256[1, 1] *= 256.0 / float(H0); K256[1, 2] *= 256.0 / float(H0)

            jpegs, cam_Ts, cam_vs, d_pts_l, d_val_l = [], [], [], [], []
            aspect = float(W0) / float(H0)
            for rp in rgb_files:
                fi = int(rp.stem.split("_")[-1])
                dp = cam_dep_dir / f"depth_{fi:05d}.png"
                if fi not in ext_map or not dp.exists():
                    continue
                jb, aspect = _encode_rgb_256(rp)
                d_cm = cv2.imread(str(dp), cv2.IMREAD_ANYDEPTH)
                if d_cm is None:
                    continue
                d_m = d_cm.astype(np.float32) / 100.0  # VKITTI2 depth PNG is in centimeters!
                pts, pval = _sample_depth_points(d_m, K_orig, num_pts=num_pts, z_min=0.5, z_max=30.0, rng=rng)
                jpegs.append(jb)
                cam_Ts.append(ext_map[fi])
                cam_vs.append(True)
                d_pts_l.append(pts)
                d_val_l.append(pval)

            if len(jpegs) < 32:
                continue
            uid = f"VK2_{sc}_{var}"
            units_meta[uid] = _save_geom_unit(
                out_units, uid, jpegs, aspect, K256,
                np.stack(cam_Ts), np.array(cam_vs), np.stack(d_pts_l), np.stack(d_val_l), fps=10.0,
            )
            tot_f += len(jpegs)
            print(f"  [VKITTI2] {uid}: {len(jpegs)} frames", flush=True)

    (out_dir / "index.json").write_text(json.dumps({"units": units_meta}, indent=1))
    print(f"[VKITTI2] Done! units={len(units_meta)}, frames={tot_f:,}", flush=True)


def _rodrigues_to_rotmat(rvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec.astype(np.float64))
    return R


def convert_arkitscenes(raw_root: Path, out_dir: Path, num_pts: int = 512, max_unit_len: int = 300) -> None:
    """Convert ARKitScenes `raw` (`lowres_wide` + `lowres_depth` + `lowres_wide_intrinsics` + `lowres_wide.traj`)."""
    out_units = out_dir / "units"
    out_units.mkdir(parents=True, exist_ok=True)
    tr_root = raw_root / "Training"
    if not tr_root.exists() and (raw_root / "raw" / "Training").exists():
        tr_root = raw_root / "raw" / "Training"
    if not tr_root.exists():
        print(f"[ARKitScenes] Training dir not found at {tr_root}", flush=True)
        return

    rng = np.random.default_rng(2026)
    units_meta: dict[str, Any] = {}
    tot_f = 0

    for sc_dir in sorted(tr_root.iterdir()):
        if not sc_dir.is_dir():
            continue
        vid = sc_dir.name
        rgb_dir = sc_dir / "lowres_wide"
        dep_dir = sc_dir / "lowres_depth"
        int_dir = sc_dir / "lowres_wide_intrinsics"
        traj_p = sc_dir / "lowres_wide.traj"
        if not (rgb_dir.exists() and dep_dir.exists() and int_dir.exists() and traj_p.exists()):
            continue

        # Parse trajectory: `timestamp rx ry rz tx ty tz` (T_{cam <- world} in ARKitScenes format -> invert!)
        traj_ts, traj_Twc = [], []
        for line in traj_p.read_text().splitlines():
            ps = line.strip().split()
            if len(ps) != 7:
                continue
            ts = float(ps[0])
            rvec = np.array([float(x) for x in ps[1:4]], dtype=np.float64)
            tvec = np.array([float(x) for x in ps[4:7]], dtype=np.float64)
            R_cw = _rodrigues_to_rotmat(rvec)
            T_wc = np.eye(4, dtype=np.float32)
            T_wc[:3, :3] = R_cw.T.astype(np.float32)
            T_wc[:3, 3] = (-(R_cw.T @ tvec)).astype(np.float32)
            traj_ts.append(ts)
            traj_Twc.append(T_wc)
        if len(traj_ts) < 32:
            continue
        traj_ts_arr = np.asarray(traj_ts, dtype=np.float64)

        rgb_files = sorted(rgb_dir.glob("*.png"))
        if len(rgb_files) < 32:
            continue

        # Parse intrinsics from first .pincam file: `W H fx fy cx cy`
        pincams = sorted(int_dir.glob("*.pincam"))
        if not pincams:
            continue
        W0, H0, fx, fy, cx, cy = map(float, pincams[0].read_text().strip().split()[:6])
        K_orig = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        K256 = K_orig.copy()
        K256[0, 0] *= 256.0 / W0; K256[0, 2] *= 256.0 / W0
        K256[1, 1] *= 256.0 / H0; K256[1, 2] *= 256.0 / H0

        jpegs, cam_Ts, cam_vs, d_pts_l, d_val_l = [], [], [], [], []
        aspect = float(W0) / float(H0)
        for rp in rgb_files:
            # Filename format: `<vid>_<timestamp>.png`
            parts = rp.stem.split("_")
            try:
                ts = float(parts[-1])
            except ValueError:
                continue
            dp = dep_dir / rp.name
            if not dp.exists():
                continue
            # Match nearest trajectory timestamp within 30ms
            idx_t = int(np.argmin(np.abs(traj_ts_arr - ts)))
            if abs(traj_ts_arr[idx_t] - ts) > 0.03:
                continue
            d_mm = cv2.imread(str(dp), cv2.IMREAD_ANYDEPTH)
            if d_mm is None:
                continue
            d_m = d_mm.astype(np.float32) / 1000.0  # ARKitScenes depth PNG is in millimeters!
            H_d, W_d = d_m.shape[:2]
            if (W_d, H_d) != (int(round(W0)), int(round(H0))):
                K_d = K_orig.copy()
                K_d[0, 0] *= float(W_d) / W0; K_d[0, 2] *= float(W_d) / W0
                K_d[1, 1] *= float(H_d) / H0; K_d[1, 2] *= float(H_d) / H0
            else:
                K_d = K_orig
            pts, pval = _sample_depth_points(d_m, K_d, num_pts=num_pts, z_min=0.15, z_max=12.0, rng=rng)
            if pval.sum() < 32:
                continue
            jb, aspect = _encode_rgb_256(rp)
            jpegs.append(jb)
            cam_Ts.append(traj_Twc[idx_t])
            cam_vs.append(True)
            d_pts_l.append(pts)
            d_val_l.append(pval)

        N = len(jpegs)
        if N < 32:
            continue
        # Chunk long indoor room scans into <= max_unit_len units (10 FPS native ARKitScenes)
        n_chunks = 0
        for s in range(0, N, max_unit_len):
            e = min(N, s + max_unit_len)
            if (e - s) < 32:
                continue
            uid = f"ARK_{vid}_{n_chunks:02d}"
            units_meta[uid] = _save_geom_unit(
                out_units, uid, jpegs[s:e], aspect, K256,
                np.stack(cam_Ts[s:e]), np.array(cam_vs[s:e]),
                np.stack(d_pts_l[s:e]), np.stack(d_val_l[s:e]), fps=10.0,
            )
            tot_f += (e - s)
            n_chunks += 1
        if n_chunks:
            print(f"  [ARKitScenes] {vid}: {N} frames -> {n_chunks} units", flush=True)

    (out_dir / "index.json").write_text(json.dumps({"units": units_meta}, indent=1))
    print(f"[ARKitScenes] Done! units={len(units_meta)}, frames={tot_f:,} ({tot_f / 36000:.2f} hrs @10fps)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["vkitti2", "arkitscenes", "both"], default="both")
    ap.add_argument("--vkitti-raw", type=str, default="/global/scratch/users/ghr/zqy/dataset/vkitti2/extracted")
    ap.add_argument("--arkit-raw", type=str, default="/global/scratch/users/ghr/zqy/dataset/arkitscenes/raw_250")
    ap.add_argument("--fe2-root", type=str, default="/global/scratch/users/ghr/zqy/fe2_data")
    args = ap.parse_args()

    fe2 = Path(args.fe2_root)
    if args.dataset in ("vkitti2", "both"):
        convert_vkitti2(Path(args.vkitti_raw), fe2 / "vkitti2")
    if args.dataset in ("arkitscenes", "both"):
        convert_arkitscenes(Path(args.arkit_raw), fe2 / "arkitscenes")


if __name__ == "__main__":
    main()
