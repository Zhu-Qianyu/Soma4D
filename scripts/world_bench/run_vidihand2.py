#!/usr/bin/env python3
"""Same-Protocol Evaluation Runner for ViDiHand2 (arXiv:2611.30597, NTUYWANG103/ViDiHand).

Evaluates ViDiHand2 on the exact `world_baseline_bench` manifest (`long600` H2O/HOT3D/ARCTIC +
`clip32` H2O/HOT3D/ARCTIC/HOT3D-Fish/ARCTIC-Fish) in two optical regimes matching Table 1:
  - `vidihand2_cal`   (`Cal.`):   GT pinhole K from `gt["cam_params_gt"]`
  - `vidihand2_blind` (`Blind`):  Unknown intrinsics using the same `f = max(H, W) = 256`, `c = (128, 128)`
                                  blind pinhole default as HaWoR Blind and InfiniHand Blind.

Outputs unified `.npz` files consumed directly by `scripts/world_bench/prepare_and_score.py --mode score`.
Note: ViDiHand2 is strictly camera-space (no camera pose / world trajectory estimation), so
`has_world_cam=False`. We pass `fit_mano=False` so ViDiHand2 runs at its fastest possible joint-inference
throughput without extra Levenberg-Marquardt mesh-fitting overhead.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def _load_frames_rgb_u8(item_dir: Path, n_frames: int) -> np.ndarray:
    """Load exact `frames/%05d.jpg` as uint8 RGB `[T, H, W, 3]` matching all other baselines."""
    frames_dir = item_dir / "frames"
    imgs = []
    for t in range(n_frames):
        bgr = cv2.imread(str(frames_dir / f"{t:05d}.jpg"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing frame {frames_dir / f'{t:05d}.jpg'}")
        imgs.append(bgr[:, :, ::-1])
    return np.ascontiguousarray(np.stack(imgs, axis=0), dtype=np.uint8)


def run_vidihand2(
    vidihand_repo: Path,
    bench_root: Path,
    resizes: list[int],
    modes: list[str],
    decode_mode: str = "clip",
    infer_mode: str = "autoregressive",
) -> None:
    os.chdir(str(vidihand_repo))
    if str(vidihand_repo) not in sys.path:
        sys.path.insert(0, str(vidihand_repo))

    from utils.mano import ManoModel
    from vidihand_v2.inference import load_model

    op21_idx = np.asarray(ManoModel.openpose, dtype=np.int64)
    device = torch.device("cuda:0")

    print(f"[ViDiHand2] Loading model from {vidihand_repo} on {torch.cuda.get_device_name(0)} ...", flush=True)
    model = load_model(device)
    print("[ViDiHand2] Model loaded.", flush=True)

    manifest = json.loads((bench_root / "manifest/manifest.json").read_text())
    preds_root = bench_root / "preds"

    all_items: list[tuple[str, str, str, Path, int]] = []
    for ds, seq_list in manifest["long600"].items():
        for item in seq_list:
            all_items.append(("long600", ds, item["unit_id"], Path(item["dir"]), int(item["num_frames"])))
    for suite, clip_list in manifest["clip32"].items():
        for item in clip_list:
            all_items.append(("clip32", suite, item["clip_id"], Path(item["dir"]), int(item["num_frames"])))

    # Warmup on a tiny 8-frame slice so CUDA kernels / flash-attn compile before timing
    if all_items:
        _, _, _, w_dir, _ = all_items[0]
        w_vid = _load_frames_rgb_u8(w_dir, 8)
        w_K = np.array([[[256.0, 0.0, 128.0], [0.0, 256.0, 128.0], [0.0, 0.0, 1.0]]], dtype=np.float32)
        for rs in resizes:
            _ = model(
                {"video": w_vid, "K": w_K, "fps": 30.0, "source_frame_ids": np.arange(8, dtype=np.int64)},
                mode=infer_mode,
                decode=decode_mode,
                fit_mano=False,
                resize=rs,
            )
        torch.cuda.synchronize(device)
        print(f"[ViDiHand2] Warmup done for resizes={resizes}.", flush=True)

    for rs in resizes:
        rs_suffix = "" if rs == 480 else f"_r{rs}"
        for reg in modes:
            use_cal = (reg == "cal")
            tag = f"vidihand2{rs_suffix}_{reg}"
            for grp, sub, iid, idir, nf in all_items:
                out_dir = preds_root / tag / grp / sub
                out_dir.mkdir(parents=True, exist_ok=True)
                out_p = out_dir / f"{iid}.npz"
                if out_p.exists():
                    continue

                gt = np.load(idir / "gt.npz", allow_pickle=False)
                cp = gt["cam_params_gt"]
                video_u8 = _load_frames_rgb_u8(idir, nf)
                H, W = video_u8.shape[1], video_u8.shape[2]

                if use_cal:
                    fx, fy, cx, cy = float(cp[0]), float(cp[1]), float(cp[2]), float(cp[3])
                else:
                    foc = float(max(H, W))
                    fx, fy, cx, cy = foc, foc, W * 0.5, H * 0.5

                K_mat = np.array(
                    [[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]],
                    dtype=np.float32,
                )
                sample = {
                    "video": video_u8,
                    "K": K_mat,
                    "fps": 30.0,
                    "source_frame_ids": np.arange(nf, dtype=np.int64),
                }

                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                out = model(
                    sample,
                    mode=infer_mode,
                    decode=decode_mode,
                    fit_mano=False,
                    resize=rs,
                )
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                fps = float(nf) / max(1e-6, dt)

                j_mano = np.asarray(out["joint"]["joints3d"], dtype=np.float32)[:nf]  # [T, 2, 21, 3], [left, right]
                valid = np.asarray(out["joint"]["valid"], dtype=bool)[:nf]            # [T, 2]
                valid = valid & np.isfinite(j_mano).all(axis=(-1, -2))

                # Reorder MANO-21 (16 joints + 5 tips) -> OpenPose-21 matching world_bench GT
                j_op21 = j_mano[:, :, op21_idx, :]
                j_op21 = np.where(np.isfinite(j_op21), j_op21, 0.0).astype(np.float32)

                # Project predicted camera-frame joints with K_mat into normalized [0, 1]^2
                z_s = np.maximum(j_op21[..., 2], 1e-4)
                u_n = (fx * (j_op21[..., 0] / z_s) + cx) / float(W - 1)
                v_n = (fy * (j_op21[..., 1] / z_s) + cy) / float(H - 1)
                uv_pred = np.stack([u_n, v_n], axis=-1).astype(np.float32)

                cp_pred = (
                    cp.astype(np.float32)
                    if use_cal
                    else np.array([-1.0, -1.0, cx, cy, 1.0, 0.0], dtype=np.float32)
                )

                np.savez_compressed(
                    out_p,
                    J_cam_pred=j_op21,
                    uv_pred=uv_pred,
                    cam_params_pred=cp_pred,
                    pred_valid=valid.astype(bool),
                    has_world_cam=False,
                    fps=np.float32(fps),
                )
                if grp == "long600":
                    print(
                        f"[{tag}] long600 {sub}/{iid} cov={valid.mean()*100:.1f}% fps={fps:.2f} ({dt:.1f}s)",
                        flush=True,
                    )
            print(f"[ViDiHand2 {tag}] completed all long600 & clip32 items", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--vidihand-repo",
        type=Path,
        default=Path("/global/scratch/users/ghr/zqy/third_party_eval/ViDiHand"),
    )
    ap.add_argument(
        "--bench-root",
        type=Path,
        default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench"),
    )
    ap.add_argument(
        "--resizes",
        type=str,
        default="480,256",
        help="Comma-separated short-side resize values (480=official default, 256=native manifest resolution).",
    )
    ap.add_argument(
        "--modes",
        type=str,
        default="cal,blind",
        help="Comma-separated optical regimes: cal,blind",
    )
    ap.add_argument("--infer-mode", choices=["autoregressive", "independent"], default="autoregressive")
    ap.add_argument("--decode-mode", choices=["clip", "per_window"], default="clip")
    args = ap.parse_args()

    resizes = [int(x.strip()) for x in args.resizes.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    run_vidihand2(
        args.vidihand_repo,
        args.bench_root,
        resizes=resizes,
        modes=modes,
        decode_mode=args.decode_mode,
        infer_mode=args.infer_mode,
    )


if __name__ == "__main__":
    main()
