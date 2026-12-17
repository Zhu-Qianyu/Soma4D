#!/usr/bin/env python3
"""Unified Online Long-Horizon (600f) Benchmark Evaluator for Soma4D.

Evaluates Soma4D strictly online on held-out sequences (`HOT3D`, `ARCTIC`, `H2O`, `OAKINK`, `TACO`, `HOI4D`)
under both First-Frame Metric Gauge (`W_0`) and Global `Sim(3)` trajectory alignment, reporting:
  - Camera ATE (`W_0` & `Sim(3)` in mm),
  - World-Space Hand MPJPE (`W_0` in mm),
  - Camera-Space Hand MPJPE, Root-Relative MPJPE, and Procrustes-Aligned PA-MPJPE (mm),
  - Throughput (FPS) and KV-cache footprint (MB).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from soma4d import Soma4DConfig, Soma4DModel, Soma4DStreamer, load_soma4d_checkpoint
from soma4d.data.dataset import load_rgb_from_packed, load_rgb_image


def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Similarity Procrustes alignment of `[21, 3]` hand joints."""
    mu_p = pred.mean(axis=0, keepdims=True)
    mu_g = gt.mean(axis=0, keepdims=True)
    x0, y0 = pred - mu_p, gt - mu_g
    var_x = float(np.sum(x0 * x0))
    if var_x < 1e-10:
        return pred
    u, s, vt = np.linalg.svd(y0.T @ x0)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d if d != 0 else 1.0]) @ vt
    scale = float(np.sum(s * np.array([1.0, 1.0, d if d != 0 else 1.0]))) / var_x
    return scale * (x0 @ r.T) + mu_g


def umeyama_sim3_ate_mm(pred_t: np.ndarray, gt_t: np.ndarray) -> float:
    """Global Sim(3) (Umeyama) ATE RMSE in millimeters."""
    mu_p = pred_t.mean(axis=0, keepdims=True)
    mu_g = gt_t.mean(axis=0, keepdims=True)
    x0, y0 = pred_t - mu_p, gt_t - mu_g
    var_x = float(np.sum(x0 * x0)) / max(len(pred_t), 1)
    if var_x < 1e-10:
        return float(np.sqrt(np.mean(np.sum((pred_t - gt_t) ** 2, axis=-1))) * 1000.0)
    cov = (y0.T @ x0) / max(len(pred_t), 1)
    u, s, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    diag = np.array([1.0, 1.0, d if d != 0 else 1.0])
    r = u @ np.diag(diag) @ vt
    scale = float(np.sum(s * diag)) / var_x
    aligned = scale * (x0 @ r.T) + mu_g
    return float(np.sqrt(np.mean(np.sum((aligned - gt_t) ** 2, axis=-1))) * 1000.0)


def evaluate_unit(
    streamer: Soma4DStreamer,
    data_root: Path,
    dataset: str,
    unit_id: str,
    max_frames: int = 600,
) -> dict[str, float]:
    npz_p = data_root / dataset / "units" / f"{unit_id}.npz"
    f_dir = data_root / dataset / "frames" / unit_id
    with np.load(npz_p, allow_pickle=False) as z:
        n_f = min(int(z["n"]), max_frames)
        n_f = (n_f // 2) * 2
        aspect = float(z["aspect"]) if "aspect" in z else 1.0
        cam_T_gt = np.asarray(z["cam_T"][:n_f], dtype=np.float32)
        cam_valid = np.asarray(z["cam_valid"][:n_f], dtype=bool)
        J_cam_gt = np.asarray(z["J_cam"][:n_f], dtype=np.float32)
        hand_valid = np.asarray(z["hand_valid"][:n_f], dtype=bool)
        if "rgb_jpeg_bytes" in z and "rgb_jpeg_offsets" in z:
            blob, offs = z["rgb_jpeg_bytes"], z["rgb_jpeg_offsets"]
            frames = np.stack([load_rgb_from_packed(blob, offs, i) for i in range(n_f)], axis=0)
        else:
            frames = np.stack([load_rgb_image(f_dir / f"{i:05d}.jpg") for i in range(n_f)], axis=0)

    res = streamer.run_sequence(torch.from_numpy(frames), aspect_ratio=aspect)
    T_pred = res["T_w_cam"].numpy()
    J_cam_pred = res["mano_xyz_cam"].numpy()
    J_w_pred = res["mano_xyz_world"].numpy()

    # Align GT to frame-0 world gauge W_0
    T0_inv = np.linalg.inv(cam_T_gt[0])
    T_gt_w0 = T0_inv[None] @ cam_T_gt
    J_w0_gt = np.einsum("nij,nskj->nski", T_gt_w0[:, :3, :3], J_cam_gt) + T_gt_w0[:, None, None, :3, 3]

    v_cam = cam_valid & cam_valid[0]
    ate_w0 = float(np.linalg.norm(T_pred[v_cam, :3, 3] - T_gt_w0[v_cam, :3, 3], axis=-1).mean() * 1000.0) if v_cam.any() else float("nan")
    ate_sim3 = umeyama_sim3_ate_mm(T_pred[v_cam, :3, 3], T_gt_w0[v_cam, :3, 3]) if v_cam.sum() >= 3 else float("nan")

    v_hw = hand_valid & v_cam[:, None]
    world_mm = float(np.linalg.norm(J_w_pred[v_hw] - J_w0_gt[v_hw], axis=-1).mean() * 1000.0) if v_hw.any() else float("nan")
    cam_mm = float(np.linalg.norm(J_cam_pred[hand_valid] - J_cam_gt[hand_valid], axis=-1).mean() * 1000.0) if hand_valid.any() else float("nan")

    rr_pred = J_cam_pred - J_cam_pred[..., 0:1, :]
    rr_gt = J_cam_gt - J_cam_gt[..., 0:1, :]
    rr_mm = float(np.linalg.norm(rr_pred[hand_valid] - rr_gt[hand_valid], axis=-1).mean() * 1000.0) if hand_valid.any() else float("nan")

    pa_errs = [
        float(np.linalg.norm(procrustes_align(J_cam_pred[t, s], J_cam_gt[t, s]) - J_cam_gt[t, s], axis=-1).mean() * 1000.0)
        for t, s in zip(*np.where(hand_valid))
    ]
    pa_mm = float(np.mean(pa_errs)) if pa_errs else float("nan")
    return {
        "ate_w0_mm": ate_w0,
        "ate_sim3_mm": ate_sim3,
        "world_hand_mm": world_mm,
        "cam_hand_mm": cam_mm,
        "rr_mpjpe_mm": rr_mm,
        "pa_mpjpe_mm": pa_mm,
        "fps": float(res["fps"]),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Soma4D online streaming benchmarks")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mano-dir", type=Path, default=None)
    p.add_argument("--datasets", nargs="+", default=["hot3d", "arctic", "h2o"])
    p.add_argument("--max-units", type=int, default=4, help="Max eval units per dataset")
    p.add_argument("--max-frames", type=int, default=600)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    cfg = Soma4DConfig.final(mano_dir=str(args.mano_dir) if args.mano_dir else None, use_grad_ckpt=False)
    model = Soma4DModel(cfg).to(device).eval()
    load_soma4d_checkpoint(model, args.checkpoint, use_ema=True, strict=True)
    streamer = Soma4DStreamer.from_model(model, device=device)

    report: dict[str, Any] = {}
    for ds in args.datasets:
        idx_p = args.data_root / ds / "index.json"
        if not idx_p.exists():
            continue
        meta = json.loads(idx_p.read_text())
        units = meta.get("units", meta)
        eval_ids = [
            uid for uid, info in sorted(units.items())
            if isinstance(info, dict) and info.get("split") in ("test", "val") and int(info.get("n", 0)) >= 64
        ][: args.max_units]
        rows = [evaluate_unit(streamer, args.data_root, ds, uid, max_frames=args.max_frames) for uid in eval_ids]
        if rows:
            summary = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
            report[ds] = summary
            print(
                f"[{ds.upper():6s}] ATE(W0)={summary['ate_w0_mm']:.1f}mm | ATE(Sim3)={summary['ate_sim3_mm']:.1f}mm | "
                f"World={summary['world_hand_mm']:.1f}mm | Cam={summary['cam_hand_mm']:.1f}mm | "
                f"RR={summary['rr_mpjpe_mm']:.1f}mm | PA={summary['pa_mpjpe_mm']:.1f}mm | {summary['fps']:.1f} FPS"
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
