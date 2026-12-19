#!/usr/bin/env python3
"""Run Soma4D-0 blind real-time 4D streaming on any monocular egocentric video (.mp4).

Examples:
    python tools/infer_video.py \
        --video input.mp4 \
        --checkpoint checkpoints/ckpt_step05000.pt \
        --mano-dir data/mano \
        --out-npz outputs/pred.npz \
        --out-mp4 outputs/overlay.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from soma4d import MODEL_NAME, OPENPOSE21_PARENTS, Soma4DConfig, Soma4DModel, Soma4DStreamer, load_soma4d_checkpoint

FINGER_COLORS_BGR = {
    0: (48, 128, 245),   # Left hand: warm amber-coral
    1: (224, 146, 28),   # Right hand: electric cyan-blue
}


def load_video_rgb_256(video_path: Path, max_frames: int = 0) -> tuple[torch.Tensor, float, float, tuple[int, int]]:
    """Decode video into `[N, 3, 256, 256]` float32 tensor in `[0, 1]` plus `(fps, aspect, orig_hw)`."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    aspect = float(w_orig) / max(float(h_orig), 1.0)

    frames: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb256 = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        frames.append(np.transpose(rgb256.astype(np.float32) / 255.0, (2, 0, 1)))
        if max_frames > 0 and len(frames) >= max_frames:
            break
    cap.release()

    if len(frames) < 2:
        raise RuntimeError(f"Video {video_path} has fewer than 2 frames.")
    return torch.from_numpy(np.stack(frames, axis=0)), fps, aspect, (h_orig, w_orig)


def render_overlay_mp4(
    video_256: torch.Tensor,
    mano_uv: np.ndarray,
    hand_prob: np.ndarray,
    out_mp4: Path,
    fps: float = 30.0,
    out_size: int = 512,
    prob_thresh: float = 0.35,
) -> None:
    """Render clean 2D skeleton reprojection overlay video."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_size, out_size))
    if not writer.isOpened():
        raise OSError(f"Could not open video writer: {out_mp4}")
    n_frames = mano_uv.shape[0]
    for t in range(n_frames):
        rgb = (video_256[t].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        canvas = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (out_size, out_size), interpolation=cv2.INTER_CUBIC)
        for side in (0, 1):
            if float(hand_prob[t, side]) < prob_thresh:
                continue
            color = FINGER_COLORS_BGR[side]
            pts = mano_uv[t, side] * float(out_size - 1)
            for j in range(1, 21):
                p = OPENPOSE21_PARENTS[j]
                p0 = (int(round(pts[p, 0])), int(round(pts[p, 1])))
                p1 = (int(round(pts[j, 0])), int(round(pts[j, 1])))
                cv2.line(canvas, p0, p1, color, 2, cv2.LINE_AA)
            for j in range(21):
                pt = (int(round(pts[j, 0])), int(round(pts[j, 1])))
                cv2.circle(canvas, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 2, color, -1, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Soma4D-0 real-time blind 4D egocentric video inference")
    p.add_argument("--video", type=Path, required=True, help="Input monocular video (.mp4/.mov/.avi)")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to Soma4D-0 checkpoint (.pt)")
    p.add_argument("--mano-dir", type=Path, default=None, help="Directory containing MANO_LEFT.pkl & MANO_RIGHT.pkl")
    p.add_argument("--out-npz", type=Path, default=Path("outputs/soma4d_pred.npz"), help="Output prediction .npz")
    p.add_argument("--out-mp4", type=Path, default=None, help="Optional 2D overlay visualization .mp4")
    p.add_argument("--max-frames", type=int, default=0, help="Optional frame cap (0 = full video)")
    p.add_argument("--hand-smooth-lam", type=float, default=6.0, help="2nd-order hand smoothing lambda (0 = off)")
    p.add_argument("--cam-smooth-lam", type=float, default=6.0, help="2nd-order SE(3) camera smoothing lambda (0 = off)")
    p.add_argument("--lookahead", type=int, default=2, help="Online lookahead frames (2 = 66ms @ 30fps; -1 = zero-phase)")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graphs")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    for path in (args.video, args.checkpoint):
        if not path.is_file():
            p.error(f"Missing file: {path}")
    if args.mano_dir is not None:
        for side in ("LEFT", "RIGHT"):
            path = args.mano_dir / f"MANO_{side}.pkl"
            if not path.is_file():
                p.error(f"Missing MANO file: {path}")
    if args.max_frames < 0 or args.max_frames == 1:
        p.error("--max-frames must be 0 or at least 2")
    return args


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    video_256, fps, aspect, (h_orig, w_orig) = load_video_rgb_256(args.video, max_frames=args.max_frames)
    print(f"[{MODEL_NAME}] Loaded {args.video.name}: {video_256.shape[0]} frames @ {fps:.1f} FPS (orig {w_orig}x{h_orig}, ar={aspect:.2f})")

    if len(video_256) % 2:
        print(f"[{MODEL_NAME}] Dropping the last unpaired frame.")
    cfg = Soma4DConfig.final(mano_dir=str(args.mano_dir) if args.mano_dir else None, use_grad_ckpt=False)
    model = Soma4DModel(cfg).to(device).eval()
    missing, unexpected = load_soma4d_checkpoint(model, args.checkpoint, use_ema=True, strict=True)
    print(f"[{MODEL_NAME}] Loaded checkpoint {args.checkpoint.name} (missing={len(missing)}, unexpected={len(unexpected)})")

    streamer = Soma4DStreamer.from_model(
        model,
        device=device,
        use_cuda_graph=(not args.no_cuda_graph and device.type == "cuda"),
        use_kabsch_graph=(not args.no_cuda_graph and device.type == "cuda"),
        accel2_lam=args.hand_smooth_lam,
        cam_accel2_lam=args.cam_smooth_lam,
        accel2_lookahead=args.lookahead,
    )
    res = streamer.run_sequence(video_256, aspect_ratio=aspect, return_extra=True)
    print(
        f"[{MODEL_NAME}] Done {res['num_frames']} frames in {res['elapsed_sec']:.2f}s "
        f"({res['fps']:.1f} FPS | KV={res['kv_cache_mb']:.1f} MB | Peak VRAM={res['peak_vram_mb']:.0f} MB | "
        f"s={res['s_metric']:.3f} | anchors={len(res['promoted_frames'])})"
    )

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        model_name=MODEL_NAME,
        T_w_cam=res["T_w_cam"].numpy(),
        mano_xyz_cam=res["mano_xyz_cam"].numpy(),
        mano_xyz_world=res["mano_xyz_world"].numpy(),
        mano_uv=res["mano_uv"].numpy(),
        hand_prob=res["hand_prob"].numpy(),
        cam_params=res["cam_params"].numpy(),
        cam_hist=res["cam_hist"].numpy(),
        s_metric=np.float32(res["s_metric"]),
        fps_video=np.float32(fps),
        aspect=np.float32(aspect),
    )
    print(f"[{MODEL_NAME}] Saved predictions -> {args.out_npz}")

    if args.out_mp4 is not None:
        render_overlay_mp4(
            video_256[: res["num_frames"]],
            res["mano_uv"].numpy(),
            res["hand_prob"].numpy(),
            args.out_mp4,
            fps=fps,
        )
        print(f"[{MODEL_NAME}] Saved overlay video -> {args.out_mp4}")


if __name__ == "__main__":
    main()
