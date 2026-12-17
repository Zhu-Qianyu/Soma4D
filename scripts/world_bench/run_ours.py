#!/usr/bin/env python3
"""Run HandD4RTMaster on the Unified World-Baseline Manifest (Byte-Identical Inputs & Scorer)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_anchor import PersistentStaticAnchorStream


def _load_item_video(item_dir: Path, num_frames: int) -> torch.Tensor:
    frames = []
    fdir = item_dir / "frames"
    for t in range(num_frames):
        arr = np.asarray(Image.open(fdir / f"{t:05d}.jpg").convert("RGB"), dtype=np.float32) / 255.0
        frames.append(arr.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(frames, axis=0))  # [T, 3, 256, 256]


@torch.no_grad()
def evaluate_model_variant(
    model: HandD4RTMaster,
    tag: str,
    manifest: dict,
    preds_root: Path,
    device: torch.device,
    overwrite_stream: bool = False,
    stream_only: bool = False,
) -> None:
    model.eval()

    # 1. Long-600 Online KV-Causal Streaming (Multi-Stride Causal + Trained Current->Anchor Loop Closure)
    for use_anc, suffix in ((True, f"{tag}_kv_anchor"), (False, f"{tag}_kv_noanchor")):
        for ds, seq_list in manifest["long600"].items():
            out_dir = preds_root / suffix / "long600" / ds
            out_dir.mkdir(parents=True, exist_ok=True)
            for item in seq_list:
                uid = item["unit_id"]
                out_p = out_dir / f"{uid}.npz"
                if out_p.exists() and not overwrite_stream:
                    continue
                idir = Path(item["dir"])
                gt = np.load(idir / "gt.npz", allow_pickle=False)
                vid = _load_item_video(idir, int(item["num_frames"]))
                ar_val = float(np.asarray(gt["aspect"]).reshape(-1)[0])
                runner = PersistentStaticAnchorStream(
                    model,
                    backend="kv_causal",
                    use_static_anchors=use_anc,
                    device=device,
                )
                res = runner.run_sequence(vid, aspect_ratio=ar_val)
                N = int(res["num_frames"])
                np.savez_compressed(
                    out_p,
                    T_c2w_pred=res["T_w_cam"].cpu().numpy().astype(np.float32),
                    J_cam_pred=res["mano_xyz_cam"].cpu().numpy().astype(np.float32),
                    J_world_pred=res["mano_xyz_world"].cpu().numpy().astype(np.float32),
                    pred_valid=np.ones((N, 2), dtype=bool),
                    has_world_cam=True,
                    fps=np.float32(res["fps"]),
                )
                reapp_f = int((res["reappear_counts"] > 0).sum().item())
                print(
                    f"[Ours {suffix}] long600 {ds}/{uid} ({res['fps']:.1f} FPS, s={res['s_metric']:.3f}, anc={len(res['promoted_frames'])}, reapp={reapp_f}/{N})",
                    flush=True,
                )

    if stream_only:
        return

    # 2. Clip-32 Multi-Camera & Fisheye (BOTH Blind & Calibrated)
    for use_cal, suffix in ((False, f"{tag}_blind"), (True, f"{tag}_cal")):
        for suite, clip_list in manifest["clip32"].items():
            out_dir = preds_root / suffix / "clip32" / suite
            out_dir.mkdir(parents=True, exist_ok=True)
            for item in clip_list:
                cid = item["clip_id"]
                out_p = out_dir / f"{cid}.npz"
                if out_p.exists() and not overwrite_stream:
                    continue
                idir = Path(item["dir"])
                gt = np.load(idir / "gt.npz", allow_pickle=False)
                T = int(item["num_frames"])
                vid = _load_item_video(idir, T).unsqueeze(0).to(device)
                ar_val = float(np.asarray(gt["aspect"]).reshape(-1)[0])
                ar = torch.tensor([ar_val], device=device, dtype=torch.float32)
                known_cp = torch.from_numpy(gt["cam_params_gt"]).unsqueeze(0).to(device) if use_cal else None

                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(video=vid, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=known_cp)
                torch.cuda.synchronize(device)
                fps = float(T) / max(1e-6, time.perf_counter() - t0)

                np.savez_compressed(
                    out_p,
                    T_c2w_pred=pred["T_wc"][0].float().cpu().numpy(),
                    J_cam_pred=pred["mano_xyz_cam"][0].float().cpu().numpy(),
                    J_world_pred=pred["mano_xyz_world"][0].float().cpu().numpy(),
                    uv_pred=pred["mano_uv"][0].float().cpu().numpy(),
                    cam_params_pred=pred["cam_params"][0].float().cpu().numpy(),
                    pred_valid=np.ones((T, 2), dtype=bool),
                    has_world_cam=True,
                    fps=np.float32(fps),
                )
            print(f"[Ours {suffix}] clip32 {suite} done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench"))
    ap.add_argument("--ckpt", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step10000.pt"))
    ap.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    ap.add_argument("--overwrite-stream", action="store_true")
    ap.add_argument("--stream-only", action="store_true")
    ap.add_argument("--ema-only", action="store_true")
    ap.add_argument("--bf16-backbone", action="store_true", help="Cast D4RT ViT-g encoder+decoder weights to BF16 (2x less HBM weight traffic!)")
    ap.add_argument("--tag-suffix", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda")
    manifest = json.loads((args.bench_root / "manifest/manifest.json").read_text())
    preds_root = args.bench_root / "preds"

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = int(payload.get("step", 10000))
    print(f"[Ours] Loaded {args.ckpt} (step={step})", flush=True)

    variants = (("ema", f"ours_master_s{step}_ema{args.tag_suffix}"),) if args.ema_only else (
        ("ema", f"ours_master_s{step}_ema{args.tag_suffix}"),
        ("model", f"ours_master_s{step}_raw{args.tag_suffix}"),
    )
    for key, label in variants:
        if key not in payload:
            continue
        model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=False), num_anchor_tubelets=6)
        model.load_state_dict(payload[key], strict=True)
        model = model.to(device).eval()
        if args.bf16_backbone and device.type == "cuda":
            model.d4rt.encoder.to(torch.bfloat16)
            model.d4rt.decoder.to(torch.bfloat16)
        evaluate_model_variant(
            model,
            label,
            manifest,
            preds_root,
            device,
            overwrite_stream=args.overwrite_stream,
            stream_only=args.stream_only,
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
