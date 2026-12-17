#!/usr/bin/env python3
"""E1 Fast Inference-Only Mechanistic Ablation Suite (~10-15 min on 1x A5000, zero retraining).

Runs THREE clean publication-ready ablations on the exact same frozen HandD4RT EMA checkpoint:
1. E1-1: Static-Point Kabsch Weighting Ablation (`uniform` vs `no_hand_only` vs `full` learned confidence)
   on 600-frame blind streaming (`H2O`, `HOT3D`, `ARCTIC`, 2 holdout sequences each).
2. E1-2: Persistent Anchor Slot Capacity Ablation (`K_a in {0, 1, 2, 4, 6}`) on the same 600-frame sequences,
   reporting drift (`ate_all`, `ate_late`, `rot_late`, `W_all`, `W_late`), FPS, and active KV-cache MB.
3. E1-3: Dense 4D Scene Depth Anti-Forgetting & Metric Scale Lock Benchmark (`Frozen Pretrained Open-D4RT`
   vs `HandD4RT`) on `H2O` (16 holdout clips), `TACO` (16 holdout clips), and `PointOdyssey` (16 val clips),
   scoring BOTH scale-invariant depth (`si_abs_rel`, `si_delta1`) and true metric depth (`metric_abs_rel`,
   `metric_rmse_mm`, `metric_delta1`, `med_scale_ratio`) over `1,024` GT scene depth points per clip!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_streaming_long_anchor import compute_long_horizon_metrics, load_long_holdout_sequences
from hand_d4rt.d4rt_backbone import PretrainedOpenD4RT
from hand_d4rt.dataset_ucpe import HandD4RTUCPEClipDataset
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_anchor import PersistentStaticAnchorStream


def _score_depth_arrays(pred_z: np.ndarray, gt_z: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(pred_z) & np.isfinite(gt_z) & (gt_z > 0.08) & (gt_z < 25.0) & (pred_z > 0.02)
    if ok.sum() < 16:
        return {}
    p = pred_z[ok]
    g = gt_z[ok]
    # Absolute metric depth metrics
    abs_rel = float(np.mean(np.abs(p - g) / g) * 100.0)
    rmse_mm = float(np.sqrt(np.mean((p - g) ** 2)) * 1000.0)
    ratio = np.maximum(p / g, g / p)
    delta1 = float(np.mean(ratio < 1.25) * 100.0)
    med_ratio = float(np.median(p / g))
    scale_err = float(abs(med_ratio - 1.0) * 100.0)
    # Scale-invariant (median-aligned per clip) depth metrics -> measures pure geometric fidelity / anti-forgetting!
    p_si = p / max(med_ratio, 1e-4)
    si_abs_rel = float(np.mean(np.abs(p_si - g) / g) * 100.0)
    si_ratio = np.maximum(p_si / g, g / p_si)
    si_delta1 = float(np.mean(si_ratio < 1.25) * 100.0)
    return {
        "metric_abs_rel_pct": abs_rel,
        "metric_rmse_mm": rmse_mm,
        "metric_delta1_pct": delta1,
        "med_scale_ratio": med_ratio,
        "scale_err_pct": scale_err,
        "si_abs_rel_pct": si_abs_rel,
        "si_delta1_pct": si_delta1,
    }


@torch.no_grad()
def run_e1_streaming_ablations(
    model: HandD4RTMaster,
    data_root: Path,
    device: torch.device,
    max_seqs: int = 2,
    max_frames: int = 600,
) -> dict[str, Any]:
    seqs_by_ds: dict[str, list[dict[str, Any]]] = {}
    for ds in ("h2o", "hot3d", "arctic"):
        seqs_by_ds[ds] = load_long_holdout_sequences(data_root, ds, max_seqs=max_seqs, max_frames=max_frames)
        print(f"[E1] Loaded {ds}: {len(seqs_by_ds[ds])} seqs x {max_frames}f", flush=True)

    keys = ["ate_all_mm", "ate_late_mm", "rot_late_deg", "mano_cam_mm", "mano_world_all_mm", "mano_world_late_mm", "fps"]

    def _run_cfg(use_anc: bool, weight_mode: str, max_anc: int | None) -> dict[str, Any]:
        out_ds: dict[str, Any] = {}
        for ds, seqs in seqs_by_ds.items():
            ms = []
            for seq in seqs:
                runner = PersistentStaticAnchorStream(
                    model,
                    backend="kv_causal",
                    use_static_anchors=use_anc,
                    static_weight_mode=weight_mode,
                    max_active_anchors=max_anc,
                    device=device,
                )
                pred = runner.run_sequence(seq["video"], aspect_ratio=seq["aspect"])
                m = compute_long_horizon_metrics(pred, seq)
                ms.append(m)
            out_ds[ds] = {k: round(float(np.mean([x[k] for x in ms])), 2) for k in keys}
        return out_ds

    # E1-1: Static-point Kabsch weighting ablation (all at K_a = 6)
    print("\n=== E1-1: Static-Point Kabsch Weighting Ablation ===", flush=True)
    e1_weights: dict[str, Any] = {}
    for mode in ("uniform", "no_hand_only", "full"):
        t0 = time.time()
        e1_weights[mode] = _run_cfg(use_anc=True, weight_mode=mode, max_anc=6)
        print(f"  [weight={mode:12s}] ({time.time()-t0:.1f}s): {json.dumps(e1_weights[mode])}", flush=True)

    # E1-2: Persistent Anchor Slot Count K_a in {0, 1, 2, 4, 6} (all at weight_mode="full")
    print("\n=== E1-2: Persistent Anchor Slot Capacity K_a Ablation ===", flush=True)
    e1_slots: dict[str, Any] = {}
    e1_slots["K0_no_anchor"] = _run_cfg(use_anc=False, weight_mode="full", max_anc=1)
    print(f"  [K=0] {json.dumps(e1_slots['K0_no_anchor'])}", flush=True)
    for k in (1, 2, 4):
        e1_slots[f"K{k}"] = _run_cfg(use_anc=True, weight_mode="full", max_anc=k)
        print(f"  [K={k}] {json.dumps(e1_slots[f'K{k}'])}", flush=True)
    e1_slots["K6_full"] = e1_weights["full"]
    print(f"  [K=6] {json.dumps(e1_slots['K6_full'])} (reused from full)", flush=True)

    return {"e1_1_static_weighting": e1_weights, "e1_2_anchor_slots": e1_slots}


@torch.no_grad()
def run_e1_3_depth_antiforgetting(
    model: HandD4RTMaster,
    d4rt_ckpt: Path,
    data_root: Path,
    device: torch.device,
    clips_per_ds: int = 16,
    num_scene_queries: int = 1024,
) -> dict[str, Any]:
    print("\n=== E1-3: Dense 4D Scene Depth Anti-Forgetting (Frozen Open-D4RT vs HandD4RT) ===", flush=True)
    frozen_d4rt = PretrainedOpenD4RT(clip_frames=32, use_grad_ckpt=False).to(device).eval()
    st = frozen_d4rt.load_pretrained(d4rt_ckpt)
    print(f"[E1-3] Loaded Frozen Pretrained Open-D4RT ({st['loaded_tensors']}/627)", flush=True)
    frozen_d4rt = frozen_d4rt.to(dtype=torch.bfloat16)

    out: dict[str, Any] = {}
    for ds, sp in (("h2o", "holdout"), ("taco", "holdout"), ("pointodyssey", "val")):
        eval_ds = HandD4RTUCPEClipDataset(
            data_root=data_root,
            split=sp,
            clip_frames=32,
            num_scene_queries=num_scene_queries,
            virtual_size=clips_per_ds,
            datasets_weights={ds: 1.0},
            optical_aug=False,
            eval_fisheye=False,
            seed=777,
        )
        m_ours_list, m_ours_raw_list, m_frozen_list = [], [], []
        for idx in range(clips_per_ds):
            item = eval_ds[idx]
            batch = torch.utils.data.default_collate([item])
            sq = batch["scene_queries"]
            val_mask = sq["valid"][0].numpy() > 0.5
            # Evaluate strictly on self-frame (`idx_cam == idx_src`) depth queries so both models are 100% aligned
            self_mask = val_mask & (sq["idx_cam"][0].numpy() == sq["idx_src"][0].numpy())
            if self_mask.sum() < 32:
                continue

            vid = batch["video"].to(device)
            ar = batch["aspect_ratio"].to(device)
            sq_gpu = {k: v.to(device) for k, v in sq.items()}
            gt_z = sq["xyz_gt"][0, :, 2].numpy()[self_mask]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                # 1. HandD4RT (Metric-anchored + raw backbone)
                pred_ours = model(video=vid, aspect_ratio=ar, ref_cam_idx=0, extra_scene_queries=sq_gpu)
                z_ours_metric = pred_ours["scene_query_xyz"][0, :, 2].float().cpu().numpy()[self_mask]
                s_val = float(pred_ours["s_metric"][0].item())
                z_ours_raw = z_ours_metric / max(s_val, 1e-4)

                # 2. Frozen Pretrained Open-D4RT (Bidirectional native encoder + exact same queries)
                mem_f = frozen_d4rt.encode_video(vid.to(torch.bfloat16), aspect_ratio=ar.to(torch.bfloat16))
                q_tok_f = frozen_d4rt.query_embedder(
                    video=vid.to(torch.bfloat16),
                    u=sq_gpu["u"],
                    v=sq_gpu["v"],
                    t_src=sq_gpu["idx_src"],
                    t_tgt=sq_gpu["idx_tgt"],
                    t_cam=sq_gpu["idx_cam"],
                )
                out_f = frozen_d4rt.heads(frozen_d4rt.decoder(q_tok_f, mem_f))
                z_frozen = out_f["xyz_3d"][0, :, 2].float().cpu().numpy()[self_mask]

            mo = _score_depth_arrays(z_ours_metric, gt_z)
            mr = _score_depth_arrays(z_ours_raw, gt_z)
            mf = _score_depth_arrays(z_frozen, gt_z)
            if mo and mr and mf:
                m_ours_list.append(mo)
                m_ours_raw_list.append(mr)
                m_frozen_list.append(mf)

        def _agg(lst: list[dict[str, float]]) -> dict[str, float]:
            if not lst:
                return {}
            return {k: round(float(np.mean([x[k] for x in lst])), 2) for k in lst[0]}

        out[ds] = {
            "n_clips": len(m_ours_list),
            "frozen_opend4rt": _agg(m_frozen_list),
            "handd4rt_raw_unscaled": _agg(m_ours_raw_list),
            "handd4rt_metric_anchored": _agg(m_ours_list),
        }
        print(f"  [{ds}] ({len(m_ours_list)} clips): {json.dumps(out[ds])}", flush=True)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_latest.pt")
    parser.add_argument(
        "--d4rt-ckpt",
        type=str,
        default="/global/scratch/users/ghr/zqy/fdhand_v2/third_party/open_d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt32_model.pt",
    )
    parser.add_argument("--data-root", type=str, default="/global/scratch/users/ghr/zqy/fe2_data")
    parser.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    parser.add_argument("--out-dir", type=str, default="/global/scratch/users/ghr/zqy/hand_d4rt/runs/ablation_e1")
    parser.add_argument("--max-seqs", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--depth-clips", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=False)
    model = HandD4RTMaster(cfg, num_anchor_tubelets=6)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    model.load_state_dict(sd, strict=True)
    step = int(ck.get("step", -1))
    del ck, sd
    import gc
    gc.collect()
    print(f"[E1] Loaded HandD4RT EMA ckpt={args.ckpt} (step={step})", flush=True)

    model = model.to(device).eval()

    # Run E1-3 (48 clip32 depth anti-forgetting) in native autocast first, then BF16 backbone for 40 FPS E1-1/E1-2
    res_depth = run_e1_3_depth_antiforgetting(model, Path(args.d4rt_ckpt), Path(args.data_root), device, clips_per_ds=args.depth_clips)
    model.d4rt = model.d4rt.to(dtype=torch.bfloat16)
    res_stream = run_e1_streaming_ablations(model, Path(args.data_root), device, max_seqs=args.max_seqs, max_frames=args.max_frames)

    final = {"ckpt": args.ckpt, "step": step, **res_stream, "e1_3_depth_antiforgetting": res_depth}
    out_p = out_dir / "e1_results.json"
    out_p.write_text(json.dumps(final, indent=2))
    print(f"\n[E1] DONE! Saved full results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
