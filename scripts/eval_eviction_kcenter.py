#!/usr/bin/env python3
"""Focused 5-sequence A/B for exact Max-Min SE(3) k-center spatial-dispersion anchor eviction."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_streaming_long_anchor import compute_long_horizon_metrics
from eval_tier1_23 import load_uncut_hot3d_sequences
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_fast import FlashCUDAGraphKVCacheEngine, TurboPersistentStaticAnchorStream

CHURN_UIDS = [
    "H3D_P0001_a68492d5",
    "H3D_P0001_9b6feab7",
    "H3D_P0015_42b8b389",
    "H3D_P0001_8d136980",
    "H3D_P0011_72efb935",
]


def main() -> None:
    fe2_root = Path("/global/scratch/users/ghr/zqy/fe2_data")
    ckpt = Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    out_path = Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_tier1_23/eviction_kcenter_results.json")

    device = torch.device("cuda")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=mano_dir, use_grad_ckpt=False), num_anchor_tubelets=6)
    model.load_state_dict(payload["ema"], strict=True)
    model = model.to(device).eval()
    model.d4rt.encoder.to(torch.bfloat16)
    model.d4rt.decoder.to(torch.bfloat16)

    shared_kv = FlashCUDAGraphKVCacheEngine(
        model.d4rt, num_tubelets=16, num_anchor_tubelets=6, device=device, dtype=torch.bfloat16, use_cuda_graph=True
    )
    shared_kv.warmup_common_graphs()

    all_top10 = load_uncut_hot3d_sequences(fe2_root, top_k=10)
    seqs = [s for s in all_top10 if s["unit_id"] in CHURN_UIDS]
    print(f"[k-center A/B] Loaded {len(seqs)} eviction-triggered multi-minute HOT3D sequences", flush=True)

    policies = ("coverage", "coverage_existing")
    runners = {
        pol: TurboPersistentStaticAnchorStream(
            model, keep_n=1, live_ref_mode="sym2", smart_p1_refresh=3, use_unified_slow_gauge=True,
            use_kabsch_graph=True, promote_check_interval=1, anchor_eviction=pol, device=device, shared_kv_engine=shared_kv
        )
        for pol in policies
    }

    per_pol: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    for seq in seqs:
        print(f"\n  Seq {seq['unit_id']} ({seq['num_frames']}f = {seq['num_frames']/30.0:.1f}s, path={seq['path_m']}m):", flush=True)
        for pol in policies:
            res = runners[pol].run_sequence(seq["video"], aspect_ratio=seq["aspect"])
            m = compute_long_horizon_metrics(res, seq)
            rec = {
                "unit_id": seq["unit_id"],
                "num_frames": seq["num_frames"],
                "path_m": seq["path_m"],
                "num_promoted": len(res["promoted_frames"]),
                "ate_all_mm": m["ate_all_mm"],
                "ate_late_mm": m["ate_late_mm"],
                "mano_world_all_mm": m["mano_world_all_mm"],
                "mano_world_late_mm": m["mano_world_late_mm"],
                "rot_late_deg": m["rot_late_deg"],
                "fps": m["fps"],
            }
            per_pol[pol].append(rec)
            print(
                f"    [{pol:18s}] prom={rec['num_promoted']:2d} | {rec['fps']:5.1f} FPS | "
                f"ATE={rec['ate_all_mm']:6.1f} late={rec['ate_late_mm']:6.1f} | "
                f"W={rec['mano_world_all_mm']:6.1f} W-L={rec['mano_world_late_mm']:6.1f} | Rot-L={rec['rot_late_deg']:5.2f}deg",
                flush=True,
            )

    summary: dict[str, Any] = {}
    print("\n================ SUMMARY (5 EVICTION-TRIGGERED MULTI-MIN SEQS) ================", flush=True)
    for pol in policies:
        recs = per_pol[pol]
        summary[pol] = {
            "n": len(recs),
            "ate_all_mean": round(float(np.mean([r["ate_all_mm"] for r in recs])), 2),
            "ate_all_med": round(float(np.median([r["ate_all_mm"] for r in recs])), 2),
            "ate_late_mean": round(float(np.mean([r["ate_late_mm"] for r in recs])), 2),
            "world_all_mean": round(float(np.mean([r["mano_world_all_mm"] for r in recs])), 2),
            "world_all_med": round(float(np.median([r["mano_world_all_mm"] for r in recs])), 2),
            "world_late_mean": round(float(np.mean([r["mano_world_late_mm"] for r in recs])), 2),
            "rot_late_mean": round(float(np.mean([r["rot_late_deg"] for r in recs])), 2),
            "fps_mean": round(float(np.mean([r["fps"] for r in recs])), 1),
        }
        x = summary[pol]
        print(
            f"  [{pol:18s}] n={x['n']} | {x['fps_mean']:5.1f} FPS | "
            f"ATE={x['ate_all_mean']:6.2f} (med {x['ate_all_med']:5.2f}) late={x['ate_late_mean']:6.2f} | "
            f"W={x['world_all_mean']:6.2f} (med {x['world_all_med']:5.2f}) W-L={x['world_late_mean']:6.2f} | Rot-L={x['rot_late_mean']:.2f}deg",
            flush=True,
        )
    out_path.write_text(json.dumps({"summary": summary, "per_seq": per_pol}, indent=2))
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
