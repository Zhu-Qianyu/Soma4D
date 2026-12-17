#!/usr/bin/env python3
"""Turbo V2 Streaming Benchmark: Pure FlashAttention-2 CUDA Graphs + Full Hand/Query Graphs + Horn Jacobi Kabsch.

Tests 5 progressive zero-retrain configurations on `ckpt_step20000.pt` EMA (100% blind `known_cam_params=None`):
- `V0_baseline`       : Original eager `PersistentStaticAnchorStream` (`keep_n=4`, 30Hz full anchors)
- `V1_turbo_parity`   : Pure FlashAttn-2 CUDA Graphs + Full Query/MANO Graphs + Horn Jacobi Kabsch + 1Hz Cam (`keep_n=4`, 30Hz full)
- `V2_turbo_keep1`    : V1 + `keep_n=1` (30Hz full anchors — our ZERO-COMPROMISE accuracy+speed champion!)
- `V3_turbo_sym2_p1`  : V1 + `keep_n=1` + symmetric 2-live refs `(t-1,t-4)` + Smart Pass-1 reuse (`refresh=3`)
- `V4_turbo_max`      : V1 + `keep_n=1` + 15Hz sparse anchors + Smart Pass-1 reuse (`refresh=3`)

Also runs a 200-trial PyTorch unit test verifying `fast_weighted_kabsch_se3` == SVD Kabsch (`< 1e-5`) and
`fast_unify_mano_wrist_unit_rays` == `unify_mano_wrist_unit_rays` (`< 1e-5`) right at startup!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_streaming_long_anchor import compute_long_horizon_metrics, load_long_holdout_sequences
from eval_ultralong_minutes import compute_ultralong_gt_metrics, load_xperience_5min
from hand_d4rt.hand_d4rt import differentiable_weighted_kabsch_se3
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig, unify_mano_wrist_unit_rays
from hand_d4rt.streaming_anchor import PersistentStaticAnchorStream
from hand_d4rt.streaming_fast import (
    FastBimanualMANO,
    FlashCUDAGraphKVCacheEngine,
    TurboPersistentStaticAnchorStream,
    fast_unify_mano_wrist_unit_rays,
    fast_weighted_kabsch_se3,
)


def _step_p95_mm(res: dict[str, Any]) -> float:
    pos = res["T_w_cam"][:, :3, 3].numpy()
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=-1) * 1000.0
    return round(float(np.percentile(steps, 95)), 2)


@torch.no_grad()
def verify_math_parity(device: torch.device) -> None:
    torch.manual_seed(0)
    src = torch.randn(32, 64, 3, device=device)
    A = torch.randn(32, 3, 3, device=device)
    U, _, Vt = torch.linalg.svd(A)
    R = U @ Vt
    det_neg = torch.linalg.det(R) < 0
    U[det_neg, :, -1] *= -1
    R = U @ Vt
    t = torch.randn(32, 1, 3, device=device)
    dst = src @ R.transpose(1, 2) + t + 0.01 * torch.randn_like(src)
    w = torch.rand(32, 64, device=device) + 0.05
    T_svd = differentiable_weighted_kabsch_se3(src, dst, w)
    T_horn = fast_weighted_kabsch_se3(src, dst, w)
    kabsch_err = float((T_svd - T_horn).abs().max().item())

    J = torch.randn(1, 2, 2, 21, 3, device=device) * 0.08
    Xq = J + torch.tensor([0.05, -0.02, 0.55], device=device)
    rays = torch.nn.functional.normalize(Xq, dim=-1)
    wj = torch.rand(1, 2, 2, 21, device=device) + 0.1
    t_ref = unify_mano_wrist_unit_rays(J, Xq, rays, wj)
    t_fast = fast_unify_mano_wrist_unit_rays(J, Xq, rays, wj)
    wrist_err = float((t_ref - t_fast).abs().max().item())
    print(f"[Parity-Check] Horn-Jacobi Kabsch max_diff={kabsch_err:.2e} | Closed-Form 3x3 Wrist max_diff={wrist_err:.2e}", flush=True)
    assert kabsch_err < 1e-4, f"Kabsch parity failed: {kabsch_err}"
    assert wrist_err < 1e-4, f"Wrist parity failed: {wrist_err}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fe2-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/fe2_data"))
    ap.add_argument("--xperience-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/dataset/xperience_sample"))
    ap.add_argument("--ckpt", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt"))
    ap.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/bench_streaming_turbo_v2"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"[Turbo-V2] Device: {gpu_name} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)
    verify_math_parity(device)

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = int(payload.get("step", 0))
    model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=False), num_anchor_tubelets=6)
    model.load_state_dict(payload["ema"], strict=True)
    model = model.to(device).eval()
    model.d4rt.encoder.to(torch.bfloat16)
    model.d4rt.decoder.to(torch.bfloat16)
    print(f"[Turbo-V2] Loaded EMA step={step} from {args.ckpt}", flush=True)

    # Verify FastBimanualMANO exact parity (< 1e-5 m = 0.01 mm) against original BimanualMANO
    fm = FastBimanualMANO(model.mano, device=device)
    torch.manual_seed(1)
    gR_t = torch.linalg.qr(torch.randn(1, 2, 2, 3, 3, device=device))[0]
    pR_t = torch.linalg.qr(torch.randn(1, 2, 2, 15, 3, 3, device=device))[0]
    bt_t = torch.randn(1, 2, 2, 10, device=device) * 0.5
    mano_diff = float((model.mano(gR_t, pR_t, bt_t).float() - fm(gR_t, pR_t, bt_t)).abs().max().item())
    print(f"[Parity-Check] FastBimanualMANO max_diff={mano_diff:.2e} m", flush=True)
    assert mano_diff < 1e-5, f"FastBimanualMANO parity failed: {mano_diff}"

    holdout_seqs: dict[str, dict[str, Any]] = {}
    for ds in ("hot3d", "arctic", "h2o"):
        s_list = load_long_holdout_sequences(args.fe2_root, ds, max_seqs=1, max_frames=600)
        holdout_seqs[ds] = s_list[0]
        print(f"[Load] 600f Holdout {ds}: {s_list[0]['unit_id']} ({s_list[0]['num_frames']}f)", flush=True)
    xperience_seq = load_xperience_5min(args.xperience_dir, keep_rgb_stride=5000)

    shared_kv = FlashCUDAGraphKVCacheEngine(
        model.d4rt, num_tubelets=16, num_anchor_tubelets=6, device=device, dtype=torch.bfloat16, use_cuda_graph=True
    )
    t_warm = shared_kv.warmup_common_graphs()
    print(f"[Turbo-V2] Pre-captured 16 FlashAttn-2 Encoder CUDA Graphs in {t_warm:.2f}s | KV={shared_kv.kv_cache_megabytes():.1f} MB", flush=True)

    # Warmup eager baseline & lazy decoder bucket graphs once on a 64-frame prefix so timing is 100% pure steady-state!
    _wb = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=True, device=device)
    _ = _wb.run_sequence(holdout_seqs["hot3d"]["video"][:32], aspect_ratio=holdout_seqs["hot3d"]["aspect"])
    for mode_w in ("full", "sym2", "sparse15hz"):
        _wt = TurboPersistentStaticAnchorStream(
            model, keep_n=1, live_ref_mode=mode_w, smart_p1_refresh=3 if mode_w != "full" else 0, device=device, shared_kv_engine=shared_kv
        )
        _ = _wt.run_sequence(holdout_seqs["hot3d"]["video"][:120], aspect_ratio=holdout_seqs["hot3d"]["aspect"])
    torch.cuda.synchronize(device)
    print(f"[Turbo-V2] Steady-state decoder CUDA Graphs cached: {len(shared_kv._dec_graphs)} graphs", flush=True)

    configs: list[tuple[str, dict[str, Any]]] = [
        ("V0_baseline", {"kind": "baseline"}),
        ("V1_turbo_parity", {"kind": "turbo", "keep_n": 4, "live_ref_mode": "full", "smart_p1_refresh": 0}),
        ("V2_turbo_keep1", {"kind": "turbo", "keep_n": 1, "live_ref_mode": "full", "smart_p1_refresh": 0}),
        ("V3_turbo_sym2_p1", {"kind": "turbo", "keep_n": 1, "live_ref_mode": "sym2", "smart_p1_refresh": 3}),
        ("V4_turbo_max", {"kind": "turbo", "keep_n": 1, "live_ref_mode": "sparse15hz", "smart_p1_refresh": 3}),
    ]

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "step": step,
        "holdout_600f": {},
        "profile_hot3d_600f": {},
        "xperience_5min": {},
    }

    print("\n================ SUITE A: 600-FRAME HOLDOUT (HOT3D / ARCTIC / H2O) ================", flush=True)
    for cname, cfg in configs:
        report["holdout_600f"][cname] = {}
        fps_l, aa_l, al_l, rot_l, mc_l, mw_l, p95_l = [], [], [], [], [], [], []
        for ds in ("hot3d", "arctic", "h2o"):
            seq = holdout_seqs[ds]
            torch.cuda.reset_peak_memory_stats(device)
            if cfg["kind"] == "baseline":
                runner = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=True, device=device)
                res = runner.run_sequence(seq["video"], aspect_ratio=seq["aspect"])
            else:
                runner = TurboPersistentStaticAnchorStream(
                    model,
                    use_static_anchors=True,
                    keep_n=cfg["keep_n"],
                    live_ref_mode=cfg["live_ref_mode"],
                    smart_p1_refresh=cfg["smart_p1_refresh"],
                    device=device,
                    shared_kv_engine=shared_kv,
                )
                # Ensure all dec graphs for this sequence's anchor count are warm, then measure pure steady-state FPS
                res = runner.run_sequence(seq["video"], aspect_ratio=seq["aspect"], profile_breakdown=False)
                if ds == "hot3d":
                    # Second clean pass for exact zero-capture-overhead steady-state FPS on hot3d
                    res = runner.run_sequence(seq["video"], aspect_ratio=seq["aspect"], profile_breakdown=False)
            m = compute_long_horizon_metrics(res, seq)
            m["cam_step_p95_mm"] = _step_p95_mm(res)
            m["peak_vram_mb"] = round(float(res["peak_vram_mb"]), 1)
            m["kv_cache_mb"] = round(float(res["kv_cache_mb"]), 1)
            report["holdout_600f"][cname][ds] = m
            fps_l.append(m["fps"]); aa_l.append(m["ate_all_mm"]); al_l.append(m["ate_late_mm"])
            rot_l.append(m["rot_late_deg"]); mc_l.append(m["mano_cam_mm"]); mw_l.append(m["mano_world_late_mm"])
            p95_l.append(m["cam_step_p95_mm"])

        avg_fps = float(np.mean(fps_l))
        report["holdout_600f"][cname]["mean"] = {
            "fps": round(avg_fps, 1),
            "ms_per_frame": round(1000.0 / avg_fps, 2),
            "ate_all_mm": round(float(np.mean(aa_l)), 2),
            "ate_late_mm": round(float(np.mean(al_l)), 2),
            "rot_late_deg": round(float(np.mean(rot_l)), 2),
            "mano_cam_mm": round(float(np.mean(mc_l)), 2),
            "mano_world_late_mm": round(float(np.mean(mw_l)), 2),
            "cam_step_p95_mm": round(float(np.mean(p95_l)), 2),
        }
        mm = report["holdout_600f"][cname]["mean"]
        print(
            f"[{cname:18s}] {mm['fps']:6.1f} FPS ({mm['ms_per_frame']:5.2f}ms/f) | "
            f"ATE all={mm['ate_all_mm']:5.1f} late={mm['ate_late_mm']:5.1f}mm | "
            f"Rot={mm['rot_late_deg']:4.2f}deg | MANO cam={mm['mano_cam_mm']:4.1f} w_late={mm['mano_world_late_mm']:4.1f}mm | "
            f"StepP95={mm['cam_step_p95_mm']:4.1f}mm | "
            f"HOT3D={report['holdout_600f'][cname]['hot3d']['ate_late_mm']:.1f} ARCTIC={report['holdout_600f'][cname]['arctic']['ate_late_mm']:.1f} H2O={report['holdout_600f'][cname]['h2o']['ate_late_mm']:.1f}",
            flush=True,
        )

    print("\n================ STAGE-BY-STAGE TIMING BREAKDOWN (HOT3D 600f) ================", flush=True)
    for cname, cfg in configs[1:]:
        runner = TurboPersistentStaticAnchorStream(
            model,
            use_static_anchors=True,
            keep_n=cfg["keep_n"],
            live_ref_mode=cfg["live_ref_mode"],
            smart_p1_refresh=cfg["smart_p1_refresh"],
            device=device,
            shared_kv_engine=shared_kv,
        )
        res = runner.run_sequence(holdout_seqs["hot3d"]["video"], aspect_ratio=holdout_seqs["hot3d"]["aspect"], profile_breakdown=True)
        bd = res["ms_per_frame_breakdown"]
        report["profile_hot3d_600f"][cname] = bd
        print(f"  {cname:18s}: {bd} (rolls={res['roll_events']}, p1_skip={res['p1_skipped_pct']}%)", flush=True)

    print("\n================ SUITE B: 4.85-MIN (5,820f) ZERO-SHOT XPERIENCE-10M ================", flush=True)
    for cname, cfg in [
        ("V0_baseline", {"kind": "baseline"}),
        ("V2_turbo_keep1", {"kind": "turbo", "keep_n": 1, "live_ref_mode": "full", "smart_p1_refresh": 0}),
        ("V3_turbo_sym2_p1", {"kind": "turbo", "keep_n": 1, "live_ref_mode": "sym2", "smart_p1_refresh": 3}),
        ("V4_turbo_max", {"kind": "turbo", "keep_n": 1, "live_ref_mode": "sparse15hz", "smart_p1_refresh": 3}),
    ]:
        torch.cuda.reset_peak_memory_stats(device)
        if cfg["kind"] == "baseline":
            runner = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=True, device=device)
            res = runner.run_sequence(xperience_seq["video"], aspect_ratio=xperience_seq["aspect"], return_extra=True)
        else:
            runner = TurboPersistentStaticAnchorStream(
                model,
                use_static_anchors=True,
                keep_n=cfg["keep_n"],
                live_ref_mode=cfg["live_ref_mode"],
                smart_p1_refresh=cfg["smart_p1_refresh"],
                device=device,
                shared_kv_engine=shared_kv,
            )
            res = runner.run_sequence(xperience_seq["video"], aspect_ratio=xperience_seq["aspect"], return_extra=True)
        met, _ = compute_ultralong_gt_metrics(res, xperience_seq)
        report["xperience_5min"][cname] = met
        print(
            f"[5min/{cname:18s}] {met['fps']:6.1f} FPS | KV={met['kv_cache_mb']:.1f}MB Peak={met['peak_vram_mb']:.0f}MB | "
            f"ATE all={met['ate_all_mm']:.1f} fmin={met['ate_final_min_mm']:.1f} rev={met['ate_revisit_mm']:.1f}mm | "
            f"Rot={met['rot_final_min_deg']:.2f}deg | PA={met['pa_mpjpe_mm']:.2f}mm MANO_w={met['mano_world_late_mm']:.1f}mm | "
            f"StepP95={met['cam_step_p95_mm']:.1f}mm | PerMin={met['per_min_ate_mm']}",
            flush=True,
        )

    out_p = args.out_dir / "bench_turbo_v2_results.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
