#!/usr/bin/env python3
"""Zero-Retrain A/B Evaluation of Unified Slow-Gauge Sufficient-Statistics Accumulation.

Compares Legacy streaming (scalar output cam averaging + per-frame noisy betas + unprioritized scale)
against Unified Slow-Gauge Sufficient-Statistics streaming (FP64 4x4 cam normal-equation accumulation +
online confidence-weighted wearer shape beta_bar + exact training-equivalent MAP scale prior) on identical
`ckpt_step20000.pt` EMA weights (100% blind `known_cam_params=None`) using `TurboPersistentStaticAnchorStream` (V3).

Suites:
  0. Unit parity & near-axis fisheye poisoning stress test (~1s)
  1. 4.85-min (5,820f) Zero-Shot Xperience-10M: 5-way factorized dissection + beta=0 (~7 min)
  2. Full Unbiased Holdout 600f (ALL eligible H2O / HOT3D / ARCTIC sequences, N=115, zero revisit bonus):
     Legacy vs. Unified All vs. Unified Beta=0 (plus per-subject HOT3D bone-scale correlation & blind f_err%)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_streaming_long_anchor import compute_long_horizon_metrics
from eval_ultralong_minutes import compute_ultralong_gt_metrics, load_xperience_5min
from hand_d4rt.dataset import _load_rgb
from hand_d4rt.hand_d4rt import OPENPOSE21_PARENTS
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import (
    HandD4RTUCPEConfig,
    compute_universal_camera_normal_eqs,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    solve_universal_camera_from_normal_eqs,
)
from hand_d4rt.streaming_fast import FlashCUDAGraphKVCacheEngine, TurboPersistentStaticAnchorStream


def run_unit_tests(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(42)
    out: dict[str, Any] = {}

    # 1. Exact Batch vs 16-Tubelet Online Normal-Equation Parity
    for name, cam_gt in [
        ("offcenter_pinhole", torch.tensor([[165.0, 165.0, 134.0, 121.0, 1.0, 0.0]], device=device)),
        ("equidistant_fisheye", torch.tensor([[110.0, 110.0, 127.5, 127.5, 0.0, 0.0]], device=device)),
    ]:
        xyz_l, uv_l, w_l = [], [], []
        Hx = torch.zeros(1, 4, 4, device=device, dtype=torch.float64)
        gx = torch.zeros(1, 4, device=device, dtype=torch.float64)
        Hy = torch.zeros(1, 4, 4, device=device, dtype=torch.float64)
        gy = torch.zeros(1, 4, device=device, dtype=torch.float64)
        Ex = torch.zeros(1, device=device, dtype=torch.float64)
        Ey = torch.zeros(1, device=device, dtype=torch.float64)
        W = torch.zeros(1, device=device, dtype=torch.float64)
        for _ in range(16):
            xyz = torch.randn(1, 128, 3, device=device)
            xyz[..., 2] = xyz[..., 2].abs() + 0.5
            uv = project_universal_camera(xyz, cam_gt, (256, 256)) + 0.001 * torch.randn(1, 128, 2, device=device)
            w = torch.rand(1, 128, device=device) + 0.05
            xyz_l.append(xyz); uv_l.append(uv); w_l.append(w)
            dHx, dgx, dHy, dgy, dEx, dEy, dW = compute_universal_camera_normal_eqs(xyz, uv, w, (256, 256))
            Hx += dHx.double(); gx += dgx.double(); Hy += dHy.double(); gy += dgy.double()
            Ex += dEx.double(); Ey += dEy.double(); W += dW.double()
        ar = torch.ones(1, 1, device=device)
        cam_batch = estimate_universal_camera_from_queries(
            torch.cat(xyz_l, dim=1), torch.cat(uv_l, dim=1), torch.cat(w_l, dim=1), ar, (256, 256)
        )
        cam_stream = solve_universal_camera_from_normal_eqs(Hx, gx, Hy, gy, Ex, Ey, W, ar, (256, 256))
        diff = float((cam_batch - cam_stream).abs().max().item())
        rel_diff = float(((cam_batch - cam_stream).abs() / cam_batch.abs().clamp(min=1.0)).max().item())
        out[f"parity_{name}_diff"] = diff
        out[f"parity_{name}_rel_diff"] = rel_diff
        print(f"[Unit 1 - {name:20s}] batch_vs_stream max_diff={diff:.2e} rel_diff={rel_diff:.2e} | pred={cam_stream[0].cpu().tolist()}", flush=True)
        assert rel_diff < 1e-4 and diff < 2e-2

    # 2. Near-Axis Poisoning Fisheye Stress Test (16 near-axis + 4 wide-FOV tubelets)
    cam_fish = torch.tensor([[105.0, 105.0, 127.5, 127.5, 0.0, 0.0]], device=device)
    Hx = torch.zeros(1, 4, 4, device=device, dtype=torch.float64)
    gx = torch.zeros(1, 4, device=device, dtype=torch.float64)
    Hy = torch.zeros(1, 4, 4, device=device, dtype=torch.float64)
    gy = torch.zeros(1, 4, device=device, dtype=torch.float64)
    Ex = torch.zeros(1, device=device, dtype=torch.float64)
    Ey = torch.zeros(1, device=device, dtype=torch.float64)
    W = torch.zeros(1, device=device, dtype=torch.float64)
    cam_naive = None
    ar = torch.ones(1, 1, device=device)
    for k in range(20):
        if k < 16:
            z = torch.rand(1, 128, 1, device=device) * 1.0 + 1.0
            xy = (torch.rand(1, 128, 2, device=device) * 2.0 - 1.0) * 0.14 * z
        else:
            z = torch.rand(1, 128, 1, device=device) * 0.5 + 0.5
            xy = (torch.rand(1, 128, 2, device=device) * 2.0 - 1.0) * 1.6 * z
        xyz = torch.cat([xy, z], dim=-1)
        uv = project_universal_camera(xyz, cam_fish, (256, 256))
        w = torch.ones(1, 128, device=device)
        c_obs = estimate_universal_camera_from_queries(xyz, uv, w, ar, (256, 256))
        cam_naive = c_obs if cam_naive is None else (cam_naive * float(k) + c_obs) / float(k + 1)
        dHx, dgx, dHy, dgy, dEx, dEy, dW = compute_universal_camera_normal_eqs(xyz, uv, w, (256, 256))
        Hx += dHx.double(); gx += dgx.double(); Hy += dHy.double(); gy += dgy.double()
        Ex += dEx.double(); Ey += dEy.double(); W += dW.double()
    cam_uni = solve_universal_camera_from_normal_eqs(Hx, gx, Hy, gy, Ex, Ey, W, ar, (256, 256))
    out["near_axis_legacy_fx"] = round(float(cam_naive[0, 0].item()), 3)
    out["near_axis_legacy_alpha"] = round(float(cam_naive[0, 4].item()), 5)
    out["near_axis_unified_fx"] = round(float(cam_uni[0, 0].item()), 3)
    out["near_axis_unified_alpha"] = round(float(cam_uni[0, 4].item()), 5)
    print(
        f"[Unit 2 - Near-Axis Fisheye] GT=(fx=105.0, alpha=0.000) | "
        f"Legacy=(fx={out['near_axis_legacy_fx']:.2f}, alpha={out['near_axis_legacy_alpha']:.4f}) | "
        f"Unified=(fx={out['near_axis_unified_fx']:.2f}, alpha={out['near_axis_unified_alpha']:.4f})",
        flush=True,
    )
    assert abs(out["near_axis_unified_alpha"]) < 0.01

    # 3. Unified MAP Scale Batch vs Online Parity
    log_s_min, log_s_max, log_s_prior, lam0 = math.log(0.22), math.log(1.25), math.log(0.40), 0.35
    w_all = torch.rand(16, 2, 2, 20, device=device)
    r_all = torch.empty(16, 2, 2, 20, device=device).uniform_(0.3, 0.9)
    log_r = torch.log(r_all).clamp(log_s_min - 0.05, log_s_max + 0.05)
    s_batch = torch.exp(((w_all * log_r).sum() + lam0 * log_s_prior) / (w_all.sum() + lam0)).clamp(0.22, 1.25)
    Nk = torch.tensor(lam0 * log_s_prior, device=device)
    Dk = torch.tensor(lam0, device=device)
    for k in range(16):
        Nk = Nk + (w_all[k] * log_r[k]).sum()
        Dk = Dk + w_all[k].sum()
    s_stream = torch.exp((Nk / Dk).clamp(log_s_min, log_s_max))
    s_diff = float((s_batch - s_stream).abs().item())
    out["scale_map_parity_diff"] = s_diff
    print(f"[Unit 3 - Scale MAP Parity] diff={s_diff:.2e}", flush=True)
    assert s_diff < 1e-6

    # 4. Backward Gradient Finite Check (on CPU so zero Triton JIT dependency)
    cpu = torch.device("cpu")
    xyz_g = torch.randn(2, 64, 3, device=cpu, requires_grad=True)
    xyz_pos = torch.cat([xyz_g[..., :2], xyz_g[..., 2:3].abs() + 0.5], dim=-1)
    cam_g = estimate_universal_camera_from_queries(xyz_pos, torch.rand(2, 64, 2, device=cpu), torch.rand(2, 64, device=cpu) + 0.1, torch.ones(2, 1, device=cpu), (256, 256))
    cam_g.sum().backward()
    assert xyz_g.grad is not None and torch.isfinite(xyz_g.grad).all()
    print("[Unit 4 - Backward Gradients] PASS", flush=True)
    return out


def list_unbiased_holdout_units(data_root: Path, ds_name: str, max_seqs: int = 0) -> list[str]:
    idx_p = data_root / ds_name / "index.json"
    raw = json.loads(idx_p.read_text())
    units = raw.get("units", raw)
    ud = data_root / ds_name / "units"
    fd = data_root / ds_name / "frames"
    ex_npz = set(os.listdir(ud))
    ex_frm = set(os.listdir(fd))
    entries: list[tuple[int, str]] = []
    for uid, uinfo in sorted(units.items()):
        if not isinstance(uinfo, dict) or uinfo.get("split") != "holdout":
            continue
        nf = int(uinfo.get("n", 0))
        if nf < 300 or f"{uid}.npz" not in ex_npz or uid not in ex_frm:
            continue
        entries.append((nf, uid))
    uids = [uid for _, uid in sorted(entries, key=lambda x: (-x[0], x[1]))]
    return uids[:max_seqs] if max_seqs > 0 else uids


def load_holdout_unit(data_root: Path, ds_name: str, uid: str, max_frames: int = 600) -> dict[str, Any] | None:
    ud = data_root / ds_name / "units"
    fd = data_root / ds_name / "frames" / uid
    with np.load(ud / f"{uid}.npz", allow_pickle=False) as z:
        cam_valid_all = np.asarray(z["cam_valid"], dtype=bool)
        ok_idx = np.where(cam_valid_all)[0]
        if len(ok_idx) < 200:
            return None
        s0 = int(ok_idx[0])
        nf = len(cam_valid_all)
        s1 = min(nf, s0 + max_frames)
        n_even = ((s1 - s0) // 2) * 2
        if n_even < 200:
            return None
        s1_e = s0 + n_even
        K256 = np.asarray(z["K256"], dtype=np.float32)
        aspect = float(z["aspect"]) if "aspect" in z else 1.0
        cam_T = np.asarray(z["cam_T"][s0:s1_e], dtype=np.float32)
        cam_valid = np.asarray(z["cam_valid"][s0:s1_e], dtype=bool)
        J_cam = np.asarray(z["J_cam"][s0:s1_e], dtype=np.float32)
        hand_valid = np.asarray(z["hand_valid"][s0:s1_e], dtype=bool)

    frames = np.stack([_load_rgb(fd / f"{fi:05d}.jpg", (256, 256)) for fi in range(s0, s1_e)], axis=0)
    parents = list(OPENPOSE21_PARENTS)[1:]
    gt_bone_mm = -1.0
    if hand_valid.any():
        Jv = J_cam[hand_valid]
        gt_bone_mm = float(np.linalg.norm(Jv[:, 1:, :] - Jv[:, parents, :], axis=-1).mean() * 1000.0)
    return {
        "dataset": ds_name,
        "unit_id": uid,
        "subject": uid.split("_")[1] if len(uid.split("_")) >= 2 else uid,
        "num_frames": n_even,
        "video": torch.from_numpy(frames),
        "aspect": aspect,
        "K256": K256,
        "cam_T": torch.from_numpy(cam_T),
        "cam_valid": torch.from_numpy(cam_valid),
        "J_cam": torch.from_numpy(J_cam),
        "hand_valid": torch.from_numpy(hand_valid),
        "gt_bone_mm": gt_bone_mm,
    }


def _save_json(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _mean(xs: list[float]) -> float:
    return round(float(np.mean(xs)), 2) if xs else float("nan")


def _med(xs: list[float]) -> float:
    return round(float(np.median(xs)), 2) if xs else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fe2-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/fe2_data"))
    ap.add_argument("--xperience-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/dataset/xperience_sample"))
    ap.add_argument("--ckpt", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt"))
    ap.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_slow_gauge_ab"))
    ap.add_argument("--max-seqs-per-ds", type=int, default=0, help="0 = ALL unbiased holdout sequences (N=115)")
    ap.add_argument("--holdout-modes", type=str, default="legacy,unified_all", help="Comma-separated holdout modes")
    ap.add_argument("--skip-xperience", action="store_true")
    ap.add_argument("--out-name", type=str, default="slow_gauge_ab_results.json")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / args.out_name
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"[SlowGauge-AB] Device={gpu_name} | PyTorch {torch.__version__}", flush=True)

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "ckpt": str(args.ckpt),
        "unit_tests": run_unit_tests(device),
        "xperience_5min": {},
        "holdout_115_summary": {},
        "holdout_115_per_seq": {},
    }

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = int(payload.get("step", 0))
    report["step"] = step
    model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=False), num_anchor_tubelets=6)
    model.load_state_dict(payload["ema"], strict=True)
    model = model.to(device).eval()
    model.d4rt.encoder.to(torch.bfloat16)
    model.d4rt.decoder.to(torch.bfloat16)
    print(f"[SlowGauge-AB] Loaded EMA step={step}", flush=True)

    shared_kv = FlashCUDAGraphKVCacheEngine(
        model.d4rt, num_tubelets=16, num_anchor_tubelets=6, device=device, dtype=torch.bfloat16, use_cuda_graph=True
    )
    t_w = shared_kv.warmup_common_graphs()
    print(f"[SlowGauge-AB] Pre-captured 16 Encoder CUDA Graphs in {t_w:.2f}s", flush=True)

    def make_runner(cfg: dict[str, Any]) -> TurboPersistentStaticAnchorStream:
        return TurboPersistentStaticAnchorStream(
            model,
            use_static_anchors=True,
            keep_n=1,
            live_ref_mode="sym2",
            smart_p1_refresh=3,
            device=device,
            shared_kv_engine=shared_kv,
            **cfg,
        )

    # ---------------- SUITE 1: 4.85-MIN ZERO-SHOT XPERIENCE-10M (6-WAY FACTORIZED) ----------------
    if not args.skip_xperience:
        print("\n================ SUITE 1: 4.85-MIN ZERO-SHOT XPERIENCE-10M (6-WAY) ================", flush=True)
        xp_seq = load_xperience_5min(args.xperience_dir, keep_rgb_stride=5000)
        xp_configs: list[tuple[str, dict[str, Any]]] = [
            ("legacy",        {"use_unified_slow_gauge": False}),
            ("cam_only",      {"use_unified_slow_gauge": False, "use_cam_normal_accum": True}),
            ("beta_only",     {"use_unified_slow_gauge": False, "use_beta_accum": True}),
            ("scale_only",    {"use_unified_slow_gauge": False, "use_unified_scale": True}),
            ("unified_all",   {"use_unified_slow_gauge": True}),
            ("unified_beta0", {"use_unified_slow_gauge": True, "force_zero_betas": True}),
        ]
        # Warm up decoder graphs once on first 120f
        _warm_r = make_runner({"use_unified_slow_gauge": True})
        _ = _warm_r.run_sequence(xp_seq["video"][:120], aspect_ratio=xp_seq["aspect"])
        torch.cuda.synchronize(device)

        for cname, cfg in xp_configs:
            runner = make_runner(cfg)
            torch.cuda.reset_peak_memory_stats(device)
            res = runner.run_sequence(xp_seq["video"], aspect_ratio=xp_seq["aspect"], return_extra=True)
            met, _ = compute_ultralong_gt_metrics(res, xp_seq)
            report["xperience_5min"][cname] = met
            print(
                f"  [{cname:14s}] {met['fps']:5.1f} FPS | Peak={met['peak_vram_mb']:.0f}MB | "
                f"ATE all={met['ate_all_mm']:5.2f} med={met['ate_med_mm']:5.2f} fmin={met['ate_final_min_mm']:5.2f}mm | "
                f"Rot={met['rot_all_deg']:.2f}deg | MANO cam={met['mano_cam_mm']:5.1f} w={met['mano_world_all_mm']:5.1f} PA={met['pa_mpjpe_mm']:.2f} | "
                f"fx={met['fx_256_pred']:.1f}/{met['fx_256_gt']:.1f} alpha={met['alpha_pred']:.3f} s={met['s_metric_late']:.3f}",
                flush=True,
            )
        _save_json(out_json, report)

    # ---------------- SUITE 2: FULL UNBIASED 115-SEQ 600F HOLDOUT ----------------
    print("\n================ SUITE 2: UNBIASED HOLDOUT 600F (H2O / HOT3D / ARCTIC) ================", flush=True)
    all_mode_cfgs: dict[str, dict[str, Any]] = {
        "legacy":        {"use_unified_slow_gauge": False},
        "cam_only":      {"use_unified_slow_gauge": False, "use_cam_normal_accum": True},
        "beta_only":     {"use_unified_slow_gauge": False, "use_beta_accum": True},
        "scale_only":    {"use_unified_slow_gauge": False, "use_unified_scale": True},
        "unified_all":   {"use_unified_slow_gauge": True},
        "unified_beta0": {"use_unified_slow_gauge": True, "force_zero_betas": True},
    }
    req_modes = [m.strip() for m in args.holdout_modes.split(",") if m.strip()]
    holdout_modes: list[tuple[str, dict[str, Any]]] = [(m, all_mode_cfgs[m]) for m in req_modes]
    runners = {m: make_runner(cfg) for m, cfg in holdout_modes}
    for r in runners.values():
        r.warmup_helpers()

    for ds in ("h2o", "hot3d", "arctic"):
        uids = list_unbiased_holdout_units(args.fe2_root, ds, max_seqs=args.max_seqs_per_ds)
        print(f"\n--- Dataset {ds.upper()}: {len(uids)} unbiased holdout sequences ---", flush=True)
        ds_records: dict[str, list[dict[str, Any]]] = {m: [] for m, _ in holdout_modes}
        t_ds0 = time.perf_counter()
        for idx, uid in enumerate(uids):
            seq = load_holdout_unit(args.fe2_root, ds, uid, max_frames=600)
            if seq is None:
                continue
            gt_fx = float(seq["K256"][0, 0])
            for m, _ in holdout_modes:
                res = runners[m].run_sequence(seq["video"], aspect_ratio=seq["aspect"], return_extra=True)
                met = compute_long_horizon_metrics(res, seq)
                cam_h = res["cam_hist"].numpy()
                s_h = res["s_hist"].numpy()
                fx_pred = float(cam_h[-1, 0])
                f_err_pct = abs(fx_pred - gt_fx) / max(gt_fx, 1.0) * 100.0
                rec = {
                    "unit_id": uid,
                    "subject": seq["subject"],
                    "gt_bone_mm": round(seq["gt_bone_mm"], 3),
                    "s_final": round(float(s_h[-1]), 5),
                    "fx_pred": round(fx_pred, 2),
                    "fx_gt": round(gt_fx, 2),
                    "f_err_pct": round(f_err_pct, 2),
                    "alpha_final": round(float(cam_h[-1, 4]), 4),
                    "mano_cam_mm": met["mano_cam_mm"],
                    "mano_world_all_mm": met["mano_world_all_mm"],
                    "mano_world_late_mm": met["mano_world_late_mm"],
                    "ate_all_mm": met["ate_all_mm"],
                    "ate_late_mm": met["ate_late_mm"],
                    "rot_late_deg": met["rot_late_deg"],
                    "fps": met["fps"],
                }
                ds_records[m].append(rec)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(uids):
                print(f"  [{ds}] {idx + 1}/{len(uids)} done ({time.perf_counter() - t_ds0:.1f}s)", flush=True)

        report["holdout_115_per_seq"][ds] = ds_records
        report["holdout_115_summary"][ds] = {}
        for m, _ in holdout_modes:
            recs = ds_records[m]
            # Per-subject bone correlation (HOT3D)
            by_subj: dict[str, tuple[list[float], list[float]]] = {}
            for r in recs:
                if r["gt_bone_mm"] > 0:
                    by_subj.setdefault(r["subject"], ([], []))[0].append(r["gt_bone_mm"])
                    by_subj[r["subject"]][1].append(r["s_final"])
            subj_r = None
            if len(by_subj) >= 4:
                xb = np.array([np.mean(v[0]) for v in by_subj.values()])
                ys = np.array([np.mean(v[1]) for v in by_subj.values()])
                if xb.std() > 1e-6 and ys.std() > 1e-6:
                    subj_r = round(float(np.corrcoef(xb, ys)[0, 1]), 4)
            s_obj = {
                "n_seqs": len(recs),
                "mano_cam_mm": _mean([r["mano_cam_mm"] for r in recs]),
                "mano_world_all_mm": _mean([r["mano_world_all_mm"] for r in recs]),
                "mano_world_med_mm": _med([r["mano_world_all_mm"] for r in recs]),
                "mano_world_late_mm": _mean([r["mano_world_late_mm"] for r in recs]),
                "ate_all_mm": _mean([r["ate_all_mm"] for r in recs]),
                "ate_late_mm": _mean([r["ate_late_mm"] for r in recs]),
                "rot_late_deg": _mean([r["rot_late_deg"] for r in recs]),
                "f_err_pct": _mean([r["f_err_pct"] for r in recs]),
                "fps": _mean([r["fps"] for r in recs]),
                "subj_bone_scale_pearson_r": subj_r,
            }
            report["holdout_115_summary"][ds][m] = s_obj
            print(
                f"  [{ds:6s} | {m:13s}] N={s_obj['n_seqs']} | {s_obj['fps']:5.1f} FPS | "
                f"Cam={s_obj['mano_cam_mm']:5.2f} W={s_obj['mano_world_all_mm']:5.2f} (med {s_obj['mano_world_med_mm']:5.2f}) "
                f"W-L={s_obj['mano_world_late_mm']:5.2f} | ATE={s_obj['ate_all_mm']:5.2f} Rot-L={s_obj['rot_late_deg']:.2f}deg | "
                f"f_err={s_obj['f_err_pct']:.2f}% | r={s_obj['subj_bone_scale_pearson_r']}",
                flush=True,
            )
        _save_json(out_json, report)

    # Compute 3-dataset equal-weight mean
    mean3: dict[str, Any] = {}
    for m, _ in holdout_modes:
        ds_list = [report["holdout_115_summary"][d][m] for d in ("h2o", "hot3d", "arctic")]
        mean3[m] = {
            "n_seqs": sum(x["n_seqs"] for x in ds_list),
            **{
                k: _mean([x[k] for x in ds_list])
                for k in ("mano_cam_mm", "mano_world_all_mm", "mano_world_med_mm", "mano_world_late_mm", "ate_all_mm", "ate_late_mm", "rot_late_deg", "f_err_pct", "fps")
            },
        }
    report["holdout_115_summary"]["MEAN_3DS"] = mean3
    _save_json(out_json, report)

    print("\n================ 3-DATASET EQUAL-WEIGHT MEAN (N=115 UNBIASED 600F) ================", flush=True)
    for m, _ in holdout_modes:
        x = mean3[m]
        print(
            f"  [MEAN3 | {m:13s}] {x['fps']:5.1f} FPS | Cam={x['mano_cam_mm']:5.2f} W={x['mano_world_all_mm']:5.2f} "
            f"(med {x['mano_world_med_mm']:5.2f}) W-L={x['mano_world_late_mm']:5.2f} | "
            f"ATE={x['ate_all_mm']:5.2f} Rot-L={x['rot_late_deg']:.2f}deg | f_err={x['f_err_pct']:.2f}%",
            flush=True,
        )
    print(f"\n[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
