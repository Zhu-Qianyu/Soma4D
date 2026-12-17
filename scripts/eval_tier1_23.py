#!/usr/bin/env python3
"""Tier 1 #2 & #3 Benchmark: Full CUDA-Graphed Horn-Power Kabsch (100+ FPS) + Coverage-Aware LRU Anchor Eviction.

Suites:
  0. Unit tests: Horn Matrix-Squaring vs SVD/Jacobi (500 diverse trials incl. reflections/planar/180deg),
     Full-Graph vs Eager Kabsch trajectory parity on 600f HOT3D, and LRU/Coverage eviction policy logic.
  1. Speed & Stage-Breakdown Showdown (600f HOT3D/ARCTIC/H2O + 4.85-min Zero-Shot Xperience-10M):
     - `V3_eager_kab`   : Previous V3 (`use_kabsch_graph=False`, `fifo`)
     - `V3_graph_p1`    : Full 2-frame Kabsch Graph + Horn-Power + `lru_coverage` (`promote_check_interval=1`)
     - `V3_graph_p4`    : Full 2-frame Kabsch Graph + Horn-Power + `lru_coverage` (`promote_check_interval=4`)
     - `V4_graph_max`   : `sparse15hz` + Full 2-frame Kabsch Graph + `promote_check_interval=4` + `lru_coverage`
  2. Multi-Minute Anchor Eviction A/B (`fifo` vs `lru` vs `lru_coverage`) on the 10 longest uncut
     HOT3D holdout sequences (3,600-4,654 frames each, max anchor churn!).
"""

from __future__ import annotations

import argparse
import json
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

from eval_streaming_long_anchor import compute_long_horizon_metrics, load_long_holdout_sequences
from eval_ultralong_minutes import compute_ultralong_gt_metrics, load_xperience_5min
from hand_d4rt.dataset import _load_rgb
from hand_d4rt.hand_d4rt import differentiable_weighted_kabsch_se3
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_anchor import AnchorSlotState, _select_anchor_eviction_slot
from hand_d4rt.streaming_fast import (
    FlashCUDAGraphKVCacheEngine,
    TurboPersistentStaticAnchorStream,
    _horn_3x3_to_R_jacobi,
    _horn_3x3_to_R_power,
    fast_weighted_kabsch_se3,
)


def _step_p95_mm(res: dict[str, Any]) -> float:
    pos = res["T_w_cam"][:, :3, 3].numpy()
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=-1) * 1000.0
    return round(float(np.percentile(steps, 95)), 2)


@torch.no_grad()
def run_unit_tests(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(0)
    out: dict[str, Any] = {}

    # 1. Horn Matrix-Squaring vs SVD across 500 diverse 3D Kabsch trials (general, noisy, planar, reflections, 180deg)
    B = 500
    src = torch.randn(B, 64, 3, device=device)
    # Make trials 300..399 near-planar (z scaled 0.05) and 400..499 have noisy reflections
    src[300:400, :, 2] *= 0.05
    A = torch.randn(B, 3, 3, device=device)
    U, _, Vt = torch.linalg.svd(A)
    R = U @ Vt
    neg = torch.linalg.det(R) < 0
    U[neg, :, -1] *= -1
    R = U @ Vt
    # Force trials 250..299 to near-180 deg rotations around random axes
    axes = torch.nn.functional.normalize(torch.randn(50, 3, device=device), dim=-1)
    R_180 = 2.0 * axes.unsqueeze(-1) * axes.unsqueeze(-2) - torch.eye(3, device=device).unsqueeze(0)
    R[250:300] = R_180
    t = torch.randn(B, 1, 3, device=device)
    dst = src @ R.transpose(1, 2) + t + 0.02 * torch.randn_like(src)
    # Force reflections in trials 400..499
    dst[400:500, :, 0] *= -1.0
    w = torch.rand(B, 64, device=device) + 0.05

    T_svd = differentiable_weighted_kabsch_se3(src, dst, w)
    T_pow = fast_weighted_kabsch_se3(src, dst, w, horn_rot_fn=_horn_3x3_to_R_power)
    T_jac = fast_weighted_kabsch_se3(src, dst, w, horn_rot_fn=_horn_3x3_to_R_jacobi)

    # Compare objective value & pose diff on well-posed trials (0..399) and objective parity on reflections (400..499)
    diff_general = float((T_svd[:400] - T_pow[:400]).abs().max().item())
    diff_vs_jac = float((T_jac[:400] - T_pow[:400]).abs().max().item())
    det_min = float(torch.linalg.det(T_pow[:, :3, :3]).min().item())
    # Objective parity across ALL 500 trials (incl. reflections)
    pred_svd = (src @ T_svd[:, :3, :3].transpose(1, 2)) + T_svd[:, :3, 3].unsqueeze(1)
    pred_pow = (src @ T_pow[:, :3, :3].transpose(1, 2)) + T_pow[:, :3, 3].unsqueeze(1)
    obj_svd = (w * (pred_svd - dst).square().sum(dim=-1)).sum(dim=-1)
    obj_pow = (w * (pred_pow - dst).square().sum(dim=-1)).sum(dim=-1)
    obj_gap = float((obj_pow - obj_svd).abs().max().item())
    out.update({
        "horn_power_vs_svd_max_diff": diff_general,
        "horn_power_vs_jacobi_max_diff": diff_vs_jac,
        "horn_power_det_min": det_min,
        "horn_power_obj_gap_500": obj_gap,
    })
    print(
        f"[Unit 1 - Horn Power (500 trials)] vs_SVD={diff_general:.2e} | vs_Jacobi={diff_vs_jac:.2e} | "
        f"obj_gap={obj_gap:.2e} | min_det={det_min:.6f}",
        flush=True,
    )
    assert diff_general < 5e-4 and obj_gap < 1e-3 and det_min > 0.999

    # 2. Micro-benchmark pure 3x3->R Horn kernel speed (Jacobi vs Power, 2000 iters)
    M_bench = torch.randn(1, 3, 3, device=device)
    for _ in range(50):
        _ = _horn_3x3_to_R_jacobi(M_bench)
        _ = _horn_3x3_to_R_power(M_bench)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(400):
        _ = _horn_3x3_to_R_jacobi(M_bench)
    torch.cuda.synchronize(device)
    ms_jac = (time.perf_counter() - t0) * 1000.0 / 400.0
    t0 = time.perf_counter()
    for _ in range(400):
        _ = _horn_3x3_to_R_power(M_bench)
    torch.cuda.synchronize(device)
    ms_pow = (time.perf_counter() - t0) * 1000.0 / 400.0
    out["eager_horn_jacobi_ms"] = round(ms_jac, 3)
    out["eager_horn_power_ms"] = round(ms_pow, 3)
    print(f"[Unit 2 - Horn Microbench] Eager Jacobi={ms_jac:.3f}ms vs Eager Power={ms_pow:.3f}ms ({ms_jac/max(ms_pow,1e-6):.1f}x faster!)", flush=True)

    # 3. Eviction Policy Unit Test (Slot 0 never evicted; redundant evicted before non-redundant; LRU works)
    def _mk_T(x: float) -> torch.Tensor:
        T = torch.eye(4)
        T[0, 3] = x
        return T

    ancs = {
        0: AnchorSlotState(0, (0, 1), torch.zeros(1), _mk_T(0.0), last_active_frame=10, hit_count=5),
        1: AnchorSlotState(1, (20, 21), torch.zeros(1), _mk_T(2.0), last_active_frame=500, hit_count=20),
        2: AnchorSlotState(2, (40, 41), torch.zeros(1), _mk_T(4.0), last_active_frame=50, hit_count=2),   # LRU non-redundant
        3: AnchorSlotState(3, (60, 61), torch.zeros(1), _mk_T(6.0), last_active_frame=300, hit_count=4),
        4: AnchorSlotState(4, (80, 81), torch.zeros(1), _mk_T(0.05), last_active_frame=400, hit_count=3), # redundant w/ Slot 0!
        5: AnchorSlotState(5, (100, 101), torch.zeros(1), _mk_T(8.0), last_active_frame=450, hit_count=6),
    }
    ev_fifo = _select_anchor_eviction_slot(ancs, 6, 6, 6, policy="fifo")
    ev_lru = _select_anchor_eviction_slot(ancs, 6, 6, 6, policy="lru")
    ev_cov = _select_anchor_eviction_slot(ancs, 6, 6, 6, policy="lru_coverage")
    assert ev_fifo == 1 and ev_lru == 2 and ev_cov == 4, f"Unexpected evictions: {ev_fifo}, {ev_lru}, {ev_cov}"
    print(f"[Unit 3 - Eviction Logic] PASS (fifo={ev_fifo}, lru={ev_lru}, lru_coverage={ev_cov}; Slot 0 preserved)", flush=True)
    return out


def load_uncut_hot3d_sequences(data_root: Path, top_k: int = 10) -> list[dict[str, Any]]:
    idx_p = data_root / "hot3d" / "index.json"
    raw = json.loads(idx_p.read_text())
    units = raw.get("units", raw)
    ud = data_root / "hot3d" / "units"
    fd = data_root / "hot3d" / "frames"
    ex_npz = set(os.listdir(ud))
    ex_frm = set(os.listdir(fd))
    cands: list[tuple[float, int, str]] = []
    for uid, uinfo in sorted(units.items()):
        if not isinstance(uinfo, dict) or uinfo.get("split") != "holdout":
            continue
        nf = int(uinfo.get("n", 0))
        if nf < 2000 or f"{uid}.npz" not in ex_npz or uid not in ex_frm:
            continue
        with np.load(ud / f"{uid}.npz", allow_pickle=False) as z:
            cam_T = np.asarray(z["cam_T"], dtype=np.float32)
            cam_valid = np.asarray(z["cam_valid"], dtype=bool)
        if cam_valid.sum() < 1500:
            continue
        pos = cam_T[cam_valid, :3, 3]
        path_len = float(np.linalg.norm(np.diff(pos, axis=0), axis=-1).sum())
        cands.append((path_len, nf, uid))
    # Sort by longest 3D camera path (highest room exploration -> most anchor promotions/evictions!)
    cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
    seqs: list[dict[str, Any]] = []
    for path_len, nf, uid in cands[:top_k]:
        with np.load(ud / f"{uid}.npz", allow_pickle=False) as z:
            cam_valid_all = np.asarray(z["cam_valid"], dtype=bool)
            ok = np.where(cam_valid_all)[0]
            s0 = int(ok[0])
            n_even = ((nf - s0) // 2) * 2
            s1 = s0 + n_even
            K256 = np.asarray(z["K256"], dtype=np.float32)
            aspect = float(z["aspect"]) if "aspect" in z else 1.0
            cam_T = np.asarray(z["cam_T"][s0:s1], dtype=np.float32)
            cam_valid = np.asarray(z["cam_valid"][s0:s1], dtype=bool)
            J_cam = np.asarray(z["J_cam"][s0:s1], dtype=np.float32)
            hand_valid = np.asarray(z["hand_valid"][s0:s1], dtype=bool)
        fdir = fd / uid
        frames = np.stack([_load_rgb(fdir / f"{fi:05d}.jpg", (256, 256)) for fi in range(s0, s1)], axis=0)
        seqs.append({
            "dataset": "hot3d",
            "unit_id": uid,
            "path_m": round(path_len, 2),
            "num_frames": n_even,
            "video": torch.from_numpy(frames),
            "aspect": aspect,
            "K256": K256,
            "cam_T": torch.from_numpy(cam_T),
            "cam_valid": torch.from_numpy(cam_valid),
            "J_cam": torch.from_numpy(J_cam),
            "hand_valid": torch.from_numpy(hand_valid),
        })
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fe2-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/fe2_data"))
    ap.add_argument("--xperience-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/dataset/xperience_sample"))
    ap.add_argument("--ckpt", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt"))
    ap.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_tier1_23"))
    ap.add_argument("--hot3d-multimin-k", type=int, default=10)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "tier1_23_results.json"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"[Tier1-#2&#3] Device={gpu_name} | PyTorch {torch.__version__}", flush=True)

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "unit_tests": run_unit_tests(device),
        "speed_600f": {},
        "profile_hot3d_600f": {},
        "xperience_5min": {},
        "eviction_multimin_hot3d": {},
    }

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    report["step"] = int(payload.get("step", 0))
    model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=False), num_anchor_tubelets=6)
    model.load_state_dict(payload["ema"], strict=True)
    model = model.to(device).eval()
    model.d4rt.encoder.to(torch.bfloat16)
    model.d4rt.decoder.to(torch.bfloat16)
    print(f"[Tier1-#2&#3] Loaded EMA step={report['step']}", flush=True)

    shared_kv = FlashCUDAGraphKVCacheEngine(
        model.d4rt, num_tubelets=16, num_anchor_tubelets=6, device=device, dtype=torch.bfloat16, use_cuda_graph=True
    )
    t_w = shared_kv.warmup_common_graphs()
    print(f"[Tier1-#2&#3] Pre-captured 16 Encoder CUDA Graphs in {t_w:.2f}s", flush=True)

    holdout_seqs = {ds: load_long_holdout_sequences(args.fe2_root, ds, max_seqs=1, max_frames=600)[0] for ds in ("hot3d", "arctic", "h2o")}
    xp_seq = load_xperience_5min(args.xperience_dir, keep_rgb_stride=5000)

    # Verify exact trajectory parity: Graph Kabsch vs Eager Kabsch on 600f HOT3D (same fifo policy, p=1)
    r_eager = TurboPersistentStaticAnchorStream(
        model, keep_n=1, live_ref_mode="sym2", smart_p1_refresh=3, use_unified_slow_gauge=True,
        anchor_eviction="fifo", use_kabsch_graph=False, promote_check_interval=1, device=device, shared_kv_engine=shared_kv
    )
    r_graph = TurboPersistentStaticAnchorStream(
        model, keep_n=1, live_ref_mode="sym2", smart_p1_refresh=3, use_unified_slow_gauge=True,
        anchor_eviction="fifo", use_kabsch_graph=True, promote_check_interval=1, device=device, shared_kv_engine=shared_kv
    )
    res_e = r_eager.run_sequence(holdout_seqs["hot3d"]["video"], aspect_ratio=holdout_seqs["hot3d"]["aspect"])
    _ = r_graph.run_sequence(holdout_seqs["hot3d"]["video"], aspect_ratio=holdout_seqs["hot3d"]["aspect"])
    res_g = r_graph.run_sequence(holdout_seqs["hot3d"]["video"], aspect_ratio=holdout_seqs["hot3d"]["aspect"])
    t_diff_mm = float((res_e["T_w_cam"][:, :3, 3] - res_g["T_w_cam"][:, :3, 3]).norm(dim=-1).max().item() * 1000.0)
    h_diff_mm = float((res_e["mano_xyz_world"] - res_g["mano_xyz_world"]).norm(dim=-1).max().item() * 1000.0)
    report["unit_tests"]["graph_vs_eager_600f_cam_max_diff_mm"] = round(t_diff_mm, 4)
    report["unit_tests"]["graph_vs_eager_600f_hand_max_diff_mm"] = round(h_diff_mm, 4)
    print(
        f"[Unit 4 - Full-Graph vs Eager Kabsch Parity (600f HOT3D)] "
        f"max_cam_diff={t_diff_mm:.4f}mm | max_hand_diff={h_diff_mm:.4f}mm | "
        f"FPS eager={res_e['fps']:.1f} -> graph={res_g['fps']:.1f}",
        flush=True,
    )
    if t_diff_mm >= 1.0 or h_diff_mm >= 1.0:
        per_f = (res_e["T_w_cam"][:, :3, 3] - res_g["T_w_cam"][:, :3, 3]).norm(dim=-1) * 1000.0
        bad = torch.where(per_f > 0.1)[0]
        f0 = int(bad[0].item()) if bad.numel() > 0 else -1
        print(f"  [DIAG] first_diff>0.1mm frame={f0} | prom_e={res_e['promoted_frames']} | prom_g={res_g['promoted_frames']}", flush=True)
    assert t_diff_mm < 1.0 and h_diff_mm < 1.0, f"Graph/Eager Kabsch parity mismatch: cam={t_diff_mm:.4f}mm hand={h_diff_mm:.4f}mm"

    # ---------------- SUITE 1: SPEED & STAGE BREAKDOWN (600f HOLDOUT + 4.85-MIN XPERIENCE-10M) ----------------
    print("\n================ SUITE 1: 100+ FPS SPEED & BREAKDOWN SHOWDOWN ================", flush=True)
    speed_cfgs: list[tuple[str, dict[str, Any]]] = [
        ("V3_eager_kab",  {"live_ref_mode": "sym2", "smart_p1_refresh": 3, "use_kabsch_graph": False, "promote_check_interval": 1, "anchor_eviction": "fifo"}),
        ("V3_graph_p1",   {"live_ref_mode": "sym2", "smart_p1_refresh": 3, "use_kabsch_graph": True,  "promote_check_interval": 1, "anchor_eviction": "lru_coverage"}),
        ("V3_graph_p4",   {"live_ref_mode": "sym2", "smart_p1_refresh": 3, "use_kabsch_graph": True,  "promote_check_interval": 4, "anchor_eviction": "lru_coverage"}),
        ("V4_graph_max",  {"live_ref_mode": "sparse15hz", "smart_p1_refresh": 3, "use_kabsch_graph": True, "promote_check_interval": 4, "anchor_eviction": "lru_coverage"}),
    ]
    for cname, cfg in speed_cfgs:
        runner = TurboPersistentStaticAnchorStream(
            model, keep_n=1, use_unified_slow_gauge=True, device=device, shared_kv_engine=shared_kv, **cfg
        )
        # Warmup lazy graphs once across datasets so timing is pure steady-state
        for ds in ("hot3d", "arctic", "h2o"):
            _ = runner.run_sequence(holdout_seqs[ds]["video"], aspect_ratio=holdout_seqs[ds]["aspect"])
        report["speed_600f"][cname] = {}
        fps_l, ate_l, late_l, rot_l, mc_l, mw_l, p95_l = [], [], [], [], [], [], []
        for ds in ("hot3d", "arctic", "h2o"):
            seq = holdout_seqs[ds]
            torch.cuda.reset_peak_memory_stats(device)
            res = runner.run_sequence(seq["video"], aspect_ratio=seq["aspect"])
            m = compute_long_horizon_metrics(res, seq)
            m["cam_step_p95_mm"] = _step_p95_mm(res)
            m["peak_vram_mb"] = round(float(res["peak_vram_mb"]), 1)
            report["speed_600f"][cname][ds] = m
            fps_l.append(m["fps"]); ate_l.append(m["ate_all_mm"]); late_l.append(m["ate_late_mm"])
            rot_l.append(m["rot_late_deg"]); mc_l.append(m["mano_cam_mm"]); mw_l.append(m["mano_world_late_mm"])
            p95_l.append(m["cam_step_p95_mm"])
        mean_fps = float(np.mean(fps_l))
        report["speed_600f"][cname]["mean"] = {
            "fps": round(mean_fps, 1),
            "ms_per_frame": round(1000.0 / mean_fps, 2),
            "ate_all_mm": round(float(np.mean(ate_l)), 2),
            "ate_late_mm": round(float(np.mean(late_l)), 2),
            "rot_late_deg": round(float(np.mean(rot_l)), 2),
            "mano_cam_mm": round(float(np.mean(mc_l)), 2),
            "mano_world_late_mm": round(float(np.mean(mw_l)), 2),
            "cam_step_p95_mm": round(float(np.mean(p95_l)), 2),
        }
        res_prof = runner.run_sequence(holdout_seqs["hot3d"]["video"], aspect_ratio=holdout_seqs["hot3d"]["aspect"], profile_breakdown=True)
        report["profile_hot3d_600f"][cname] = res_prof["ms_per_frame_breakdown"]
        mm = report["speed_600f"][cname]["mean"]
        print(
            f"  [600f | {cname:14s}] {mm['fps']:6.1f} FPS ({mm['ms_per_frame']:5.2f}ms/f) | "
            f"ATE={mm['ate_all_mm']:5.2f} late={mm['ate_late_mm']:5.2f} | W-L={mm['mano_world_late_mm']:5.2f} | "
            f"breakdown={res_prof['ms_per_frame_breakdown']}",
            flush=True,
        )

        # Also benchmark 4.85-min Zero-Shot Xperience-10M
        torch.cuda.reset_peak_memory_stats(device)
        res_xp = runner.run_sequence(xp_seq["video"], aspect_ratio=xp_seq["aspect"], return_extra=True)
        met_xp, _ = compute_ultralong_gt_metrics(res_xp, xp_seq)
        report["xperience_5min"][cname] = met_xp
        print(
            f"  [5min | {cname:14s}] {met_xp['fps']:6.1f} FPS | Peak={met_xp['peak_vram_mb']:.0f}MB | "
            f"ATE all={met_xp['ate_all_mm']:5.2f} fmin={met_xp['ate_final_min_mm']:5.2f} | "
            f"W={met_xp['mano_world_all_mm']:5.1f} PA={met_xp['pa_mpjpe_mm']:.2f}",
            flush=True,
        )
    out_json.write_text(json.dumps(report, indent=2))

    # ---------------- SUITE 2: MULTI-MINUTE HOT3D ANCHOR EVICTION A/B (FIFO vs LRU vs LRU_COVERAGE) ----------------
    print(f"\n================ SUITE 2: UNCUT MULTI-MIN HOT3D ANCHOR EVICTION (TOP {args.hot3d_multimin_k} PATHS) ================", flush=True)
    long_seqs = load_uncut_hot3d_sequences(args.fe2_root, top_k=args.hot3d_multimin_k)
    ev_policies = ("fifo", "lru", "lru_coverage")
    ev_runners = {
        pol: TurboPersistentStaticAnchorStream(
            model, keep_n=1, live_ref_mode="sym2", smart_p1_refresh=3, use_unified_slow_gauge=True,
            use_kabsch_graph=True, promote_check_interval=1, anchor_eviction=pol, device=device, shared_kv_engine=shared_kv
        )
        for pol in ev_policies
    }
    per_pol: dict[str, list[dict[str, Any]]] = {p: [] for p in ev_policies}
    for seq in long_seqs:
        print(f"\n  Seq {seq['unit_id']} ({seq['num_frames']}f = {seq['num_frames']/30.0:.1f}s, path={seq['path_m']}m):", flush=True)
        for pol in ev_policies:
            res = ev_runners[pol].run_sequence(seq["video"], aspect_ratio=seq["aspect"])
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
                f"    [{pol:12s}] prom={rec['num_promoted']:2d} | {rec['fps']:5.1f} FPS | "
                f"ATE={rec['ate_all_mm']:6.1f} late={rec['ate_late_mm']:6.1f} | "
                f"W={rec['mano_world_all_mm']:6.1f} W-L={rec['mano_world_late_mm']:6.1f} | Rot-L={rec['rot_late_deg']:5.2f}deg",
                flush=True,
            )

    summary_ev: dict[str, Any] = {}
    summary_ev_churn: dict[str, Any] = {}
    churn_uids = {r["unit_id"] for pol in ev_policies for r in per_pol[pol] if r["num_promoted"] > 6}
    for pol in ev_policies:
        recs = per_pol[pol]
        churn = [r for r in recs if r["unit_id"] in churn_uids]
        def _agg(lst: list[dict[str, Any]]) -> dict[str, Any]:
            if not lst:
                return {"n": 0}
            return {
                "n": len(lst),
                "ate_all_mean": round(float(np.mean([r["ate_all_mm"] for r in lst])), 2),
                "ate_all_med": round(float(np.median([r["ate_all_mm"] for r in lst])), 2),
                "ate_late_mean": round(float(np.mean([r["ate_late_mm"] for r in lst])), 2),
                "world_all_mean": round(float(np.mean([r["mano_world_all_mm"] for r in lst])), 2),
                "world_all_med": round(float(np.median([r["mano_world_all_mm"] for r in lst])), 2),
                "world_late_mean": round(float(np.mean([r["mano_world_late_mm"] for r in lst])), 2),
                "rot_late_mean": round(float(np.mean([r["rot_late_deg"] for r in lst])), 2),
                "fps_mean": round(float(np.mean([r["fps"] for r in lst])), 1),
            }
        summary_ev[pol] = _agg(recs)
        summary_ev_churn[pol] = _agg(churn)

    report["eviction_multimin_hot3d"] = {"all": summary_ev, "eviction_triggered_gt6": summary_ev_churn, "per_seq": per_pol}
    out_json.write_text(json.dumps(report, indent=2))

    print("\n================ SUMMARY: MULTI-MINUTE HOT3D ANCHOR EVICTION ================", flush=True)
    for label, tbl in [("ALL 10 LONG SEQS", summary_ev), ("EVICTION-TRIGGERED (>6 PROMOTIONS)", summary_ev_churn)]:
        print(f"  -- {label} --", flush=True)
        for pol in ev_policies:
            x = tbl[pol]
            if x.get("n", 0) == 0:
                print(f"    [{pol:12s}] n=0", flush=True)
            else:
                print(
                    f"    [{pol:12s}] n={x['n']:2d} | {x['fps_mean']:5.1f} FPS | "
                    f"ATE={x['ate_all_mean']:6.2f} (med {x['ate_all_med']:5.2f}) late={x['ate_late_mean']:6.2f} | "
                    f"W={x['world_all_mean']:6.2f} (med {x['world_all_med']:5.2f}) W-L={x['world_late_mean']:6.2f} | Rot-L={x['rot_late_mean']:.2f}deg",
                    flush=True,
                )
    print(f"\n[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
