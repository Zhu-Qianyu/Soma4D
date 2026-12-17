#!/usr/bin/env python3
"""Comprehensive Head-to-Head Tier 2 Evaluation: `s20k_base` vs `tier2_ft1k` (384 Foveated & 256-only control).

Suites:
  1. 9-Suite 32f Clip Benchmark (c_ev=16 identical seed=777 clips):
     - `s20k_noncausal` (old non-causal decoder, 256)
     - `s20k_causal`    (old weights forced into strict causal decoder, 256)
     - `t2_ft1k_384`    (Tier 2 1k-step fine-tune, strict causal decoder + 384 foveated Pass-2)
     - `t2_ft1k_256`    (same Tier 2 weights with 256-only input -> isolates high-res foveal gain!)
  2. Full Unbiased N=115 Holdout (H2O 46 + HOT3D 35 + ARCTIC 34, 600f blind online streaming
     via `TurboPersistentStaticAnchorStream` V3_graph_p1 + Unified Slow Gauge + Max-Min SE(3) k-center):
     - `s20k_base` vs `t2_ft1k_384` vs `t2_ft1k_256` (incl. PA-MPJPE, RR-MPJPE, Cam, World, ATE, FPS, win rates!)
  3. 4.85-Min Zero-Shot Xperience-10M (5,820f): `s20k_base` vs `t2_ft1k` (256-only OOD streaming check).
"""
from __future__ import annotations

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

from eval_streaming_long_anchor import compute_long_horizon_metrics
from eval_ultralong_minutes import compute_ultralong_gt_metrics, load_xperience_5min
from hand_d4rt.dataset import _load_rgb
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_fast import FlashCUDAGraphKVCacheEngine, TurboPersistentStaticAnchorStream
from train_hand_d4rt_master import evaluate_clip_suites


def _load_model(ckpt_path: Path, mano_dir: str, causal_dec: bool, foveated: bool, device: torch.device) -> HandD4RTMaster:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload.get("ema", payload.get("model", payload))
    cfg = HandD4RTUCPEConfig(
        mano_dir=mano_dir,
        use_grad_ckpt=False,
        use_causal_decoder=causal_dec,
        use_foveated_pass2=foveated,
    )
    m = HandD4RTMaster(cfg, num_anchor_tubelets=6)
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()


def _list_unbiased_holdout_units(data_root: Path, ds: str, max_frames: int = 600) -> list[tuple[str, int, int]]:
    idx_p = data_root / ds / "index.json"
    raw = json.loads(idx_p.read_text())
    units = raw.get("units", raw)
    ud = data_root / ds / "units"
    fd = data_root / ds / "frames"
    ex_npz = set(os.listdir(ud))
    ex_frm = set(os.listdir(fd))
    out: list[tuple[str, int, int]] = []
    for uid, uinfo in sorted(units.items()):
        if not isinstance(uinfo, dict) or uinfo.get("split") != "holdout":
            continue
        nf = int(uinfo.get("n", 0))
        if nf < 300 or f"{uid}.npz" not in ex_npz or uid not in ex_frm:
            continue
        with np.load(ud / f"{uid}.npz", allow_pickle=False) as z:
            cv = np.asarray(z["cam_valid"], dtype=bool)
        ok = np.where(cv)[0]
        if len(ok) < 200:
            continue
        s0 = int(ok[0])
        s1 = min(nf, s0 + max_frames)
        n_even = ((s1 - s0) // 2) * 2
        if n_even < 300:
            continue
        out.append((uid, s0, s0 + n_even))
    return out


def _compute_hand_rr_pa(pred_cam: torch.Tensor, gt_cam: torch.Tensor, hand_valid: torch.Tensor) -> tuple[float, float]:
    hv = hand_valid.bool()
    if not hv.any():
        return 0.0, 0.0
    jp = pred_cam.float()[hv]
    jg = gt_cam.float()[hv]
    rr = float(((jp - jp[:, 0:1]) - (jg - jg[:, 0:1])).norm(dim=-1).mean().item() * 1000.0)
    p_c = jp - jp.mean(dim=1, keepdim=True)
    g_c = jg - jg.mean(dim=1, keepdim=True)
    cov = torch.einsum("mji,mjk->mik", p_c, g_c) / 21.0
    U, S_v, Vh = torch.linalg.svd(cov)
    det = torch.linalg.det(Vh.transpose(-1, -2) @ U.transpose(-1, -2))
    S_mat = torch.eye(3).unsqueeze(0).repeat(len(jp), 1, 1)
    S_mat[:, 2, 2] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    R_pa = Vh.transpose(-1, -2) @ S_mat @ U.transpose(-1, -2)
    var_p = (p_c ** 2).sum(dim=(1, 2)) / 21.0
    sc = (S_v[:, 0] + S_v[:, 1] + S_v[:, 2] * S_mat[:, 2, 2]) / var_p.clamp(min=1e-10)
    p_al = sc.view(-1, 1, 1) * (p_c @ R_pa.transpose(-1, -2))
    pa = float((p_al - g_c).norm(dim=-1).mean().item() * 1000.0)
    return round(rr, 2), round(pa, 2)


def main() -> None:
    fe2_root = Path("/global/scratch/users/ghr/zqy/fe2_data")
    hires_root = Path("/global/scratch/users/ghr/zqy/fe2_data_384")
    xp_dir = Path("/global/scratch/users/ghr/zqy/dataset/xperience_sample")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    ckpt_base = Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt")
    ckpt_t2 = Path("/global/scratch/users/ghr/zqy/hand_d4rt_tier2/runs/exp_tier2_ft1k/ckpt_step01000.pt")
    out_json = Path("/global/scratch/users/ghr/zqy/hand_d4rt_tier2/runs/exp_tier2_ft1k/tier2_ab_results.json")

    device = torch.device("cuda")
    print(f"[Tier2 A/B] GPU={torch.cuda.get_device_name(device)}", flush=True)
    report: dict[str, Any] = {"gpu": torch.cuda.get_device_name(device), "clip_16": {}, "stream_n115": {}, "xperience_5min": {}}

    # ---------------- SUITE 1: 9-SUITE 32f CLIP BENCHMARK (c_ev=16) ----------------
    print("\n================ SUITE 1: 9-SUITE 32f CLIPS (c_ev=16) ================", flush=True)
    m_base_nc = _load_model(ckpt_base, mano_dir, causal_dec=False, foveated=False, device=device)
    report["clip_16"]["s20k_noncausal"] = evaluate_clip_suites(m_base_nc, fe2_root, clips_per_ds=16, device=device, hires_root=None)
    m_base_nc.cfg.use_causal_decoder = True
    report["clip_16"]["s20k_causal"] = evaluate_clip_suites(m_base_nc, fe2_root, clips_per_ds=16, device=device, hires_root=None)
    del m_base_nc
    torch.cuda.empty_cache()

    m_t2 = _load_model(ckpt_t2, mano_dir, causal_dec=True, foveated=True, device=device)
    report["clip_16"]["t2_ft1k_384"] = evaluate_clip_suites(m_t2, fe2_root, clips_per_ds=16, device=device, hires_root=hires_root)
    report["clip_16"]["t2_ft1k_256"] = evaluate_clip_suites(m_t2, fe2_root, clips_per_ds=16, device=device, hires_root=None)
    del m_t2
    torch.cuda.empty_cache()

    for tag in ("s20k_noncausal", "s20k_causal", "t2_ft1k_256", "t2_ft1k_384"):
        c = report["clip_16"][tag]
        print(
            f"  [{tag:15s}] H2O W={c['h2o']['mano_world_mm']:5.2f} PA={c['h2o']['PA_mm']:.2f} | "
            f"HOT3D W={c['hot3d']['mano_world_mm']:5.2f} PA={c['hot3d']['PA_mm']:.2f} RR={c['hot3d']['mano_rr_mm']:.2f} | "
            f"ARCTIC W={c['arctic']['mano_world_mm']:5.2f} PA={c['arctic']['PA_mm']:.2f} | "
            f"HOT3D-F W={c['hot3d_fish']['mano_world_mm']:5.2f} PA={c['hot3d_fish']['PA_mm']:.2f} | "
            f"ARCTIC-F W={c['arctic_fish']['mano_world_mm']:5.2f} PA={c['arctic_fish']['PA_mm']:.2f} | "
            f"ACE W={c['ace']['mano_world_mm']:5.1f} ATE={c['ace']['cam_ate_mm']:4.1f} PA={c['ace']['PA_mm']:.2f}",
            flush=True,
        )
    out_json.write_text(json.dumps(report, indent=2))

    # ---------------- SUITE 2: FULL UNBIASED N=115 HOLDOUT (600f, V3_graph_p1 + 384 Foveated) ----------------
    print("\n================ SUITE 2: FULL UNBIASED N=115 STREAMING (600f, V3_graph_p1) ================", flush=True)
    m_base = _load_model(ckpt_base, mano_dir, causal_dec=False, foveated=False, device=device)
    m_base.d4rt.encoder.to(torch.bfloat16)
    m_base.d4rt.decoder.to(torch.bfloat16)
    r_base = TurboPersistentStaticAnchorStream(
        m_base, keep_n=1, live_ref_mode="sym2", smart_p1_refresh=3, use_unified_slow_gauge=True,
        anchor_eviction="coverage", use_kabsch_graph=True, promote_check_interval=1, device=device,
    )

    m_t2s = _load_model(ckpt_t2, mano_dir, causal_dec=True, foveated=True, device=device)
    m_t2s.d4rt.encoder.to(torch.bfloat16)
    m_t2s.d4rt.decoder.to(torch.bfloat16)
    r_t2 = TurboPersistentStaticAnchorStream(
        m_t2s, keep_n=1, live_ref_mode="sym2", smart_p1_refresh=3, use_unified_slow_gauge=True,
        anchor_eviction="coverage", use_kabsch_graph=True, promote_check_interval=1, device=device, hires_hw=(384, 384),
    )

    per_ds_recs: dict[str, dict[str, list[dict[str, Any]]]] = {k: {ds: [] for ds in ("h2o", "hot3d", "arctic")} for k in ("s20k_base", "t2_ft1k_384", "t2_ft1k_256")}
    warmed = False
    for ds in ("h2o", "hot3d", "arctic"):
        units = _list_unbiased_holdout_units(fe2_root, ds, max_frames=600)
        print(f"  Dataset {ds}: {len(units)} unbiased holdout sequences...", flush=True)
        for uid, s0, s1 in units:
            with np.load(fe2_root / ds / "units" / f"{uid}.npz", allow_pickle=False) as z:
                K256 = np.asarray(z["K256"], dtype=np.float32)
                aspect = float(z["aspect"]) if "aspect" in z else 1.0
                cam_T = torch.from_numpy(np.asarray(z["cam_T"][s0:s1], dtype=np.float32))
                cam_valid = torch.from_numpy(np.asarray(z["cam_valid"][s0:s1], dtype=bool))
                J_cam = torch.from_numpy(np.asarray(z["J_cam"][s0:s1], dtype=np.float32))
                hand_valid = torch.from_numpy(np.asarray(z["hand_valid"][s0:s1], dtype=bool))
            fdir = fe2_root / ds / "frames" / uid
            vid = torch.from_numpy(np.stack([_load_rgb(fdir / f"{fi:05d}.jpg", (256, 256)) for fi in range(s0, s1)], axis=0))
            hi_dir = hires_root / ds / "frames" / uid
            vid_hi = torch.from_numpy(np.stack([_load_rgb(hi_dir / f"{fi:05d}.jpg", (384, 384)) for fi in range(s0, s1)], axis=0)) if hi_dir.is_dir() else None
            seq = {"dataset": ds, "unit_id": uid, "num_frames": s1 - s0, "cam_T": cam_T, "cam_valid": cam_valid, "J_cam": J_cam, "hand_valid": hand_valid}
            fx_gt = float(K256[0, 0])

            if not warmed:
                _ = r_base.run_sequence(vid, aspect_ratio=aspect)
                _ = r_t2.run_sequence(vid, aspect_ratio=aspect, video_hi=vid_hi)
                warmed = True

            for tag, runner, vhi in (("s20k_base", r_base, None), ("t2_ft1k_384", r_t2, vid_hi), ("t2_ft1k_256", r_t2, None)):
                res = runner.run_sequence(vid, aspect_ratio=aspect, return_extra=True, video_hi=vhi)
                m = compute_long_horizon_metrics(res, seq)
                rr_mm, pa_mm = _compute_hand_rr_pa(res["mano_xyz_cam"], J_cam, hand_valid)
                fx_pred = float(res["cam_params"][0].item())
                f_err = abs(fx_pred - fx_gt) / max(fx_gt, 1.0) * 100.0
                m.update({"unit_id": uid, "rr_mm": rr_mm, "pa_mm": pa_mm, "f_err_pct": round(f_err, 2)})
                per_ds_recs[tag][ds].append(m)

    # Aggregate N=115 summary + win rates
    agg_n115: dict[str, Any] = {}
    for tag in ("s20k_base", "t2_ft1k_384", "t2_ft1k_256"):
        ds_sum: dict[str, Any] = {}
        for ds in ("h2o", "hot3d", "arctic"):
            recs = per_ds_recs[tag][ds]
            ds_sum[ds] = {
                "n": len(recs),
                "cam_mm": round(float(np.mean([r["mano_cam_mm"] for r in recs])), 2),
                "rr_mm": round(float(np.mean([r["rr_mm"] for r in recs])), 2),
                "pa_mm": round(float(np.mean([r["pa_mm"] for r in recs])), 2),
                "world_mm": round(float(np.mean([r["mano_world_all_mm"] for r in recs])), 2),
                "world_med_mm": round(float(np.median([r["mano_world_all_mm"] for r in recs])), 2),
                "world_late_mm": round(float(np.mean([r["mano_world_late_mm"] for r in recs])), 2),
                "ate_mm": round(float(np.mean([r["ate_all_mm"] for r in recs])), 2),
                "ate_med_mm": round(float(np.median([r["ate_all_mm"] for r in recs])), 2),
                "rot_late_deg": round(float(np.mean([r["rot_late_deg"] for r in recs])), 2),
                "f_err_pct": round(float(np.mean([r["f_err_pct"] for r in recs])), 2),
                "fps": round(float(np.mean([r["fps"] for r in recs])), 1),
            }
        ds_sum["mean_3ds"] = {
            k: round(float(np.mean([ds_sum[d][k] for d in ("h2o", "hot3d", "arctic")])), 2)
            for k in ("cam_mm", "rr_mm", "pa_mm", "world_mm", "world_med_mm", "world_late_mm", "ate_mm", "ate_med_mm", "rot_late_deg", "f_err_pct", "fps")
        }
        agg_n115[tag] = ds_sum

    # Win rates: t2_ft1k_384 vs s20k_base across all 115 sequences
    wins: dict[str, int] = {"cam": 0, "rr": 0, "pa": 0, "world": 0, "ate": 0, "total": 0}
    for ds in ("h2o", "hot3d", "arctic"):
        for rb, rt in zip(per_ds_recs["s20k_base"][ds], per_ds_recs["t2_ft1k_384"][ds]):
            wins["total"] += 1
            wins["cam"] += int(rt["mano_cam_mm"] < rb["mano_cam_mm"])
            wins["rr"] += int(rt["rr_mm"] < rb["rr_mm"])
            wins["pa"] += int(rt["pa_mm"] < rb["pa_mm"])
            wins["world"] += int(rt["mano_world_all_mm"] < rb["mano_world_all_mm"])
            wins["ate"] += int(rt["ate_all_mm"] < rb["ate_all_mm"])
    report["stream_n115"] = {"summary": agg_n115, "wins_t2_384_vs_s20k": wins}

    for tag in ("s20k_base", "t2_ft1k_256", "t2_ft1k_384"):
        m3 = agg_n115[tag]["mean_3ds"]
        print(
            f"  [N=115 3-DS | {tag:12s}] {m3['fps']:5.1f} FPS | Cam={m3['cam_mm']:5.2f} RR={m3['rr_mm']:5.2f} PA={m3['pa_mm']:4.2f} | "
            f"W={m3['world_mm']:5.2f} (med {m3['world_med_mm']:5.2f}) W-L={m3['world_late_mm']:5.2f} | "
            f"ATE={m3['ate_mm']:5.2f} (med {m3['ate_med_mm']:5.2f}) Rot-L={m3['rot_late_deg']:.2f}deg f={m3['f_err_pct']:.2f}%",
            flush=True,
        )
        for ds in ("h2o", "hot3d", "arctic"):
            md = agg_n115[tag][ds]
            print(
                f"      {ds:6s} (n={md['n']:2d}): Cam={md['cam_mm']:5.2f} RR={md['rr_mm']:5.2f} PA={md['pa_mm']:4.2f} | "
                f"W={md['world_mm']:5.2f} (med {md['world_med_mm']:5.2f}) | ATE={md['ate_mm']:5.2f} (med {md['ate_med_mm']:5.2f}) f={md['f_err_pct']:.2f}%",
                flush=True,
            )
    print(f"  [Win Rate t2_ft1k_384 vs s20k_base (N={wins['total']})]: {wins}", flush=True)

    # ---------------- SUITE 3: 4.85-MIN ZERO-SHOT XPERIENCE-10M ----------------
    print("\n================ SUITE 3: 4.85-MIN ZERO-SHOT XPERIENCE-10M ================", flush=True)
    xp_seq = load_xperience_5min(xp_dir, keep_rgb_stride=5000)
    for tag, runner in (("s20k_base", r_base), ("t2_ft1k_256", r_t2)):
        torch.cuda.reset_peak_memory_stats(device)
        res_xp = runner.run_sequence(xp_seq["video"], aspect_ratio=xp_seq["aspect"], return_extra=True, video_hi=None)
        met_xp, _ = compute_ultralong_gt_metrics(res_xp, xp_seq)
        report["xperience_5min"][tag] = met_xp
        print(
            f"  [5min XP | {tag:12s}] {met_xp['fps']:5.1f} FPS | Peak={met_xp['peak_vram_mb']:.0f}MB | "
            f"ATE={met_xp['ate_all_mm']:5.2f} fmin={met_xp['ate_final_min_mm']:5.2f} | "
            f"W={met_xp['mano_world_all_mm']:5.1f} PA={met_xp['pa_mpjpe_mm']:.2f}",
            flush=True,
        )

    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
