#!/usr/bin/env python3
"""EgoX / DewHand / HaWoR Exact Published-Split (`clip150` + `slice100`) Evaluator for Soma4D.

Evaluates Soma4D (`TurboPersistentStaticAnchorStream.soma4d_final`, 100% blind, per-150f-clip reset
matching EgoX's isolated 150-frame window input with ZERO lookback advantage) on the exact frozen
`paper.json` holdout splits (zero training leakage):
  - `h2o`    : official subject 4 test (46 seqs, 180 non-overlapping 150f clips)
  - `arctic` : subject s05 (34 seqs, 155 non-overlapping 150f clips)
  - `hot3d`  : HaWoR's exact 27 Aria validation seqs (620 non-overlapping 150f clips)

Computes EVERY protocol variant simultaneously so HaWoR can anchor exact EgoX Table 2 parity:
  - `PA`       : per-frame Sim(3) Procrustes MPJPE (mm)
  - `WA_sim`   : whole-clip Sim(3) alignment MPJPE (mm)
  - `WA_se3`   : whole-clip SE(3) alignment MPJPE (mm, metric scale=1)
  - `W_sim`    : first-2-frame Sim(3) alignment MPJPE (mm)
  - `W_se3`    : first-2-frame SE(3) alignment MPJPE (mm, metric scale=1)
  - `W0`       : strict frame-0 camera-anchor metric world MPJPE (mm, ZERO hand alignment)
  - `Cam` / `RR`: camera-frame MPJPE & root-relative MPJPE (mm)
  - `ATE_w0` / `ATE_sim3`: camera trajectory error (mm)
  - `slice100` : HaWoR's official 100-frame chunked `PA / WA_sim / W_sim` (right-hand & both)
Across three visibility gates:
  - `all_gt`   : all GT-labeled frames (DewHand / protocol_table.py exact)
  - `inframe`  : frames where >=1 GT joint projects inside [0,256]^2 and z > 0.06
  - `full_in`  : frames where all 21 GT joints project inside [0,256]^2 and z > 0.06
And all three aggregations: `clip_mean` (EgoX), `hand_clip_mean` (DewHand), `frame_mean` (HaWoR).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hand_d4rt.dataset import _load_rgb
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, load_soma4d_state_dict
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_fast import TurboPersistentStaticAnchorStream

CLIP_LEN = 150


# ---------------------------------------------------------------------------
# Exact float64 Umeyama & Clip Scoring Utilities (shared with HaWoR runner!)
# ---------------------------------------------------------------------------

def umeyama_align(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Fit `s * (src @ R.T) + t ~ dst` (`src, dst`: `[M, 3]` float64)."""
    p = np.asarray(src, dtype=np.float64)
    g = np.asarray(dst, dtype=np.float64)
    if len(p) < 3:
        return None
    mp, mg = p.mean(axis=0), g.mean(axis=0)
    pc, gc = p - mp, g - mg
    var_p = float(np.mean(np.sum(pc * pc, axis=1)))
    if var_p < 1e-12:
        return None
    cov = (gc.T @ pc) / float(len(p))
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.sum(D * np.diag(S)) / var_p) if with_scale else 1.0
    t = mg - scale * (R @ mp)
    return scale, R, t


def apply_sim3(pts: np.ndarray, tf: tuple[float, np.ndarray, np.ndarray] | None) -> np.ndarray:
    if tf is None:
        return pts
    s, R, t = tf
    return s * (pts @ R.T) + t


def anchor_at_frame0(T_c2w: np.ndarray, J_cam: np.ndarray, f0: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Express `T_c2w [N,4,4]` and `J_cam [N,2,21,3]` relative to camera `f0` (`T_rel[f0] = I`)."""
    T0 = T_c2w[f0].astype(np.float64)
    R0_inv = T0[:3, :3].T
    t0_inv = -(R0_inv @ T0[:3, 3])
    T0_inv = np.eye(4, dtype=np.float64)
    T0_inv[:3, :3] = R0_inv
    T0_inv[:3, 3] = t0_inv
    T_rel = np.einsum("ij,njk->nik", T0_inv, T_c2w.astype(np.float64))
    J_w = np.einsum("nij,nskj->nski", T_rel[:, :3, :3], J_cam.astype(np.float64)) + T_rel[:, None, None, :3, 3]
    return T_rel, J_w


def compute_inframe_masks(J_cam_gt: np.ndarray, K256: np.ndarray, hw: tuple[int, int] = (256, 256)) -> tuple[np.ndarray, np.ndarray]:
    """Return `(inframe [N,2], full_in [N,2])` from pinhole projection of GT joints."""
    H, W = hw
    fx, fy, cx, cy = float(K256[0, 0]), float(K256[1, 1]), float(K256[0, 2]), float(K256[1, 2])
    z = J_cam_gt[..., 2]
    z_safe = np.maximum(z, 1e-4)
    u = fx * (J_cam_gt[..., 0] / z_safe) + cx
    v = fy * (J_cam_gt[..., 1] / z_safe) + cy
    vis_j = (z > 0.06) & (u >= 0.0) & (u <= float(W - 1)) & (v >= 0.0) & (v <= float(H - 1))
    inframe = vis_j.sum(axis=-1) >= 1
    full_in = vis_j.sum(axis=-1) == 21
    return inframe, full_in


def score_single_hand_track(
    P_w: np.ndarray, G_w: np.ndarray, P_c: np.ndarray, G_c: np.ndarray
) -> dict[str, np.ndarray]:
    """Score one hand track `[K, 21, 3]` (world & cam) -> per-frame error arrays (mm)."""
    K = len(P_w)
    # Per-frame PA (Sim(3))
    pa = np.empty(K, dtype=np.float64)
    for i in range(K):
        tf = umeyama_align(P_c[i], G_c[i], with_scale=True)
        pa[i] = float(np.linalg.norm(apply_sim3(P_c[i], tf) - G_c[i], axis=-1).mean() * 1000.0)

    cam = np.linalg.norm(P_c - G_c, axis=-1).mean(axis=-1) * 1000.0
    rr = np.linalg.norm((P_c - P_c[:, 0:1]) - (G_c - G_c[:, 0:1]), axis=-1).mean(axis=-1) * 1000.0
    w0 = np.linalg.norm(P_w - G_w, axis=-1).mean(axis=-1) * 1000.0

    # Whole-clip alignments (WA)
    tf_wa_sim = umeyama_align(P_w.reshape(-1, 3), G_w.reshape(-1, 3), with_scale=True)
    wa_sim = np.linalg.norm(apply_sim3(P_w.reshape(-1, 3), tf_wa_sim).reshape(K, 21, 3) - G_w, axis=-1).mean(axis=-1) * 1000.0

    tf_wa_se3 = umeyama_align(P_w.reshape(-1, 3), G_w.reshape(-1, 3), with_scale=False)
    wa_se3 = np.linalg.norm(apply_sim3(P_w.reshape(-1, 3), tf_wa_se3).reshape(K, 21, 3) - G_w, axis=-1).mean(axis=-1) * 1000.0

    # First-2-frame alignments (W)
    tf_w_sim = umeyama_align(P_w[:2].reshape(-1, 3), G_w[:2].reshape(-1, 3), with_scale=True)
    w_sim = np.linalg.norm(apply_sim3(P_w.reshape(-1, 3), tf_w_sim).reshape(K, 21, 3) - G_w, axis=-1).mean(axis=-1) * 1000.0

    tf_w_se3 = umeyama_align(P_w[:2].reshape(-1, 3), G_w[:2].reshape(-1, 3), with_scale=False)
    w_se3 = np.linalg.norm(apply_sim3(P_w.reshape(-1, 3), tf_w_se3).reshape(K, 21, 3) - G_w, axis=-1).mean(axis=-1) * 1000.0

    return {
        "PA": pa,
        "Cam": cam,
        "RR": rr,
        "W0": w0,
        "WA_sim": wa_sim,
        "WA_se3": wa_se3,
        "W_sim": w_sim,
        "W_se3": w_se3,
    }


def score_clip150(
    T_c2w_pr: np.ndarray,
    J_cam_pr: np.ndarray,
    pred_valid: np.ndarray,
    T_c2w_gt: np.ndarray,
    cam_valid: np.ndarray,
    J_cam_gt: np.ndarray,
    hand_valid: np.ndarray,
    K256: np.ndarray,
    clip_id: str,
) -> dict[str, Any]:
    """Score a single 150-frame clip across all gates (`all_gt`, `inframe`, `full_in`) + `slice100`."""
    N = len(cam_valid)
    if not cam_valid.any():
        return {"clip_id": clip_id, "skip": True}
    f0 = int(np.argmax(cam_valid))
    T_pr_w, J_pr_w = anchor_at_frame0(T_c2w_pr, J_cam_pr, f0=f0)
    T_gt_w, J_gt_w = anchor_at_frame0(T_c2w_gt, J_cam_gt, f0=f0)

    # Camera ATE on cam_valid frames
    Cp, Cg = T_pr_w[cam_valid, :3, 3], T_gt_w[cam_valid, :3, 3]
    ate_w0 = float(np.linalg.norm(Cp - Cg, axis=-1).mean() * 1000.0)
    tf_c_se3 = umeyama_align(Cp, Cg, with_scale=False)
    ate_se3 = float(np.linalg.norm(apply_sim3(Cp, tf_c_se3) - Cg, axis=-1).mean() * 1000.0)
    tf_c_sim = umeyama_align(Cp, Cg, with_scale=True)
    ate_sim3 = float(np.linalg.norm(apply_sim3(Cp, tf_c_sim) - Cg, axis=-1).mean() * 1000.0)

    inframe, full_in = compute_inframe_masks(J_cam_gt, K256)
    finite_pr = np.isfinite(J_cam_pr).all(axis=(-1, -2)) & np.isfinite(J_pr_w).all(axis=(-1, -2))
    matched_base = hand_valid & cam_valid[:, None] & pred_valid & finite_pr

    gates = {
        "all_gt": matched_base,
        "inframe": matched_base & inframe,
        "full_in": matched_base & full_in,
    }

    out: dict[str, Any] = {
        "clip_id": clip_id,
        "ate_w0": ate_w0,
        "ate_se3": ate_se3,
        "ate_sim3": ate_sim3,
        "gt_hands": int((hand_valid & cam_valid[:, None]).sum()),
        "matched_hands": int(matched_base.sum()),
        "gates": {},
        "slice100": {},
    }

    for gname, gmask in gates.items():
        hand_recs = []
        for h in (0, 1):
            v = gmask[:, h]
            if int(v.sum()) < 2:
                continue
            sc = score_single_hand_track(J_pr_w[v, h], J_gt_w[v, h], J_cam_pr[v, h], J_cam_gt[v, h])
            hand_recs.append({
                "hand": h,
                "n": int(v.sum()),
                **{k: float(arr.mean()) for k, arr in sc.items()},
                **{f"{k}_sum": float(arr.sum()) for k, arr in sc.items()},
            })
        out["gates"][gname] = hand_recs

    # HaWoR official slice100 on first 100 frames (and remainder if >=16 -> 50f)
    for gname, gmask in (("all_gt", matched_base), ("inframe", matched_base & inframe)):
        s100_recs = []
        for s0 in range(0, N, 100):
            s1 = min(N, s0 + 100)
            if s1 - s0 < 16:
                continue
            for h in (0, 1):
                v = gmask[s0:s1, h]
                if int(v.sum()) < 2:
                    continue
                sc = score_single_hand_track(
                    J_pr_w[s0:s1][v, h], J_gt_w[s0:s1][v, h],
                    J_cam_pr[s0:s1][v, h], J_cam_gt[s0:s1][v, h],
                )
                s100_recs.append({
                    "hand": h,
                    "n": int(v.sum()),
                    "PA_sum": float(sc["PA"].sum()),
                    "WA_sim_sum": float(sc["WA_sim"].sum()),
                    "W_sim_sum": float(sc["W_sim"].sum()),
                    "WA_se3_sum": float(sc["WA_se3"].sum()),
                    "W_se3_sum": float(sc["W_se3"].sum()),
                })
        out["slice100"][gname] = s100_recs

    return out


def aggregate_clip_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate clip150 records under clip_mean (EgoX), hand_clip_mean (DewHand), frame_mean (HaWoR)."""
    valid_recs = [r for r in records if not r.get("skip")]
    metrics = ("PA", "WA_sim", "WA_se3", "W_sim", "W_se3", "W0", "Cam", "RR")
    summary: dict[str, Any] = {
        "num_clips": len(valid_recs),
        "cov_pct": round(100.0 * sum(r["matched_hands"] for r in valid_recs) / max(1, sum(r["gt_hands"] for r in valid_recs)), 2),
        "ate_w0_mm": round(float(np.mean([r["ate_w0"] for r in valid_recs])), 2) if valid_recs else -1.0,
        "ate_se3_mm": round(float(np.mean([r["ate_se3"] for r in valid_recs])), 2) if valid_recs else -1.0,
        "ate_sim3_mm": round(float(np.mean([r["ate_sim3"] for r in valid_recs])), 2) if valid_recs else -1.0,
        "gates": {},
        "slice100": {},
    }

    for gname in ("all_gt", "inframe", "full_in"):
        clip_means: dict[str, list[float]] = defaultdict(list)
        hc_means: dict[str, list[float]] = defaultdict(list)
        frame_sums: dict[str, float] = defaultdict(float)
        frame_cnt = 0
        n_hc = 0
        for r in valid_recs:
            hrecs = r["gates"].get(gname, [])
            if not hrecs:
                continue
            for m in metrics:
                clip_means[m].append(float(np.mean([hr[m] for hr in hrecs])))
            for hr in hrecs:
                n_hc += 1
                frame_cnt += int(hr["n"])
                for m in metrics:
                    hc_means[m].append(float(hr[m]))
                    frame_sums[m] += float(hr[f"{m}_sum"])
        summary["gates"][gname] = {
            "n_clips_used": len(clip_means["PA"]),
            "n_hand_clips": n_hc,
            "n_frames": frame_cnt,
            "clip_mean": {m: round(float(np.mean(clip_means[m])), 2) for m in metrics} if clip_means["PA"] else {},
            "hand_clip_mean": {m: round(float(np.mean(hc_means[m])), 2) for m in metrics} if hc_means["PA"] else {},
            "frame_mean": {m: round(frame_sums[m] / max(1, frame_cnt), 2) for m in metrics} if frame_cnt > 0 else {},
        }

    for gname in ("all_gt", "inframe"):
        for side_tag, allowed in (("right", {1}), ("both", {0, 1})):
            n_tot = 0
            sums = defaultdict(float)
            for r in valid_recs:
                for sr in r["slice100"].get(gname, []):
                    if sr["hand"] not in allowed:
                        continue
                    n_tot += int(sr["n"])
                    for k in ("PA", "WA_sim", "W_sim", "WA_se3", "W_se3"):
                        sums[k] += float(sr[f"{k}_sum"])
            summary["slice100"][f"{gname}_{side_tag}"] = (
                {k: round(sums[k] / max(1, n_tot), 2) for k in ("PA", "WA_sim", "W_sim", "WA_se3", "W_se3")}
                if n_tot > 0 else {}
            )
    return summary


def select_calibration_clips(paper_splits: dict[str, list[str]], data_root: Path) -> dict[str, list[tuple[str, int]]]:
    """Deterministic stratified calibration subset (15 H2O + 15 HOT3D + 10 ARCTIC = 40 clips = 6,000f)."""
    targets = {"h2o": 15, "hot3d": 15, "arctic": 10}
    calib: dict[str, list[tuple[str, int]]] = {}
    for ds, n_pick in targets.items():
        raw_idx = json.loads((data_root / ds / "index.json").read_text())
        idx = raw_idx.get("units", raw_idx)
        units = sorted(paper_splits[ds])
        # Pick evenly spaced units that have >= 150 frames
        valid_u = [u for u in units if int(idx[u]["n"]) >= CLIP_LEN]
        pick_idx = np.linspace(0, len(valid_u) - 1, min(n_pick, len(valid_u)), dtype=int)
        clips = []
        for i, pi in enumerate(pick_idx):
            u = valid_u[int(pi)]
            nf = int(idx[u]["n"])
            n_c = nf // CLIP_LEN
            # Spread clip offset across sequence (early / mid / late)
            c_idx = (i * 3) % max(1, n_c)
            clips.append((u, c_idx * CLIP_LEN))
        calib[ds] = clips
    return calib


def build_model_from_ckpt(ckpt_path: Path, device: torch.device, use_ema: bool = True) -> tuple[HandD4RTMaster, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    step = int(ckpt.get("step", -1))
    raw_cfg = ckpt.get("cfg", {})
    valid_fields = {f.name for f in dataclasses.fields(HandD4RTUCPEConfig)}
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    cfg = HandD4RTUCPEConfig(**filtered) if filtered else HandD4RTUCPEConfig.final_soma4d()
    model = HandD4RTMaster(cfg).to(device)
    sd = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    missing, unexpected = load_soma4d_state_dict(model, sd)
    model.eval()
    print(
        f"[Soma4D] Loaded {ckpt_path.name} (step={step}, ema={use_ema}) | "
        f"hard_solve_ik={cfg.hard_solve_ik} causal={cfg.use_causal_decoder} | "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    return model, step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="soma4d_s1k_ema")
    ap.add_argument("--use-ema", action="store_true", default=True)
    ap.add_argument("--raw", action="store_true", default=False)
    ap.add_argument("--datasets", type=str, default="h2o,arctic,hot3d")
    ap.add_argument("--paper-json", type=Path, default=Path("/global/scratch/users/ghr/zqy/fdw9/eval/units_v1/paper.json"))
    ap.add_argument("--data-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/fe2_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/soma4d_final/runs/eval_egox_clip150"))
    ap.add_argument("--calib-only", action="store_true", default=False)
    args = ap.parse_args()

    use_ema = not args.raw
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper_splits = json.loads(args.paper_json.read_text())
    calib_map = select_calibration_clips(paper_splits, args.data_root)
    (args.out_dir / "calib_clips_manifest.json").write_text(json.dumps(calib_map, indent=2))

    model, step = build_model_from_ckpt(args.ckpt, device=device, use_ema=use_ema)
    streamer = TurboPersistentStaticAnchorStream.soma4d_final(model, device=device)

    all_results: dict[str, Any] = {
        "tag": args.tag,
        "ckpt": str(args.ckpt),
        "step": step,
        "use_ema": use_ema,
        "datasets": {},
        "calib_subset": {},
    }

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    for ds in ds_list:
        t0_ds = time.perf_counter()
        units = sorted(paper_splits[ds])
        calib_set = set(calib_map.get(ds, []))
        pred_save_dir = args.out_dir / "preds" / args.tag / ds
        pred_save_dir.mkdir(parents=True, exist_ok=True)

        full_records: list[dict[str, Any]] = []
        calib_records: list[dict[str, Any]] = []
        fps_list: list[float] = []
        f_err_list: list[float] = []

        for ui, uid in enumerate(units):
            npz_p = args.data_root / ds / "units" / f"{uid}.npz"
            frm_dir = args.data_root / ds / "frames" / uid
            with np.load(npz_p, allow_pickle=False) as z:
                n_total = int(z["n"])
                aspect = float(z["aspect"]) if "aspect" in z else 1.0
                K256 = np.asarray(z["K256"], dtype=np.float32)
                cam_T_all = np.asarray(z["cam_T"], dtype=np.float32)
                cam_valid_all = np.asarray(z["cam_valid"], dtype=bool)
                J_cam_all = np.asarray(z["J_cam"], dtype=np.float32)
                hand_valid_all = np.asarray(z["hand_valid"], dtype=bool)

            starts = list(range(0, n_total - CLIP_LEN + 1, CLIP_LEN))
            if args.calib_only:
                starts = [s0 for s0 in starts if (uid, s0) in calib_set]
                if not starts:
                    continue

            for s0 in starts:
                s1 = s0 + CLIP_LEN
                frames = np.stack([_load_rgb(frm_dir / f"{fi:05d}.jpg", (256, 256)) for fi in range(s0, s1)], axis=0)
                vid_t = torch.from_numpy(frames)
                out = streamer.run_sequence(vid_t, aspect_ratio=aspect, return_extra=True)
                fps_list.append(float(out["fps"]))
                f_pred = float(out["cam_params"][0].item())
                f_gt = float(K256[0, 0])
                f_err_list.append(abs(f_pred - f_gt) / max(f_gt, 1e-3) * 100.0)

                T_pr = out["T_w_cam"].numpy()
                J_c_pr = out["mano_xyz_cam"].numpy()
                pv = np.ones((CLIP_LEN, 2), dtype=bool)
                cid = f"{uid}_c{s0:05d}"

                rec = score_clip150(
                    T_c2w_pr=T_pr,
                    J_cam_pr=J_c_pr,
                    pred_valid=pv,
                    T_c2w_gt=cam_T_all[s0:s1],
                    cam_valid=cam_valid_all[s0:s1],
                    J_cam_gt=J_cam_all[s0:s1],
                    hand_valid=hand_valid_all[s0:s1],
                    K256=K256,
                    clip_id=cid,
                )
                full_records.append(rec)
                if (uid, s0) in calib_set:
                    calib_records.append(rec)
                    np.savez_compressed(
                        pred_save_dir / f"{cid}.npz",
                        T_c2w_pred=T_pr.astype(np.float32),
                        J_cam_pred=J_c_pr.astype(np.float32),
                        J_world_pred=out["mano_xyz_world"].numpy().astype(np.float32),
                        pred_valid=pv,
                        fps=np.float32(out["fps"]),
                        cam_params_pred=out["cam_params"].numpy().astype(np.float32),
                    )

            if (ui + 1) % 5 == 0 or (ui + 1) == len(units):
                dt = time.perf_counter() - t0_ds
                print(
                    f"[{args.tag} | {ds}] unit {ui+1}/{len(units)} ({uid}) | "
                    f"clips={len(full_records)} | avg_fps={np.mean(fps_list):.1f} | elapsed={dt:.1f}s",
                    flush=True,
                )

        ds_agg = aggregate_clip_records(full_records)
        ds_agg["avg_fps"] = round(float(np.mean(fps_list)), 1) if fps_list else 0.0
        ds_agg["f_err_pct"] = round(float(np.mean(f_err_list)), 2) if f_err_list else 0.0
        all_results["datasets"][ds] = ds_agg

        cal_agg = aggregate_clip_records(calib_records)
        all_results["calib_subset"][ds] = cal_agg

        print(f"\n================ [{args.tag}] {ds.upper()} FULL ({ds_agg['num_clips']} clips, {ds_agg['avg_fps']} FPS, f_err={ds_agg['f_err_pct']}%) ================", flush=True)
        for gn in ("all_gt", "inframe", "full_in"):
            g = ds_agg["gates"][gn]
            print(f"  [{gn:7s}] clip_mean     : {g['clip_mean']}", flush=True)
            print(f"  [{gn:7s}] hand_clip_mean: {g['hand_clip_mean']}", flush=True)
            print(f"  [{gn:7s}] frame_mean    : {g['frame_mean']}", flush=True)
        print(f"  [slice100] all_gt_right={ds_agg['slice100'].get('all_gt_right')} | inframe_right={ds_agg['slice100'].get('inframe_right')}", flush=True)
        print(f"  [CALIB {cal_agg['num_clips']}c] all_gt clip_mean={cal_agg['gates']['all_gt']['clip_mean']} | inframe clip_mean={cal_agg['gates']['inframe']['clip_mean']}\n", flush=True)

        # Save incrementally after every dataset
        out_json = args.out_dir / f"{args.tag}_summary.json"
        out_json.write_text(json.dumps(all_results, indent=2))
        print(f"[Saved] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
