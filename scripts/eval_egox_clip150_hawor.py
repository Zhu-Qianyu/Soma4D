#!/usr/bin/env python3
"""HaWoR Official-Weight Calibration Runner on Exact EgoX `clip150` Subset (`15 H2O + 15 HOT3D + 10 ARCTIC`).

Runs inside HaWoR's prebuilt runtime (`/tmp/cmp_hawor_rt/env/bin/python`) using `HaWoRResidentPipeline`
in calibrated mode (`K256`, matching HaWoR's official HOT3D/H2O protocol & EgoX Table 2) on the exact
deterministic 40-clip `calib_clips_manifest.json` shared with `eval_egox_clip150_soma4d.py`.
Also scores Soma4D's saved predictions on the EXACT HaWoR-detected mask if present!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "world_bench"))

from run_hawor import HaWoRResidentPipeline

CLIP_LEN = 150


# Pure-NumPy copy of exact float64 scorer (so HaWoR's py310/torch1.13 env needs zero hand_d4rt imports!)
def umeyama_align(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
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


def apply_sim3(pts: np.ndarray, tf):
    if tf is None:
        return pts
    s, R, t = tf
    return s * (pts @ R.T) + t


def anchor_at_frame0(T_c2w: np.ndarray, J_cam: np.ndarray, f0: int = 0):
    T0 = T_c2w[f0].astype(np.float64)
    R0_inv = T0[:3, :3].T
    t0_inv = -(R0_inv @ T0[:3, 3])
    T0_inv = np.eye(4, dtype=np.float64)
    T0_inv[:3, :3] = R0_inv
    T0_inv[:3, 3] = t0_inv
    T_rel = np.einsum("ij,njk->nik", T0_inv, T_c2w.astype(np.float64))
    J_w = np.einsum("nij,nskj->nski", T_rel[:, :3, :3], J_cam.astype(np.float64)) + T_rel[:, None, None, :3, 3]
    return T_rel, J_w


def compute_inframe_masks(J_cam_gt: np.ndarray, K256: np.ndarray, hw=(256, 256)):
    H, W = hw
    fx, fy, cx, cy = float(K256[0, 0]), float(K256[1, 1]), float(K256[0, 2]), float(K256[1, 2])
    z = J_cam_gt[..., 2]
    z_safe = np.maximum(z, 1e-4)
    u = fx * (J_cam_gt[..., 0] / z_safe) + cx
    v = fy * (J_cam_gt[..., 1] / z_safe) + cy
    vis_j = (z > 0.06) & (u >= 0.0) & (u <= float(W - 1)) & (v >= 0.0) & (v <= float(H - 1))
    return vis_j.sum(axis=-1) >= 1, vis_j.sum(axis=-1) == 21


def score_single_hand_track(P_w: np.ndarray, G_w: np.ndarray, P_c: np.ndarray, G_c: np.ndarray):
    K = len(P_w)
    pa = np.empty(K, dtype=np.float64)
    for i in range(K):
        tf = umeyama_align(P_c[i], G_c[i], with_scale=True)
        pa[i] = float(np.linalg.norm(apply_sim3(P_c[i], tf) - G_c[i], axis=-1).mean() * 1000.0)
    cam = np.linalg.norm(P_c - G_c, axis=-1).mean(axis=-1) * 1000.0
    rr = np.linalg.norm((P_c - P_c[:, 0:1]) - (G_c - G_c[:, 0:1]), axis=-1).mean(axis=-1) * 1000.0
    w0 = np.linalg.norm(P_w - G_w, axis=-1).mean(axis=-1) * 1000.0
    tf_wa_sim = umeyama_align(P_w.reshape(-1, 3), G_w.reshape(-1, 3), with_scale=True)
    wa_sim = np.linalg.norm(apply_sim3(P_w.reshape(-1, 3), tf_wa_sim).reshape(K, 21, 3) - G_w, axis=-1).mean(axis=-1) * 1000.0
    tf_wa_se3 = umeyama_align(P_w.reshape(-1, 3), G_w.reshape(-1, 3), with_scale=False)
    wa_se3 = np.linalg.norm(apply_sim3(P_w.reshape(-1, 3), tf_wa_se3).reshape(K, 21, 3) - G_w, axis=-1).mean(axis=-1) * 1000.0
    tf_w_sim = umeyama_align(P_w[:2].reshape(-1, 3), G_w[:2].reshape(-1, 3), with_scale=True)
    w_sim = np.linalg.norm(apply_sim3(P_w.reshape(-1, 3), tf_w_sim).reshape(K, 21, 3) - G_w, axis=-1).mean(axis=-1) * 1000.0
    tf_w_se3 = umeyama_align(P_w[:2].reshape(-1, 3), G_w[:2].reshape(-1, 3), with_scale=False)
    w_se3 = np.linalg.norm(apply_sim3(P_w.reshape(-1, 3), tf_w_se3).reshape(K, 21, 3) - G_w, axis=-1).mean(axis=-1) * 1000.0
    return {"PA": pa, "Cam": cam, "RR": rr, "W0": w0, "WA_sim": wa_sim, "WA_se3": wa_se3, "W_sim": w_sim, "W_se3": w_se3}


def score_clip150(T_c2w_pr, J_cam_pr, pred_valid, T_c2w_gt, cam_valid, J_cam_gt, hand_valid, K256, clip_id):
    N = len(cam_valid)
    if not cam_valid.any():
        return {"clip_id": clip_id, "skip": True}
    f0 = int(np.argmax(cam_valid))
    T_pr_w, J_pr_w = anchor_at_frame0(T_c2w_pr, J_cam_pr, f0=f0)
    T_gt_w, J_gt_w = anchor_at_frame0(T_c2w_gt, J_cam_gt, f0=f0)
    Cp, Cg = T_pr_w[cam_valid, :3, 3], T_gt_w[cam_valid, :3, 3]
    ate_w0 = float(np.linalg.norm(Cp - Cg, axis=-1).mean() * 1000.0)
    ate_se3 = float(np.linalg.norm(apply_sim3(Cp, umeyama_align(Cp, Cg, False)) - Cg, axis=-1).mean() * 1000.0)
    ate_sim3 = float(np.linalg.norm(apply_sim3(Cp, umeyama_align(Cp, Cg, True)) - Cg, axis=-1).mean() * 1000.0)

    inframe, full_in = compute_inframe_masks(J_cam_gt, K256)
    finite_pr = np.isfinite(J_cam_pr).all(axis=(-1, -2)) & np.isfinite(J_pr_w).all(axis=(-1, -2))
    matched_base = hand_valid & cam_valid[:, None] & pred_valid & finite_pr

    out = {
        "clip_id": clip_id,
        "ate_w0": ate_w0,
        "ate_se3": ate_se3,
        "ate_sim3": ate_sim3,
        "gt_hands": int((hand_valid & cam_valid[:, None]).sum()),
        "matched_hands": int(matched_base.sum()),
        "gates": {},
        "slice100": {},
    }
    for gname, gmask in (("all_gt", matched_base), ("inframe", matched_base & inframe), ("full_in", matched_base & full_in)):
        hrecs = []
        for h in (0, 1):
            v = gmask[:, h]
            if int(v.sum()) < 2:
                continue
            sc = score_single_hand_track(J_pr_w[v, h], J_gt_w[v, h], J_cam_pr[v, h], J_cam_gt[v, h])
            hrecs.append({
                "hand": h,
                "n": int(v.sum()),
                **{k: float(arr.mean()) for k, arr in sc.items()},
                **{f"{k}_sum": float(arr.sum()) for k, arr in sc.items()},
            })
        out["gates"][gname] = hrecs

    for gname, gmask in (("all_gt", matched_base), ("inframe", matched_base & inframe)):
        s100 = []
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
                s100.append({
                    "hand": h,
                    "n": int(v.sum()),
                    **{f"{k}_sum": float(sc[k].sum()) for k in ("PA", "WA_sim", "W_sim", "WA_se3", "W_se3")},
                })
        out["slice100"][gname] = s100
    return out


def aggregate_records(records):
    valid_recs = [r for r in records if not r.get("skip")]
    metrics = ("PA", "WA_sim", "WA_se3", "W_sim", "W_se3", "W0", "Cam", "RR")
    summary = {
        "num_clips": len(valid_recs),
        "cov_pct": round(100.0 * sum(r["matched_hands"] for r in valid_recs) / max(1, sum(r["gt_hands"] for r in valid_recs)), 2),
        "ate_w0_mm": round(float(np.mean([r["ate_w0"] for r in valid_recs])), 2) if valid_recs else -1.0,
        "ate_se3_mm": round(float(np.mean([r["ate_se3"] for r in valid_recs])), 2) if valid_recs else -1.0,
        "ate_sim3_mm": round(float(np.mean([r["ate_sim3"] for r in valid_recs])), 2) if valid_recs else -1.0,
        "gates": {},
        "slice100": {},
    }
    for gname in ("all_gt", "inframe", "full_in"):
        clip_means = defaultdict(list)
        hc_means = defaultdict(list)
        frame_sums = defaultdict(float)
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


def select_calibration_clips(paper_splits, data_root: Path):
    targets = {"h2o": 15, "hot3d": 15, "arctic": 10}
    calib = {}
    for ds, n_pick in targets.items():
        raw_idx = json.loads((data_root / ds / "index.json").read_text())
        idx = raw_idx.get("units", raw_idx)
        units = sorted(paper_splits[ds])
        valid_u = [u for u in units if int(idx[u]["n"]) >= CLIP_LEN]
        pick_idx = np.linspace(0, len(valid_u) - 1, min(n_pick, len(valid_u)), dtype=int)
        clips = []
        for i, pi in enumerate(pick_idx):
            u = valid_u[int(pi)]
            nf = int(idx[u]["n"])
            n_c = nf // CLIP_LEN
            c_idx = (i * 3) % max(1, n_c)
            clips.append((u, c_idx * CLIP_LEN))
        calib[ds] = clips
    return calib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hawor-repo", type=Path, required=True)
    ap.add_argument("--paper-json", type=Path, default=Path("/global/scratch/users/ghr/zqy/fdw9/eval/units_v1/paper.json"))
    ap.add_argument("--data-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/fe2_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/soma4d_final/runs/eval_egox_clip150"))
    ap.add_argument("--datasets", type=str, default="h2o,hot3d,arctic")
    ap.add_argument("--calibrated", action="store_true", default=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper_splits = json.loads(args.paper_json.read_text())
    calib_map = select_calibration_clips(paper_splits, args.data_root)
    pipe = HaWoRResidentPipeline(args.hawor_repo)

    tag = "hawor_cal" if args.calibrated else "hawor_blind"
    results = {"tag": tag, "calibrated": args.calibrated, "datasets": {}}

    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        t0_ds = time.perf_counter()
        pred_dir = args.out_dir / "preds" / tag / ds
        pred_dir.mkdir(parents=True, exist_ok=True)
        recs = []
        fps_list = []

        for ci, (uid, s0) in enumerate(calib_map[ds]):
            s1 = s0 + CLIP_LEN
            cid = f"{uid}_c{s0:05d}"
            npz_p = args.data_root / ds / "units" / f"{uid}.npz"
            frm_dir = args.data_root / ds / "frames" / uid
            with np.load(npz_p, allow_pickle=False) as z:
                K256 = np.asarray(z["K256"], dtype=np.float32)
                cam_T = np.asarray(z["cam_T"][s0:s1], dtype=np.float32)
                cam_valid = np.asarray(z["cam_valid"][s0:s1], dtype=bool)
                J_cam = np.asarray(z["J_cam"][s0:s1], dtype=np.float32)
                hand_valid = np.asarray(z["hand_valid"][s0:s1], dtype=bool)

            out_p = pred_dir / f"{cid}.npz"
            if out_p.exists():
                pr = dict(np.load(out_p, allow_pickle=False))
            else:
                imgfiles = [str(frm_dir / f"{fi:05d}.jpg") for fi in range(s0, s1)]
                cam_params_gt = np.array([K256[0, 0], K256[1, 1], K256[0, 2], K256[1, 2], 1.0, 0.0], dtype=np.float32)
                pr = pipe.infer_sequence(imgfiles, cam_params_gt, calibrated=args.calibrated)
                np.savez_compressed(out_p, **pr)

            fps_list.append(float(pr["fps"]))
            rec = score_clip150(
                T_c2w_pr=pr["T_c2w_pred"],
                J_cam_pr=pr["J_cam_pred"],
                pred_valid=pr["pred_valid"].astype(bool),
                T_c2w_gt=cam_T,
                cam_valid=cam_valid,
                J_cam_gt=J_cam,
                hand_valid=hand_valid,
                K256=K256,
                clip_id=cid,
            )
            recs.append(rec)
            print(
                f"[{tag} | {ds}] clip {ci+1}/{len(calib_map[ds])} {cid} | "
                f"cov={100.0*rec['matched_hands']/max(1,rec['gt_hands']):.1f}% fps={float(pr['fps']):.2f} "
                f"elapsed={time.perf_counter()-t0_ds:.1f}s",
                flush=True,
            )

        agg = aggregate_records(recs)
        agg["avg_fps"] = round(float(np.mean(fps_list)), 2) if fps_list else 0.0
        results["datasets"][ds] = agg

        print(f"\n================ [{tag}] {ds.upper()} ({agg['num_clips']} clips, cov={agg['cov_pct']}%, {agg['avg_fps']} FPS) ================", flush=True)
        for gn in ("all_gt", "inframe", "full_in"):
            g = agg["gates"][gn]
            print(f"  [{gn:7s}] clip_mean     : {g['clip_mean']}", flush=True)
            print(f"  [{gn:7s}] frame_mean    : {g['frame_mean']}", flush=True)
        print(f"  [slice100] all_gt_right={agg['slice100'].get('all_gt_right')} | inframe_right={agg['slice100'].get('inframe_right')}\n", flush=True)

        out_json = args.out_dir / f"{tag}_calib_summary.json"
        out_json.write_text(json.dumps(results, indent=2))
        print(f"[Saved] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
