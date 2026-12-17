#!/usr/bin/env python3
"""Prepare Native High-Res Frames (`1280x720` H2O & `960x960` Rectified HOT3D) for Exact EgoX Protocol HaWoR Calibration.

Usage (two stages so avwam python handles HOT3D fisheye->pinhole remapping and HaWoR py310 env runs HaWoR):
  Stage 1 (`--stage prep`, avwam python):
    Builds `/tmp/.../highres_manifest.json` mapping the exact 15 H2O + 15 HOT3D calibration clips to:
    - H2O  : native `1280x720` PNG paths directly in `/global/scratch/users/ghr/zqy/dataset/h2o/extracted/...` + `cam_intrinsics.txt`
    - HOT3D: `960x960` upright rectified pinhole JPGs remapped from raw `1408x1408` Aria `preview_rgb.mp4` via `omegahand.fe2_prep.hot3d.rect_maps`
             with exact `K960 = [415.2512, 415.2512, 479.5, 479.5]` matching `fe2_data` GT `J_cam` & `cam_T` to <1 px!
  Stage 2 (`--stage run`, HaWoR py310 python):
    Runs `HaWoRResidentPipeline` (calibrated with native `K`) on those native high-res frames and scores ALL `clip150` + `slice100` variants!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLIP_LEN = 150


# ---------------------------------------------------------------------------
# Stage 1: Native High-Res Frame & Intrinsics Preparation (avwam Python)
# ---------------------------------------------------------------------------

def stage_prep(args: argparse.Namespace) -> None:
    sys.path.insert(0, "/global/scratch/users/ghr/zqy/fdw9/src")
    from omegahand.fe2_prep import hot3d as H3D

    calib = json.loads(args.calib_manifest.read_text())
    tmp_dir = args.tmp_dir
    tmp_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, list[dict]] = {"h2o": [], "hot3d": []}

    # 1. H2O native 1280x720 PNGs (zero copying!)
    h2o_raw = Path("/global/scratch/users/ghr/zqy/dataset/h2o/extracted")
    for uid, s0 in calib["h2o"]:
        # uid = H2O_s4_h1_0 -> subject4_ego/h1/0/cam4
        parts = uid.split("_")
        subj = parts[1].replace("s", "subject") + "_ego"
        scene, k = parts[2], parts[3]
        cam_dir = h2o_raw / subj / scene / k / "cam4"
        intr_vals = [float(x) for x in (cam_dir / "cam_intrinsics.txt").read_text().strip().split()]
        fx, fy, cx, cy, W, H = intr_vals[:6]
        rgb_dir = cam_dir / "rgb"
        imgfiles = [str(rgb_dir / f"{fi:06d}.png") for fi in range(s0, s0 + CLIP_LEN)]
        assert Path(imgfiles[0]).exists() and Path(imgfiles[-1]).exists(), f"Missing raw H2O frame for {uid}@{s0}"
        manifest["h2o"].append({
            "uid": uid,
            "s0": int(s0),
            "cid": f"{uid}_c{s0:05d}",
            "imgfiles": imgfiles,
            "calib_gt": [fx, fy, cx, cy, 1.0, 0.0],
            "hw": [int(H), int(W)],
        })
    print(f"[Prep H2O] Ready {len(manifest['h2o'])} native 1280x720 clips", flush=True)

    # 2. HOT3D native 960x960 upright rectified pinhole from raw 1408x1408 preview_rgb.mp4
    # Group by sequence so we only open each mp4 & build rect_maps once
    by_seq: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for uid, s0 in calib["hot3d"]:
        seq = uid[4:]  # strip "H3D_"
        by_seq[seq].append((uid, int(s0)))

    # K960 exact match to fe2_data K480 (SS=2 -> 960x960)
    K480 = H3D.K480.astype(np.float64)
    fx960 = float(K480[0, 0] * 2.0)
    fy960 = float(K480[1, 1] * 2.0)
    cx960 = float((K480[0, 2] + 0.5) * 2.0 - 0.5)
    cy960 = float((K480[1, 2] + 0.5) * 2.0 - 0.5)
    print(f"[Prep HOT3D] Target 960x960 pinhole K: fx={fx960:.3f} fy={fy960:.3f} cx={cx960:.2f} cy={cy960:.2f}", flush=True)

    verified_once = False
    for seq, items in sorted(by_seq.items()):
        raw = H3D.load_raw(seq)
        px, py = H3D.rect_maps(raw["entry"], 1408, 1408)
        mp4 = H3D.mp4_path(seq)
        cap = cv2.VideoCapture(str(mp4))
        for uid, s0 in items:
            cid = f"{uid}_c{s0:05d}"
            cdir = tmp_dir / "hot3d_960" / cid
            cdir.mkdir(parents=True, exist_ok=True)
            cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
            imgfiles = []
            for i in range(CLIP_LEN):
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Failed reading frame {s0+i} from {mp4}")
                rect_bgr = cv2.remap(bgr, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                if not verified_once and i == 0:
                    fe2_ref = cv2.imread(f"/global/scratch/users/ghr/zqy/fe2_data/hot3d/frames/{uid}/{s0:05d}.jpg")
                    down = cv2.resize(rect_bgr, (256, 256), interpolation=cv2.INTER_AREA)
                    diff = float(np.abs(down.astype(np.float32) - fe2_ref.astype(np.float32)).mean())
                    print(f"[Prep HOT3D Verify] {cid} 960->256 vs fe2_data L1 diff = {diff:.2f} px (expect < 3.0)", flush=True)
                    verified_once = True
                fp = cdir / f"{i:05d}.jpg"
                cv2.imwrite(str(fp), rect_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                imgfiles.append(str(fp))
            manifest["hot3d"].append({
                "uid": uid,
                "s0": int(s0),
                "cid": cid,
                "imgfiles": imgfiles,
                "calib_gt": [fx960, fy960, cx960, cy960, 1.0, 0.0],
                "hw": [960, 960],
            })
        cap.release()
    print(f"[Prep HOT3D] Ready {len(manifest['hot3d'])} native 960x960 rectified clips", flush=True)

    out_m = tmp_dir / "highres_manifest.json"
    out_m.write_text(json.dumps(manifest, indent=2))
    print(f"[Prep Done] -> {out_m}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Run HaWoR on Native High-Res Frames (HaWoR py310 Python)
# ---------------------------------------------------------------------------

def stage_run(args: argparse.Namespace) -> None:
    scripts_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(scripts_dir))
    sys.path.insert(0, str(scripts_dir / "world_bench"))
    from run_hawor import HaWoRResidentPipeline
    from eval_egox_clip150_hawor import score_clip150, aggregate_records

    manifest = json.loads((args.tmp_dir / "highres_manifest.json").read_text())
    pipe = HaWoRResidentPipeline(args.hawor_repo)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path("/global/scratch/users/ghr/zqy/fe2_data")

    results = {"tag": "hawor_cal_native_highres", "datasets": {}}

    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        t0_ds = time.perf_counter()
        pred_dir = args.out_dir / "preds" / "hawor_cal_native_highres" / ds
        pred_dir.mkdir(parents=True, exist_ok=True)
        recs = []
        fps_list = []

        for ci, item in enumerate(manifest[ds]):
            uid, s0, cid = item["uid"], int(item["s0"]), item["cid"]
            s1 = s0 + CLIP_LEN
            with np.load(data_root / ds / "units" / f"{uid}.npz", allow_pickle=False) as z:
                K256 = np.asarray(z["K256"], dtype=np.float32)
                cam_T = np.asarray(z["cam_T"][s0:s1], dtype=np.float32)
                cam_valid = np.asarray(z["cam_valid"][s0:s1], dtype=bool)
                J_cam = np.asarray(z["J_cam"][s0:s1], dtype=np.float32)
                hand_valid = np.asarray(z["hand_valid"][s0:s1], dtype=bool)

            out_p = pred_dir / f"{cid}.npz"
            if out_p.exists():
                pr = dict(np.load(out_p, allow_pickle=False))
            else:
                calib_gt = np.asarray(item["calib_gt"], dtype=np.float32)
                pr = pipe.infer_sequence(item["imgfiles"], calib_gt, calibrated=True)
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
            g_all = rec["gates"]["all_gt"]
            pa_c = np.mean([x["PA"] for x in g_all]) if g_all else -1
            wa_c = np.mean([x["WA_sim"] for x in g_all]) if g_all else -1
            w_c = np.mean([x["W_sim"] for x in g_all]) if g_all else -1
            print(
                f"[hawor_hi | {ds}] {ci+1}/{len(manifest[ds])} {cid} | "
                f"PA={pa_c:.2f} WA={wa_c:.2f} W={w_c:.2f} cov={100.0*rec['matched_hands']/max(1,rec['gt_hands']):.1f}% "
                f"fps={float(pr['fps']):.2f} ({time.perf_counter()-t0_ds:.0f}s)",
                flush=True,
            )

        agg = aggregate_records(recs)
        agg["avg_fps"] = round(float(np.mean(fps_list)), 2) if fps_list else 0.0
        results["datasets"][ds] = agg

        print(f"\n================ [hawor_cal_native_highres] {ds.upper()} ({agg['num_clips']} clips, cov={agg['cov_pct']}%, {agg['avg_fps']} FPS) ================", flush=True)
        for gn in ("all_gt", "inframe", "full_in"):
            g = agg["gates"][gn]
            print(f"  [{gn:7s}] clip_mean : {g['clip_mean']}", flush=True)
            print(f"  [{gn:7s}] frame_mean: {g['frame_mean']}", flush=True)
        print(f"  [slice100] all_gt_right={agg['slice100'].get('all_gt_right')} | inframe_right={agg['slice100'].get('inframe_right')}\n", flush=True)

        out_json = args.out_dir / "hawor_cal_native_highres_summary.json"
        out_json.write_text(json.dumps(results, indent=2))
        print(f"[Saved] -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "run"], required=True)
    ap.add_argument("--calib-manifest", type=Path, default=Path("/global/scratch/users/ghr/zqy/soma4d_final/runs/eval_egox_clip150/calib_clips_manifest.json"))
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--hawor-repo", type=Path, default=Path("/tmp/hawor_work/HaWoR"))
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/soma4d_final/runs/eval_egox_clip150"))
    ap.add_argument("--datasets", type=str, default="h2o,hot3d")
    args = ap.parse_args()
    if args.stage == "prep":
        stage_prep(args)
    else:
        stage_run(args)


if __name__ == "__main__":
    main()
