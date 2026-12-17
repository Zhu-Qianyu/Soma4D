#!/usr/bin/env python3
"""Benchmark Independent Dual-Teacher 2D Hand Consensus (`WiLoR` + `RTMPose-Hand`) against Real Ground Truth.

Evaluates single-teacher and dual-teacher consensus 2D keypoint accuracy (in 256x256 pixels)
and joint retention rate directly on:
  1. `fe2_data/egoexo` val (human-annotated wild Aria pure-ego bare hands, `hand_jmask` + `Z > 0.08`),
  2. `fe2_data/hot3d` holdout (OptiTrack <2mm gold 3D->2D pure-ego Aria bare hands),
  3. `fe2_data/arctic` holdout (bimanual intricate hand-object articulation).

Proves empirically which agreement threshold `tau` (px @ 256px) guarantees sub-2px 2D accuracy
against human/mocap ground truth BEFORE running full 153-hour wild video extraction.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

OPENPOSE21_PARENTS = (
    -1,
    0, 1, 2, 3,
    0, 5, 6, 7,
    0, 9, 10, 11,
    0, 13, 14, 15,
    0, 17, 18, 19,
)
EDGES = [(p, c) for c, p in enumerate(OPENPOSE21_PARENTS) if p >= 0]


def project_pinhole_256(J_cam: np.ndarray, K256: np.ndarray) -> np.ndarray:
    z = np.clip(J_cam[..., 2:3], 1e-4, None)
    u = K256[0, 0] * (J_cam[..., 0:1] / z) + K256[0, 2]
    v = K256[1, 1] * (J_cam[..., 1:2] / z) + K256[1, 2]
    return np.concatenate([u, v], axis=-1)


def cam_crop_to_full(
    cam_bbox: torch.Tensor,
    box_center: torch.Tensor,
    box_size: torch.Tensor,
    img_size: torch.Tensor,
    focal_length: float | torch.Tensor = 5000.0,
) -> torch.Tensor:
    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    w_2, h_2 = img_w / 2.0, img_h / 2.0
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2.0 * focal_length / bs
    tx = (2.0 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2.0 * (cy - h_2) / bs) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def project_wilor_kpts(points_3d: np.ndarray, cam_t: np.ndarray, focal_length: float, img_wh: np.ndarray) -> np.ndarray:
    pts = points_3d + cam_t[None, :]
    z = np.clip(pts[:, 2:3], 1e-4, None)
    cx, cy = float(img_wh[0]) * 0.5, float(img_wh[1]) * 0.5
    u = focal_length * (pts[:, 0:1] / z) + cx
    v = focal_length * (pts[:, 1:2] / z) + cy
    return np.concatenate([u, v], axis=-1)


class WiLoRTeacher:
    """Teacher A: YOLO hand detector + WiLoR ViT-H MANO 2D regressor (headless, zero pyrender/Lightning overhead)."""

    def __init__(
        self,
        wilor_repo: str,
        ckpt_path: str,
        det_path: str,
        mano_dir: str = "/global/scratch/users/ghr/zqy/third_party_eval/wilor/mano_data",
        device: str = "cuda",
    ) -> None:
        if wilor_repo not in sys.path:
            sys.path.insert(0, wilor_repo)
        # Headless fast-boot stubs: avoid OpenGL/X11 hang (`pyrender`) and 4-min Lustre/HF import storm (`pytorch_lightning`)
        import types
        if "pyrender" not in sys.modules:
            _pr = types.ModuleType("pyrender")
            for _attr in (
                "Node", "Scene", "Mesh", "DirectionalLight", "IntrinsicsCamera",
                "MetallicRoughnessMaterial", "OffscreenRenderer", "Viewer",
            ):
                setattr(_pr, _attr, object)
            _pr.RenderFlags = types.SimpleNamespace(RGBA=0)
            sys.modules["pyrender"] = _pr

        if "pytorch_lightning" not in sys.modules:
            _pl = types.ModuleType("pytorch_lightning")
            class _LiteModule(torch.nn.Module):
                def save_hyperparameters(self, *args, **kwargs):
                    pass
            _pl.LightningModule = _LiteModule
            _pl_util = types.ModuleType("pytorch_lightning.utilities")
            _pl_util.rank_zero_only = lambda fn: fn
            _pl_util.rank_zero = types.SimpleNamespace(rank_zero_only=lambda fn: fn)
            _pl.utilities = _pl_util
            sys.modules["pytorch_lightning"] = _pl
            sys.modules["pytorch_lightning.utilities"] = _pl_util
            sys.modules["pytorch_lightning.utilities.rank_zero"] = _pl_util.rank_zero

        t0 = time.time()
        print("  [WiLoR 1/3] Importing YOLO & WiLoR modules...", flush=True)
        from ultralytics import YOLO
        from wilor.configs import get_config
        from wilor.models.wilor import WiLoR
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.utils import recursive_to

        self.ViTDetDataset = ViTDetDataset
        self.recursive_to = recursive_to
        self.cam_crop_to_full = cam_crop_to_full
        self.device = torch.device(device)

        cfg_path = str(Path(wilor_repo) / "pretrained_models" / "model_config.yaml")
        model_cfg = get_config(cfg_path, update_cachedir=True)
        model_cfg.defrost()
        if ("vit" in model_cfg.MODEL.BACKBONE.TYPE) and ("BBOX_SHAPE" not in model_cfg.MODEL):
            model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        if "PRETRAINED_WEIGHTS" in model_cfg.MODEL.BACKBONE:
            model_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        model_cfg.MANO.DATA_DIR = mano_dir + "/"
        model_cfg.MANO.MODEL_PATH = mano_dir + "/"
        model_cfg.MANO.MEAN_PARAMS = str(Path(mano_dir) / "mano_mean_params.npz")
        model_cfg.freeze()
        self.model_cfg = model_cfg

        print(f"  [WiLoR 2/3] Instantiating WiLoR + loading {ckpt_path} ({time.time()-t0:.1f}s)...", flush=True)
        self.model = WiLoR(cfg=model_cfg, init_renderer=False)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        print(f"  [WiLoR 2/3] Loaded state_dict (missing={len(missing)}, unexpected={len(unexpected)}) in {time.time()-t0:.1f}s", flush=True)
        self.model = self.model.to(self.device).eval()

        print(f"  [WiLoR 3/3] Loading YOLO detector {det_path}...", flush=True)
        _orig_load = torch.load
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
        try:
            self.detector = YOLO(det_path)
        finally:
            torch.load = _orig_load
        self.detector.to(self.device)
        print(f"  [WiLoR] Ready in {time.time()-t0:.1f}s!", flush=True)

    @torch.no_grad()
    def detect_and_predict(self, img_bgr: np.ndarray, conf_th: float = 0.30) -> list[dict[str, Any]]:
        det = self.detector(img_bgr, conf=conf_th, verbose=False)[0]
        if det.boxes is None or len(det.boxes) == 0:
            return []
        xyxy = det.boxes.xyxy.detach().cpu().numpy()
        cls = det.boxes.cls.detach().cpu().numpy()
        confs = det.boxes.conf.detach().cpu().numpy()

        # Keep at most highest-conf left (cls=0) and highest-conf right (cls=1)
        keep_idx = []
        for c_id in (0, 1):
            idxs = np.where(cls.astype(int) == c_id)[0]
            if len(idxs) > 0:
                best = idxs[int(np.argmax(confs[idxs]))]
                keep_idx.append(best)
        if not keep_idx:
            return []

        boxes = xyxy[keep_idx]
        rights = cls[keep_idx]
        scores = confs[keep_idx]

        ds = self.ViTDetDataset(self.model_cfg, img_bgr, boxes, rights, rescale_factor=2.0)
        batch = torch.utils.data.default_collate([ds[i] for i in range(len(ds))])
        batch = self.recursive_to(batch, self.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            out = self.model(batch)

        mult = (2.0 * batch["right"].float() - 1.0)
        pred_cam = out["pred_cam"].float().clone()
        pred_cam[:, 1] = mult * pred_cam[:, 1]
        box_center = batch["box_center"].float()
        box_size = batch["box_size"].float()
        img_size = batch["img_size"].float()
        scaled_f = float(self.model_cfg.EXTRA.FOCAL_LENGTH) / float(self.model_cfg.MODEL.IMAGE_SIZE) * img_size.max(dim=-1).values
        pred_cam_t = self.cam_crop_to_full(pred_cam, box_center, box_size, img_size, scaled_f).detach().cpu().numpy()

        results: list[dict[str, Any]] = []
        sf_np = scaled_f.detach().cpu().numpy()
        for i in range(len(keep_idx)):
            is_r = int(round(float(rights[i])))
            j3d = out["pred_keypoints_3d"][i].float().detach().cpu().numpy().copy()
            j3d[:, 0] = (2.0 * is_r - 1.0) * j3d[:, 0]
            wh = img_size[i].detach().cpu().numpy()
            kpts_2d = project_wilor_kpts(j3d, pred_cam_t[i], float(sf_np[i]), wh)
            results.append({
                "side": is_r,  # 0=left, 1=right
                "bbox": boxes[i].astype(np.float32),
                "det_conf": float(scores[i]),
                "uv_wilor": kpts_2d.astype(np.float32),  # [21, 2] in img_bgr pixels
            })
        return results


class RTMPoseHandTeacher:
    """Teacher B: Independent OpenMMLab RTMPose-Hand5 2D SimCC keypoint heatmap model (local ONNX GPU)."""

    def __init__(
        self,
        onnx_path: str = "/global/scratch/users/ghr/zqy/dataset/cache/rtmlib/rtmpose_hand5.onnx",
        device: str = "cuda",
    ) -> None:
        from rtmlib import RTMPose
        import onnxruntime as ort

        t0 = time.time()
        print(f"  [RTMPose] Loading local ONNX {onnx_path} on {device}...", flush=True)
        # Prevent 64-thread pthread_setaffinity_np errors & cgroup spinlock on Slurm nodes
        ort.set_default_logger_severity(3)
        _orig_sess = ort.InferenceSession

        def _capped_sess(*a, **kw):
            so = kw.get("sess_options") or ort.SessionOptions()
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            so.log_severity_level = 3
            kw["sess_options"] = so
            return _orig_sess(*a, **kw)

        ort.InferenceSession = _capped_sess
        try:
            self.pose_model = RTMPose(
                onnx_model=onnx_path,
                model_input_size=(256, 256),
                to_openpose=False,
                backend="onnxruntime",
                device=device,
            )
        finally:
            ort.InferenceSession = _orig_sess
        print(f"  [RTMPose] Ready in {time.time()-t0:.1f}s!", flush=True)

    def predict_on_boxes(self, img_bgr: np.ndarray, bboxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run RTMPose-Hand directly on `[M, 4]` xyxy hand boxes -> `(kpts [M, 21, 2], scores [M, 21])`."""
        kpts, scores = self.pose_model(img_bgr, bboxes=bboxes)
        return np.asarray(kpts, dtype=np.float32), np.asarray(scores, dtype=np.float32)


def draw_compare_tile(
    rgb_256: np.ndarray,
    gt_uv: np.ndarray,
    gt_mask: np.ndarray,
    w_uv: np.ndarray | None,
    r_uv: np.ndarray | None,
    acc_mask: np.ndarray | None,
    title: str,
) -> Image.Image:
    im = Image.fromarray(rgb_256)
    draw = ImageDraw.Draw(im)

    def _draw_skel(uv: np.ndarray, mask: np.ndarray, col: tuple[int, int, int], r: int = 2) -> None:
        for p, c in EDGES:
            if mask[p] and mask[c]:
                draw.line([(float(uv[p, 0]), float(uv[p, 1])), (float(uv[c, 0]), float(uv[c, 1]))], fill=col, width=1)
        for j in range(21):
            if mask[j]:
                x, y = float(uv[j, 0]), float(uv[j, 1])
                draw.ellipse([x - r, y - r, x + r, y + r], fill=col)

    _draw_skel(gt_uv, gt_mask, (0, 255, 80), r=2)      # Green = Human/Mocap GT
    if w_uv is not None:
        _draw_skel(w_uv, np.ones(21, bool), (0, 220, 255), r=1)  # Cyan = WiLoR
    if r_uv is not None:
        _draw_skel(r_uv, np.ones(21, bool), (255, 80, 220), r=1) # Magenta = RTMPose
    if w_uv is not None and r_uv is not None and acc_mask is not None:
        avg_uv = 0.5 * (w_uv + r_uv)
        _draw_skel(avg_uv, acc_mask, (255, 230, 0), r=2)         # Yellow = Accepted Consensus

    draw.rectangle([0, 0, 256, 16], fill=(0, 0, 0))
    draw.text((3, 2), title[:40], fill=(255, 255, 255))
    return im


def eval_dataset(
    ds_name: str,
    split: str,
    data_root: Path,
    wilor: WiLoRTeacher,
    rtmpose: RTMPoseHandTeacher,
    max_frames: int = 120,
    upscale_to: int = 448,
) -> tuple[dict[str, Any], list[Image.Image]]:
    ds_dir = data_root / ds_name
    meta = json.loads((ds_dir / "index.json").read_text())
    units = meta.get("units", meta)
    cand_uids = sorted(uid for uid, v in units.items() if isinstance(v, dict) and v.get("split") == split)
    if not cand_uids:
        cand_uids = sorted(uid for uid, v in units.items() if isinstance(v, dict) and v.get("split") == "val")

    rng = np.random.default_rng(2026)
    pick_uids = [cand_uids[i] for i in np.linspace(0, len(cand_uids) - 1, min(30, len(cand_uids)), dtype=int)]

    err_w_all, err_r_all = [], []
    # For each consensus threshold tau (px @ 256): store (err_avg_vs_gt, err_w_vs_gt, total_gt_joints, kept_joints)
    taus = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    cons_err: dict[float, list[float]] = {t: [] for t in taus}
    cons_kept: dict[float, int] = {t: 0 for t in taus}
    tot_gt_j = 0
    det_gt_j = 0
    per_joint_w = [[] for _ in range(21)]
    per_joint_r = [[] for _ in range(21)]
    tiles: list[Image.Image] = []

    n_done = 0
    t0 = time.time()
    for uid in pick_uids:
        if n_done >= max_frames:
            break
        npz_p = ds_dir / "units" / f"{uid}.npz"
        f_dir = ds_dir / "frames" / uid
        if not npz_p.exists() or not f_dir.exists():
            continue
        with np.load(npz_p, allow_pickle=False) as z:
            n = int(z["n"])
            K256 = np.asarray(z["K256"], dtype=np.float32)
            J_cam = np.asarray(z["J_cam"], dtype=np.float32)
            hv = np.asarray(z["hand_valid"], dtype=bool)
            jm = np.asarray(z["hand_jmask"], dtype=bool) if "hand_jmask" in z else np.ones(J_cam.shape[:3], dtype=bool)

        # Pick frames with visible valid hands inside image
        valid_frames = [fi for fi in range(n) if hv[fi].any()]
        if not valid_frames:
            continue
        f_picks = [valid_frames[i] for i in np.linspace(0, len(valid_frames) - 1, min(5, len(valid_frames)), dtype=int)]
        for fi in f_picks:
            if n_done >= max_frames:
                break
            im_p = f_dir / f"{fi:05d}.jpg"
            if not im_p.exists():
                continue
            img_bgr_orig = cv2.imread(str(im_p))
            if img_bgr_orig is None:
                continue
            rgb_256 = cv2.cvtColor(cv2.resize(img_bgr_orig, (256, 256)), cv2.COLOR_BGR2RGB)
            img_in = cv2.resize(img_bgr_orig, (upscale_to, upscale_to), interpolation=cv2.INTER_CUBIC)
            scale_to_256 = 256.0 / float(upscale_to)

            w_preds = wilor.detect_and_predict(img_in, conf_th=0.30)
            r_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            w_map: dict[int, dict[str, Any]] = {}
            if w_preds:
                bboxes = np.stack([p["bbox"] for p in w_preds], axis=0)
                r_kpts, r_scores = rtmpose.predict_on_boxes(img_in, bboxes)
                for idx_p, p in enumerate(w_preds):
                    side = p["side"]
                    w_map[side] = {
                        "uv": p["uv_wilor"] * scale_to_256,
                        "det_conf": p["det_conf"],
                    }
                    r_map[side] = (r_kpts[idx_p] * scale_to_256, r_scores[idx_p])

            n_done += 1
            for side in (0, 1):
                if not hv[fi, side]:
                    continue
                J = J_cam[fi, side]
                uv_gt = project_pinhole_256(J, K256)
                j_ok = (
                    jm[fi, side]
                    & np.all(np.isfinite(J), axis=-1)
                    & (J[:, 2] > 0.08)
                    & (uv_gt[:, 0] >= 4.0) & (uv_gt[:, 0] <= 252.0)
                    & (uv_gt[:, 1] >= 4.0) & (uv_gt[:, 1] <= 252.0)
                )
                n_ok = int(j_ok.sum())
                if n_ok < 6:
                    continue
                tot_gt_j += n_ok

                if side not in w_map:
                    continue
                det_gt_j += n_ok
                w_uv = w_map[side]["uv"]
                r_uv, r_sc = r_map[side]

                ew = np.linalg.norm(w_uv - uv_gt, axis=-1)
                er = np.linalg.norm(r_uv - uv_gt, axis=-1)
                agree = np.linalg.norm(w_uv - r_uv, axis=-1)
                e_avg = np.linalg.norm(0.5 * (w_uv + r_uv) - uv_gt, axis=-1)

                err_w_all.extend(ew[j_ok].tolist())
                err_r_all.extend(er[j_ok].tolist())
                for ji in range(21):
                    if j_ok[ji]:
                        per_joint_w[ji].append(float(ew[ji]))
                        per_joint_r[ji].append(float(er[ji]))

                for t in taus:
                    ok_all = (agree < t) & (r_sc >= 0.20) & (w_map[side]["det_conf"] >= 0.35)
                    # Hand-level anti-swap gate: require >= 8 agreeing joints across the 21-joint hand
                    if int(ok_all.sum()) < 8:
                        ok_all[:] = False
                    acc = j_ok & ok_all
                    if acc.any():
                        cons_err[t].extend(e_avg[acc].tolist())
                        cons_kept[t] += int(acc.sum())

                if len(tiles) < 6:
                    acc35 = (agree < 3.5) & (r_sc >= 0.20) & (w_map[side]["det_conf"] >= 0.35)
                    if int(acc35.sum()) < 8:
                        acc35[:] = False
                    tiles.append(draw_compare_tile(
                        rgb_256, uv_gt, j_ok, w_uv, r_uv, acc35,
                        f"{ds_name} s={side} k={int(acc35.sum())} w={ew[j_ok].mean():.1f} r={er[j_ok].mean():.1f}"
                    ))

    dt = time.time() - t0
    res: dict[str, Any] = {
        "dataset": ds_name,
        "split": split,
        "frames_eval": n_done,
        "fps": round(n_done / max(dt, 1e-3), 1),
        "tot_gt_joints": tot_gt_j,
        "det_recall_pct": round(100.0 * det_gt_j / max(1, tot_gt_j), 1),
        "wilor_mean_px": round(float(np.mean(err_w_all)), 2) if err_w_all else None,
        "wilor_med_px": round(float(np.median(err_w_all)), 2) if err_w_all else None,
        "rtmpose_mean_px": round(float(np.mean(err_r_all)), 2) if err_r_all else None,
        "rtmpose_med_px": round(float(np.median(err_r_all)), 2) if err_r_all else None,
        "wilor_max_joint_err_px": round(max((float(np.median(x)) for x in per_joint_w if x), default=0.0), 2),
        "rtmpose_max_joint_err_px": round(max((float(np.median(x)) for x in per_joint_r if x), default=0.0), 2),
        "consensus": {},
    }
    for t in taus:
        res["consensus"][f"tau_{t:.1f}px"] = {
            "mean_px": round(float(np.mean(cons_err[t])), 2) if cons_err[t] else None,
            "med_px": round(float(np.median(cons_err[t])), 2) if cons_err[t] else None,
            "p90_px": round(float(np.percentile(cons_err[t], 90)), 2) if cons_err[t] else None,
            "retention_of_gt_pct": round(100.0 * cons_kept[t] / max(1, tot_gt_j), 1),
            "retention_of_det_pct": round(100.0 * cons_kept[t] / max(1, det_gt_j), 1),
        }
    return res, tiles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/global/scratch/users/ghr/zqy/fe2_data")
    ap.add_argument("--wilor-repo", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/wilor/WiLoR")
    ap.add_argument("--wilor-ckpt", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/wilor/weights/wilor_final.ckpt")
    ap.add_argument("--det-ckpt", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/wilor/weights/detector.pt")
    ap.add_argument("--out-dir", type=str, default="/global/scratch/users/ghr/zqy/hand_d4rt/runs/bench_dual_teacher_2d")
    ap.add_argument("--max-frames", type=int, default=120)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    print("[Bench2D] Loading Teacher A (WiLoR ViT-H + YOLO)...", flush=True)
    wilor = WiLoRTeacher(args.wilor_repo, args.wilor_ckpt, args.det_ckpt, device="cuda")
    print("[Bench2D] Loading Teacher B (RTMPose-Hand5 ONNX GPU)...", flush=True)
    rtmpose = RTMPoseHandTeacher(device="cuda")

    summary: dict[str, Any] = {}
    all_tiles: list[Image.Image] = []
    for ds_name, split in [("egoexo", "val"), ("hot3d", "holdout"), ("arctic", "holdout")]:
        print(f"\n[Bench2D] Evaluating {ds_name} ({split})...", flush=True)
        res, tiles = eval_dataset(ds_name, split, data_root, wilor, rtmpose, max_frames=args.max_frames)
        summary[ds_name] = res
        all_tiles.extend(tiles[:4])
        print(json.dumps(res, indent=2), flush=True)

    (out_dir / "bench_dual_teacher_summary.json").write_text(json.dumps(summary, indent=2))
    if all_tiles:
        cols = 4
        rows = (len(all_tiles) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * 256, rows * 256), (15, 15, 15))
        for i, im in enumerate(all_tiles):
            canvas.paste(im, ((i % cols) * 256, (i // cols) * 256))
        canvas.save(out_dir / "bench_dual_teacher_sheet.jpg", quality=92)
    print(f"\n[Bench2D] Saved summary & visual sheet to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
