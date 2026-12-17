#!/usr/bin/env python3
"""Same-Protocol Evaluation Runner for HaWoR (CVPR 2025) in Both Calibrated & Blind Modes.

Runs inside HaWoR's prebuilt runtime (`/tmp/cmp_hawor_rt/env/bin/python`) with working directory
`/tmp/hawor_work/HaWoR`. Keeps all 4 networks (YOLO Hand Detector + HAWOR + Metric3D-ViT-Large +
Motion Infiller) resident on GPU across sequences and handles single-hand / zero-detection /
low-motion 32-frame clips cleanly without crashes.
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

import cv2
import numpy as np
import torch


def _setup_hawor_imports(hawor_repo: Path):
    os.chdir(str(hawor_repo))
    sys.path.insert(0, str(hawor_repo))
    sys.path.insert(0, str(hawor_repo / "thirdparty/Metric3D"))
    sys.path.insert(0, str(hawor_repo / "thirdparty/DROID-SLAM/droid_slam"))
    sys.path.insert(0, str(hawor_repo / "thirdparty/DROID-SLAM"))


class HaWoRResidentPipeline:
    def __init__(self, hawor_repo: Path) -> None:
        _setup_hawor_imports(hawor_repo)
        from ultralytics import YOLO
        from scripts.scripts_test_video.hawor_video import load_hawor
        from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
        from hawor.utils.rotation import angle_axis_to_rotation_matrix, rotation_matrix_to_angle_axis
        from lib.eval_utils.custom_utils import cam2world_convert, interpolate_bboxes, quaternion_to_matrix
        from lib.eval_utils.filling_utils import filling_postprocess, filling_preprocess
        from lib.pipeline.tools import parse_chunks, parse_chunks_hand_frame
        from lib.vis.renderer import Renderer
        from infiller.lib.model.network import TransformerModel
        import lib.pipeline.masked_droid_slam as mdslam
        from lib.pipeline.est_scale import est_scale_hybrid, est_scale_wo_mask
        from metric import Metric3D

        self.YOLO = YOLO
        self.run_mano = run_mano
        self.run_mano_left = run_mano_left
        self.aa_to_rot = angle_axis_to_rotation_matrix
        self.rot_to_aa = rotation_matrix_to_angle_axis
        self.cam2world_convert = cam2world_convert
        self.interpolate_bboxes = interpolate_bboxes
        self.quat_to_mat = quaternion_to_matrix
        self.filling_preprocess = filling_preprocess
        self.filling_postprocess = filling_postprocess
        self.parse_chunks = parse_chunks
        self.parse_chunks_hand_frame = parse_chunks_hand_frame
        self.Renderer = Renderer
        self.mdslam = mdslam
        self.est_scale_hybrid = est_scale_hybrid
        self.est_scale_wo_mask = est_scale_wo_mask

        self.device = torch.device("cuda")
        self.hawor_model, _ = load_hawor("./weights/hawor/checkpoints/hawor.ckpt")
        self.hawor_model = self.hawor_model.to(self.device).eval()

        self.metric3d = Metric3D("thirdparty/Metric3D/weights/metric_depth_vit_large_800k.pth")

        ckpt_inf = torch.load("./weights/hawor/checkpoints/infiller.pt", map_location=self.device)
        repr_dim = 2 * (3 + 10 + 16 * 6)
        self.horizon = 120
        self.infiller = TransformerModel(
            seq_len=self.horizon, input_dim=repr_dim, d_model=384, nhead=8,
            d_hid=2048, nlayers=8, dropout=0.05, out_dim=repr_dim, masked_attention_stage=True,
        ).to(self.device).eval()
        self.infiller.load_state_dict(ckpt_inf["transformer_encoder_state_dict"])

        faces = get_mano_faces()
        faces_new = np.array([
            [92, 38, 234], [234, 38, 239], [38, 122, 239], [239, 122, 279],
            [122, 118, 279], [279, 118, 215], [118, 117, 215], [215, 117, 214],
            [117, 119, 214], [214, 119, 121], [119, 120, 121], [121, 120, 78],
            [120, 108, 78], [78, 108, 79],
        ])
        self.faces_right = np.concatenate([faces, faces_new], axis=0)
        self.faces_left = self.faces_right[:, [0, 2, 1]]

    def _detect_tracks(self, imgfiles: list[str], thresh: float = 0.2) -> dict[int, list[dict]]:
        # Fresh YOLO tracker per video so ByteTrack state does not leak across videos
        det_model = self.YOLO("./weights/external/detector.pt")
        per_side_frame: dict[int, dict[int, dict]] = {0: {}, 1: {}}
        for t, imgpath in enumerate(imgfiles):
            img_cv2 = cv2.imread(imgpath)
            with torch.no_grad(), torch.cuda.amp.autocast():
                res = det_model.track(img_cv2, conf=thresh, persist=True, verbose=False)
                boxes = res[0].boxes.xyxy.cpu().numpy()
                confs = res[0].boxes.conf.cpu().numpy()
                cls_h = res[0].boxes.cls.cpu().numpy()
                if len(boxes) == 0:
                    continue
                boxes5 = np.hstack([boxes, confs[:, None]])
                for idx in range(len(boxes)):
                    side = 1 if float(cls_h[idx]) > 0.5 else 0
                    c_val = float(confs[idx])
                    prev = per_side_frame[side].get(t)
                    if prev is None or c_val > float(prev["det_box"][0, 4]):
                        per_side_frame[side][t] = {
                            "frame": t,
                            "det": True,
                            "det_box": boxes5[[idx]],
                            "det_handedness": np.array([float(side)], dtype=np.float32),
                        }
        return {
            0: [per_side_frame[0][t] for t in sorted(per_side_frame[0].keys())],
            1: [per_side_frame[1][t] for t in sorted(per_side_frame[1].keys())],
        }

    def _run_slam_and_scale(self, imgfiles: list[str], masks_np: np.ndarray, calib: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        N = len(imgfiles)
        masks_t = torch.from_numpy(masks_np)
        droid = None
        traj = None

        # Try default filter_thresh=2.4; if clip has < 4 keyframes (e.g. short 32f clip), retry with gentle threshold
        for f_th, w_up in ((2.4, min(8, max(2, N // 4))), (0.05, min(4, max(2, N // 8)))):
            try:
                self.mdslam.args.warmup = int(w_up)
                droid, traj = self.mdslam.run_slam(imgfiles, masks=masks_t, calib=calib.copy(), filter_thresh=f_th, disable_vis=True)
                n_kf = int(droid.video.counter.value)
                if n_kf >= 2 and traj is not None and len(traj) == N and np.isfinite(traj).all():
                    break
                del droid
                droid = None
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"[HaWoR-SLAM] filter_thresh={f_th} exception ({type(e).__name__}: {e}), retrying/falling back...", flush=True)
                if droid is not None:
                    del droid
                    droid = None
                torch.cuda.empty_cache()

        if droid is None or traj is None or len(traj) != N or not np.isfinite(traj).all():
            return torch.eye(3).unsqueeze(0).repeat(N, 1, 1).float(), torch.zeros((N, 3)).float()

        n_kf = int(droid.video.counter.value)
        tstamp = droid.video.tstamp.cpu().int().numpy()[:n_kf]
        disps = droid.video.disps_up.cpu().numpy()[:n_kf]
        del droid
        torch.cuda.empty_cache()

        H_d, W_d = self.mdslam.get_dimention(imgfiles)
        scales = []
        for i in range(n_kf):
            tk = int(tstamp[i])
            pred_d = self.metric3d(imgfiles[tk], calib.copy())
            pred_d = cv2.resize(pred_d, (W_d, H_d))
            slam_d = 1.0 / np.maximum(disps[i], 1e-6)
            msk = masks_np[tk].astype(np.uint8)
            min_th, max_th = 0.4, 0.7
            sc = float("nan")
            for _ in range(6):
                try:
                    sc = float(self.est_scale_hybrid(slam_d, pred_d, sigma=0.5, msk=msk, near_thresh=min_th, far_thresh=max_th))
                except Exception:
                    sc = float("nan")
                if np.isfinite(sc) and sc > 1e-3:
                    break
                min_th = max(0.05, min_th - 0.1)
                max_th += 0.3
            if not (np.isfinite(sc) and sc > 1e-3):
                try:
                    sc = float(self.est_scale_wo_mask(slam_d, pred_d, sigma=0.5))
                except Exception:
                    sc = float("nan")
            if np.isfinite(sc) and 1e-3 < sc < 100.0:
                scales.append(sc)

        median_s = float(np.median(scales)) if scales else 1.0
        t_c2w = torch.tensor(traj[:, :3], dtype=torch.float32) * median_s
        q_xyzw = torch.tensor(traj[:, 3:], dtype=torch.float32)
        R_c2w = self.quat_to_mat(q_xyzw[:, [3, 0, 1, 2]]).float()
        return R_c2w, t_c2w

    def infer_sequence(self, imgfiles: list[str], calib_gt: np.ndarray, calibrated: bool) -> dict[str, Any]:
        torch.cuda.synchronize()
        t_start = time.perf_counter()

        N = len(imgfiles)
        img0 = cv2.imread(imgfiles[0])
        H, W = img0.shape[:2]

        if calibrated:
            fx, fy, cx, cy = [float(x) for x in calib_gt[:4]]
            img_focal = 0.5 * (fx + fy)
            img_center = [cx, cy]
            calib = np.array([fx, fy, cx, cy], dtype=np.float32)
        else:
            # HaWoR's resolution-proportional blind `est_calib` (`max(H, W)`)
            img_focal = float(max(H, W))
            img_center = [W / 2.0, H / 2.0]
            calib = np.array([img_focal, img_focal, img_center[0], img_center[1]], dtype=np.float32)

        final_tracks = self._detect_tracks(imgfiles, thresh=0.2)
        imgfiles_arr = np.array(imgfiles)
        model_masks = np.zeros((N, H, W), dtype=bool)
        renderer = self.Renderer(W, H, img_focal, "cuda", bin_size=128, max_faces_per_bin=20000)

        cam_chunks: dict[int, list[tuple[np.ndarray, dict[str, torch.Tensor]]]] = {0: [], 1: []}
        for idx in (0, 1):
            trk = final_tracks[idx]
            if len(trk) < 2:
                continue
            boxes = np.concatenate([x["det_box"] for x in trk], axis=0)
            frames = np.array([x["frame"] for x in trk], dtype=np.int64)

            # Fill missing boxes across detected span `[frames[0] .. frames[-1]]` just like `hawor_video.py`
            f0, f1 = int(frames[0]), int(frames[-1])
            span_len = f1 - f0 + 1
            dense_boxes = np.zeros((span_len, 5), dtype=np.float32)
            dense_boxes[frames - f0] = boxes
            dense_boxes = self.interpolate_bboxes(dense_boxes)
            dense_frames = np.arange(f0, f1 + 1, dtype=np.int64)

            f_chunks, b_chunks = self.parse_chunks(dense_frames, dense_boxes, min_len=1)
            do_flip = (idx == 0)
            for f_ck, b_ck in zip(f_chunks, b_chunks):
                pad1 = (len(f_ck) == 1)
                f_in = np.concatenate([f_ck, f_ck]) if pad1 else f_ck
                b_in = np.concatenate([b_ck, b_ck], axis=0) if pad1 else b_ck
                with torch.no_grad():
                    results = self.hawor_model.inference(imgfiles_arr[f_in], b_in, img_focal=img_focal, img_center=img_center, do_flip=do_flip)
                sl = slice(0, 1) if pad1 else slice(None)
                data_out = {
                    "init_root_orient": results["pred_rotmat"][sl][None, :, 0].cpu(),
                    "init_hand_pose": results["pred_rotmat"][sl][None, :, 1:].cpu(),
                    "init_trans": results["pred_trans"][sl][None, :, 0].cpu(),
                    "init_betas": results["pred_shape"][sl][None, :].cpu(),
                }
                init_root = self.rot_to_aa(data_out["init_root_orient"])
                init_hp = self.rot_to_aa(data_out["init_hand_pose"])
                if do_flip:
                    init_root[..., 1] *= -1
                    init_root[..., 2] *= -1
                    init_hp[..., 1] *= -1
                    init_hp[..., 2] *= -1
                data_out["init_root_orient"] = self.aa_to_rot(init_root)
                data_out["init_hand_pose"] = self.aa_to_rot(init_hp)
                cam_chunks[idx].append((f_ck, data_out))

                # Render dynamic hand mask for Masked DROID-SLAM
                aa_root = self.rot_to_aa(data_out["init_root_orient"])
                aa_hp = self.rot_to_aa(data_out["init_hand_pose"])
                outs = self.run_mano_left(data_out["init_trans"], aa_root, aa_hp, betas=data_out["init_betas"]) if do_flip else self.run_mano(data_out["init_trans"], aa_root, aa_hp, betas=data_out["init_betas"])
                verts = outs["vertices"][0].cpu()
                faces_t = torch.from_numpy(self.faces_left if do_flip else self.faces_right).cuda()
                cam_R = torch.eye(3).unsqueeze(0).cuda()
                cam_T = torch.zeros(1, 3).cuda()
                cameras, lights = renderer.create_camera_from_cv(cam_R, cam_T)
                v_col = torch.tensor([0.0, 0.0, 1.0, 1.0])
                for ii in range(len(f_ck)):
                    _, msk = renderer.render_multiple(verts[[ii]].unsqueeze(0).cuda(), faces_t, v_col.unsqueeze(0).cuda(), cameras, lights)
                    model_masks[int(f_ck[ii])] |= (msk > 0)

        R_c2w_sla, t_c2w_sla = self._run_slam_and_scale(imgfiles, model_masks, calib)
        R_w2c_sla = R_c2w_sla.transpose(-1, -2)
        t_w2c_sla = -torch.einsum("nij,nj->ni", R_w2c_sla, t_c2w_sla)

        pred_trans = torch.zeros((2, N, 3), dtype=torch.float32)
        pred_rot = torch.zeros((2, N, 3), dtype=torch.float32)
        pred_hp = torch.zeros((2, N, 45), dtype=torch.float32)
        pred_betas = torch.zeros((2, N, 10), dtype=torch.float32)
        pred_valid = np.zeros((2, N), dtype=bool)
        side_ever_seen = [False, False]

        for idx in (0, 1):
            for f_ck, data_out in cam_chunks[idx]:
                dw = self.cam2world_convert(R_c2w_sla[f_ck], t_c2w_sla[f_ck], data_out, "right" if idx == 1 else "left")
                pred_trans[[idx], f_ck] = dw["init_trans"]
                pred_rot[[idx], f_ck] = dw["init_root_orient"]
                pred_hp[[idx], f_ck] = dw["init_hand_pose"].flatten(-2)
                pred_betas[[idx], f_ck] = dw["init_betas"]
                pred_valid[idx, f_ck] = True
                side_ever_seen[idx] = True

        # Run HaWoR world-space motion infiller on sides that were seen at least twice and have missing frames
        work_valid = pred_valid.copy()
        for other in (0, 1):
            if not side_ever_seen[other]:
                work_valid[other, :] = True  # Dummy neutral valid mask so 2-hand `filling_preprocess` never crashes on 1-hand videos!

        frame_list = torch.arange(N)
        for idx in (1, 0):
            if not side_ever_seen[idx] or pred_valid[idx].sum() < 2 or pred_valid[idx].all():
                continue
            missing = ~work_valid[idx]
            miss_frames = frame_list[torch.from_numpy(missing)]
            if len(miss_frames) == 0:
                continue
            for f_ck in self.parse_chunks_hand_frame(miss_frames.numpy()):
                start_shift = -1
                while int(f_ck[0]) + start_shift >= 0 and work_valid[:, int(f_ck[0]) + start_shift].sum() != 2:
                    start_shift -= 1
                f_start = max(0, int(f_ck[0]) + start_shift)
                f_end = min(N, f_start + self.horizon)
                seq_v = work_valid[:, f_start:f_end].copy()
                if seq_v[idx].sum() < 2:
                    continue
                f_seq = {
                    "trans": pred_trans[:, f_start:f_end].numpy().copy(),
                    "rot": pred_rot[:, f_start:f_end].numpy().copy(),
                    "hand_pose": pred_hp[:, f_start:f_end].numpy().copy(),
                    "betas": pred_betas[:, f_start:f_end].numpy().copy(),
                    "valid": seq_v,
                }
                try:
                    f_in, tf_canon = self.filling_preprocess(f_seq)
                    src_mask = torch.zeros((self.horizon, self.horizon), device=self.device, dtype=torch.bool)
                    f_in_t = torch.from_numpy(f_in).unsqueeze(0).to(self.device).permute(1, 0, 2).float()
                    T_orig = len(f_in_t)
                    if T_orig < self.horizon:
                        pad_l = self.horizon - T_orig
                        f_in_t = torch.cat([f_in_t, f_in_t[-1:].repeat(pad_l, 1, 1)], dim=0)
                        seq_v_pad = np.concatenate([seq_v, np.ones((2, pad_l), dtype=bool)], axis=1)
                    else:
                        seq_v_pad = seq_v
                    v_both = torch.from_numpy(seq_v_pad).unsqueeze(0).all(dim=1)
                    data_mask = torch.zeros((self.horizon, 1, 1), device=self.device, dtype=f_in_t.dtype)
                    data_mask[v_both.permute(1, 0)] = 1.0
                    atten_mask = torch.ones((1, 1, self.horizon), device=self.device, dtype=torch.bool)
                    atten_mask[v_both.unsqueeze(1)] = False
                    atten_mask = atten_mask.unsqueeze(2).repeat(1, 1, self.horizon, 1)
                    with torch.no_grad():
                        out_ck = self.infiller(f_in_t, src_mask, data_mask, atten_mask)
                    out_ck = out_ck.permute(1, 0, 2).reshape(self.horizon, 2, -1).cpu()[:T_orig]
                    f_out = self.filling_postprocess(out_ck, tf_canon)
                    inv_m = ~seq_v[idx]
                    pred_trans[idx, f_start:f_end][inv_m] = torch.from_numpy(f_out["trans"][idx][inv_m]).float()
                    pred_rot[idx, f_start:f_end][inv_m] = torch.from_numpy(f_out["rot"][idx][inv_m]).float()
                    pred_hp[idx, f_start:f_end][inv_m] = torch.from_numpy(f_out["hand_pose"][idx][inv_m]).float()
                    pred_betas[idx, f_start:f_end][inv_m] = torch.from_numpy(f_out["betas"][idx][inv_m]).float()
                    work_valid[idx, f_start:f_end] = True
                    pred_valid[idx, f_start:f_end] = True
                except Exception as e:
                    print(f"[HaWoR-Infiller] skipped window {f_start}:{f_end} ({type(e).__name__}: {e})", flush=True)

        with torch.no_grad():
            out_l = self.run_mano_left(pred_trans[0:1], pred_rot[0:1], pred_hp[0:1], betas=pred_betas[0:1])
            out_r = self.run_mano(pred_trans[1:2], pred_rot[1:2], pred_hp[1:2], betas=pred_betas[1:2])
        J_world = torch.stack([out_l["joints"][0], out_r["joints"][0]], dim=1).cpu().float()  # [N, 2, 21, 3]
        J_cam = torch.einsum("nij,nskj->nski", R_w2c_sla, J_world) + t_w2c_sla[:, None, None, :]

        T_c2w = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
        T_c2w[:, :3, :3] = R_c2w_sla
        T_c2w[:, :3, 3] = t_c2w_sla

        z_safe = J_cam[..., 2].clamp(min=1e-4)
        u_px = calib[0] * (J_cam[..., 0] / z_safe) + calib[2]
        v_px = calib[1] * (J_cam[..., 1] / z_safe) + calib[3]
        uv_norm = torch.stack([u_px / float(W - 1), v_px / float(H - 1)], dim=-1)

        torch.cuda.synchronize()
        fps = float(N) / max(1e-6, time.perf_counter() - t_start)

        return {
            "T_c2w_pred": T_c2w.numpy(),
            "J_cam_pred": J_cam.numpy(),
            "J_world_pred": J_world.numpy(),
            "uv_pred": uv_norm.numpy(),
            "cam_params_pred": np.array([calib[0], calib[1], calib[2], calib[3], 1.0, 0.0], dtype=np.float32),
            "pred_valid": pred_valid.T,  # [N, 2]
            "has_world_cam": True,
            "fps": np.float32(fps),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hawor-repo", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench"))
    ap.add_argument("--mode", choices=["both", "cal", "blind"], default="both")
    args = ap.parse_args()

    manifest = json.loads((args.bench_root / "manifest/manifest.json").read_text())
    preds_root = args.bench_root / "preds"
    pipe = HaWoRResidentPipeline(args.hawor_repo)

    modes = []
    if args.mode in ("both", "cal"):
        modes.append((True, "hawor_cal"))
    if args.mode in ("both", "blind"):
        modes.append((False, "hawor_blind"))

    for is_cal, tag in modes:
        for ds, seq_list in manifest["long600"].items():
            out_dir = preds_root / tag / "long600" / ds
            out_dir.mkdir(parents=True, exist_ok=True)
            for item in seq_list:
                uid = item["unit_id"]
                out_p = out_dir / f"{uid}.npz"
                if out_p.exists():
                    continue
                idir = Path(item["dir"])
                gt = np.load(idir / "gt.npz", allow_pickle=False)
                nf = int(item["num_frames"])
                imgfiles = [str(idir / "frames" / f"{t:05d}.jpg") for t in range(nf)]
                pred = pipe.infer_sequence(imgfiles, gt["cam_params_gt"], calibrated=is_cal)
                np.savez_compressed(out_p, **pred)
                print(f"[{tag}] long600 {ds}/{uid} cov={pred['pred_valid'].mean()*100:.1f}% fps={float(pred['fps']):.2f}", flush=True)

        for suite, clip_list in manifest["clip32"].items():
            out_dir = preds_root / tag / "clip32" / suite
            out_dir.mkdir(parents=True, exist_ok=True)
            for item in clip_list:
                cid = item["clip_id"]
                out_p = out_dir / f"{cid}.npz"
                if out_p.exists():
                    continue
                idir = Path(item["dir"])
                gt = np.load(idir / "gt.npz", allow_pickle=False)
                nf = int(item["num_frames"])
                imgfiles = [str(idir / "frames" / f"{t:05d}.jpg") for t in range(nf)]
                pred = pipe.infer_sequence(imgfiles, gt["cam_params_gt"], calibrated=is_cal)
                np.savez_compressed(out_p, **pred)
            print(f"[{tag}] clip32 {suite} done", flush=True)


if __name__ == "__main__":
    main()
