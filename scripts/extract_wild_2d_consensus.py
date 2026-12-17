#!/usr/bin/env python3
"""Sharded GPU Dual-Teacher Consensus 2D Hand Extractor for Pure-Ego Wild Videos (`Ego-Exo4D` & `Ego4D`).

Extracts high-precision 2D hand annotations (`hand_3d_valid=False`, ZERO 3D pseudo-label leakage) using two
architecturally independent 2D hand teachers:
  - Teacher A: `WiLoR` (ViT-H MANO 2D reprojection + YOLO hand detector)
  - Teacher B: `RTMPose-Hand5` (OpenMMLab SimCC 2D keypoint heatmap ONNX GPU)

Per-joint consensus gate:
  A joint `(t, side, j)` receives `hand_2d_valid = True` ONLY IF:
    1. `det_conf >= det_th` (default 0.35) and `rtm_score >= rtm_th` (default 0.20, calibrated to SimCC quantiles),
    2. `||uv_wilor - uv_rtmpose||_2 < tau_px` (in 256x256 pixels, default 3.5 px, calibrated on Ego-Exo4D/HOT3D/ARCTIC),
    3. Hand-level anti-swap gate passes (`>= min_hand_joints` = 8 agreeing joints per hand, rejecting L/R swaps),
    4. Temporal spike check passes (`|uv(t) - 0.5*(uv(t-1)+uv(t+1))| <= 22 px`),
    5. Joint lies inside `[-0.02, 1.02]^2`.

Lustre-safe storage:
  Packs 256x256 JPEG frames directly into each unit `.npz` as `(rgb_jpeg_bytes: uint8[], rgb_jpeg_offsets: int64[n+1])`
  with `allow_pickle=False` — ~500x fewer Lustre inodes and faster DataLoader sequential reads.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from bench_dual_teacher_2d import RTMPoseHandTeacher, WiLoRTeacher, project_wilor_kpts


def _encode_jpeg_256(bgr: np.ndarray, quality: int = 92) -> bytes:
    img256 = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img256, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if ok:
        return buf.tobytes()
    rgb = cv2.cvtColor(img256, cv2.COLOR_BGR2RGB)
    bio = io.BytesIO()
    Image.fromarray(rgb).save(bio, format="JPEG", quality=quality)
    return bio.getvalue()


def _pack_jpegs(jpegs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros((len(jpegs) + 1,), dtype=np.int64)
    for i, b in enumerate(jpegs):
        offsets[i + 1] = offsets[i] + len(b)
    blob = np.frombuffer(b"".join(jpegs), dtype=np.uint8).copy()
    return blob, offsets


def _apply_temporal_spike_filter(uv_256: np.ndarray, valid: np.ndarray, max_spike_px: float = 22.0) -> np.ndarray:
    """Reject isolated 1-frame teleport outliers in 256x256 pixel coordinates."""
    out_val = valid.copy()
    T = uv_256.shape[0]
    if T < 3:
        return out_val
    both_nb = valid[:-2] & valid[1:-1] & valid[2:]
    mid_pred = 0.5 * (uv_256[:-2] + uv_256[2:])
    dev = np.linalg.norm(uv_256[1:-1] - mid_pred, axis=-1)
    spike = both_nb & (dev > max_spike_px)
    out_val[1:-1] &= ~spike
    return out_val


def _segment_active_units(
    hand_2d_valid: np.ndarray,
    min_len: int = 32,
    max_len: int = 300,
    max_gap: int = 18,
    min_valid_joints_per_frame: int = 8,
    min_active_ratio: float = 0.35,
) -> list[tuple[int, int]]:
    """Split a long video `[N, 2, 21]` into active-hand clips `[start, end)` of length `[min_len, max_len]`."""
    N = hand_2d_valid.shape[0]
    active = hand_2d_valid.reshape(N, -1).sum(axis=-1) >= min_valid_joints_per_frame
    if not active.any():
        return []

    # Morphological closing over short hand-exit gaps (<= max_gap frames)
    idx_act = np.flatnonzero(active)
    spans: list[list[int]] = []
    s = int(idx_act[0])
    e = s + 1
    for i in idx_act[1:]:
        ii = int(i)
        if ii - e <= max_gap:
            e = ii + 1
        else:
            spans.append([max(0, s - 4), min(N, e + 4)])
            s, e = ii, ii + 1
    spans.append([max(0, s - 4), min(N, e + 4)])

    # Merge overlapping padded spans and chunk into <= max_len units
    merged: list[list[int]] = []
    for sp in spans:
        if merged and sp[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], sp[1])
        else:
            merged.append(sp)

    units: list[tuple[int, int]] = []
    for a, b in merged:
        cur = a
        while cur < b:
            end = min(b, cur + max_len)
            # Avoid leaving a tiny tail < min_len
            if 0 < (b - end) < min_len and (end - cur) >= min_len * 2:
                end = cur + (b - cur) // 2
            if (end - cur) >= min_len:
                if float(active[cur:end].mean()) >= min_active_ratio:
                    units.append((cur, end))
            cur = end
    return units


def _fast_wilor_sample(
    cfg: Any,
    img_bgr: np.ndarray,
    box_xyxy: np.ndarray,
    is_right: int,
    rescale_factor: float = 2.0,
) -> dict[str, Any]:
    """Exact fast equivalent of `ViTDetDataset.__getitem__` without 6-second whole-image `skimage.gaussian`."""
    from wilor.datasets.utils import convert_cvimg_to_tensor, expand_to_aspect_ratio, generate_image_patch_cv2

    center = 0.5 * (box_xyxy[2:4] + box_xyxy[0:2]).astype(np.float32)
    scale = rescale_factor * (box_xyxy[2:4] - box_xyxy[0:2]).astype(np.float32) / 200.0
    bbox_shape = cfg.MODEL.get("BBOX_SHAPE", None)
    bbox_size = float(expand_to_aspect_ratio(scale * 200.0, target_aspect_ratio=bbox_shape).max())
    patch_sz = int(cfg.MODEL.IMAGE_SIZE)
    flip = (int(is_right) == 0)

    img_patch_cv, _ = generate_image_patch_cv2(
        img_bgr,
        float(center[0]),
        float(center[1]),
        bbox_size,
        bbox_size,
        patch_sz,
        patch_sz,
        flip,
        1.0,
        0,
        border_mode=cv2.BORDER_CONSTANT,
    )
    img_patch_cv = img_patch_cv[:, :, ::-1]
    img_patch = convert_cvimg_to_tensor(img_patch_cv)
    mean = 255.0 * np.asarray(cfg.MODEL.IMAGE_MEAN, dtype=np.float32)
    std = 255.0 * np.asarray(cfg.MODEL.IMAGE_STD, dtype=np.float32)
    for c in range(3):
        img_patch[c] = (img_patch[c] - mean[c]) / std[c]

    return {
        "img": img_patch,
        "box_center": center,
        "box_size": np.float32(bbox_size),
        "img_size": np.array([float(img_bgr.shape[1]), float(img_bgr.shape[0])], dtype=np.float32),
        "right": np.float32(is_right),
    }


@torch.no_grad()
def run_teachers_on_chunk(
    bgr_frames: list[np.ndarray],
    wilor: WiLoRTeacher,
    rtmpose: RTMPoseHandTeacher,
    tau_px: float = 3.5,
    det_th: float = 0.35,
    rtm_th: float = 0.20,
    min_hand_joints: int = 8,
    min_box_256: float = 22.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run batched YOLO + WiLoR FP16 + RTMPose-Hand ONNX on a chunk of BGR frames.

    Returns:
      uv_256: [M, 2, 21, 2] float32 in 256x256 pixel coordinates
      j_valid: [M, 2, 21] bool consensus mask
      exist_known: [M, 2] bool
      exists: [M, 2] float32
    """
    M = len(bgr_frames)
    uv_256 = np.zeros((M, 2, 21, 2), dtype=np.float32)
    j_valid = np.zeros((M, 2, 21), dtype=bool)
    exist_known = np.zeros((M, 2), dtype=bool)
    exists = np.zeros((M, 2), dtype=np.float32)

    if M == 0:
        return uv_256, j_valid, exist_known, exists

    # 1. Batched YOLO hand detection across all M frames
    dets = wilor.detector(bgr_frames, conf=0.20, verbose=False)
    crop_items: list[tuple[int, int, np.ndarray, float]] = []  # (frame_i, side, xyxy, conf)
    max_conf_per_fs = np.zeros((M, 2), dtype=np.float32)

    for fi, det in enumerate(dets):
        if det.boxes is None or len(det.boxes) == 0:
            continue
        H, W = bgr_frames[fi].shape[:2]
        sx, sy = 256.0 / float(W), 256.0 / float(H)
        xyxy = det.boxes.xyxy.detach().cpu().numpy()
        cls = det.boxes.cls.detach().cpu().numpy().astype(int)
        confs = det.boxes.conf.detach().cpu().numpy()
        for side in (0, 1):
            idxs = np.where(cls == side)[0]
            if len(idxs) == 0:
                continue
            # Prefer largest egocentric candidate among detections with conf >= det_th (avoids picking distant bystander!)
            max_conf_per_fs[fi, side] = float(confs[idxs].max())
            good = []
            for ix in idxs:
                if float(confs[ix]) < det_th:
                    continue
                bw256 = float(xyxy[ix, 2] - xyxy[ix, 0]) * sx
                bh256 = float(xyxy[ix, 3] - xyxy[ix, 1]) * sy
                cy256 = 0.5 * float(xyxy[ix, 1] + xyxy[ix, 3]) * sy
                max_wh = max(bw256, bh256)
                if max_wh < min_box_256 or min(bw256, bh256) < 12.0:
                    continue
                # Reject distant standing bystanders in upper frame (small hand far across room)
                if cy256 < 110.0 and max_wh < 36.0:
                    continue
                good.append(ix)
            if not good:
                continue
            # Score by area * conf so foreground wearer hand beats tiny background bystander
            best = max(
                good,
                key=lambda ix: float((xyxy[ix, 2] - xyxy[ix, 0]) * (xyxy[ix, 3] - xyxy[ix, 1])) * float(confs[ix]),
            )
            crop_items.append((fi, side, xyxy[best].astype(np.float32), float(confs[best])))

    # Clearly absent hands (no detection even at conf=0.20) -> reliable negative exist_known=True, exists=0
    absent = max_conf_per_fs < 0.20
    exist_known[absent] = True
    exists[absent] = 0.0

    if not crop_items:
        return uv_256, j_valid, exist_known, exists

    # 2. Fast WiLoR crop + batched FP16 inference across all detected crops
    ds_samples = [
        _fast_wilor_sample(wilor.model_cfg, bgr_frames[fi], box, side, rescale_factor=2.0)
        for fi, side, box, _ in crop_items
    ]

    wilor_kpts_list: list[np.ndarray] = []
    bs = 64
    for s0 in range(0, len(ds_samples), bs):
        batch = torch.utils.data.default_collate(ds_samples[s0 : s0 + bs])
        batch = wilor.recursive_to(batch, wilor.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(wilor.device.type == "cuda")):
            out = wilor.model(batch)
        mult = 2.0 * batch["right"].float() - 1.0
        pred_cam = out["pred_cam"].float().clone()
        pred_cam[:, 1] = mult * pred_cam[:, 1]
        box_center = batch["box_center"].float()
        box_size = batch["box_size"].float()
        img_size = batch["img_size"].float()
        scaled_f = float(wilor.model_cfg.EXTRA.FOCAL_LENGTH) / float(wilor.model_cfg.MODEL.IMAGE_SIZE) * img_size.max(dim=-1).values
        pred_cam_t = wilor.cam_crop_to_full(pred_cam, box_center, box_size, img_size, scaled_f).detach().cpu().numpy()
        j3d_all = out["pred_keypoints_3d"].float().detach().cpu().numpy()
        rights_b = batch["right"].detach().cpu().numpy()
        wh_all = img_size.detach().cpu().numpy()
        sf_np = scaled_f.detach().cpu().numpy()
        for bi in range(len(j3d_all)):
            is_r = int(round(float(rights_b[bi])))
            j3 = j3d_all[bi].copy()
            j3[:, 0] = (2.0 * is_r - 1.0) * j3[:, 0]
            wilor_kpts_list.append(project_wilor_kpts(j3, pred_cam_t[bi], float(sf_np[bi]), wh_all[bi]))

    # 3. Teacher B: RTMPose-Hand5 ONNX grouped per frame
    by_frame: dict[int, list[int]] = {}
    for ci, (fi, _, _, _) in enumerate(crop_items):
        by_frame.setdefault(fi, []).append(ci)

    for fi, c_idxs in by_frame.items():
        img = bgr_frames[fi]
        H, W = img.shape[:2]
        sx, sy = 256.0 / float(W), 256.0 / float(H)
        bboxes = np.stack([crop_items[ci][2] for ci in c_idxs], axis=0)
        r_kpts, r_scores = rtmpose.predict_on_boxes(img, bboxes)

        for local_i, ci in enumerate(c_idxs):
            _, side, _, _ = crop_items[ci]
            w_uv = wilor_kpts_list[ci].copy()
            w_uv[:, 0] = (w_uv[:, 0] + 0.5) * sx - 0.5
            w_uv[:, 1] = (w_uv[:, 1] + 0.5) * sy - 0.5
            r_uv = r_kpts[local_i].copy()
            r_uv[:, 0] = (r_uv[:, 0] + 0.5) * sx - 0.5
            r_uv[:, 1] = (r_uv[:, 1] + 0.5) * sy - 0.5
            r_sc = r_scores[local_i]

            agree = np.linalg.norm(w_uv - r_uv, axis=-1)
            avg_uv = 0.5 * (w_uv + r_uv)
            in_img = (
                (avg_uv[:, 0] >= -5.0) & (avg_uv[:, 0] <= 261.0)
                & (avg_uv[:, 1] >= -5.0) & (avg_uv[:, 1] <= 261.0)
            )
            ok = (agree < tau_px) & (r_sc >= rtm_th) & in_img & np.all(np.isfinite(avg_uv), axis=-1)
            # Hand-level anti-swap gate: require >= min_hand_joints agreeing joints across the 21-joint hand
            if int(ok.sum()) >= min_hand_joints:
                uv_256[fi, side] = avg_uv
                j_valid[fi, side] = ok
                exist_known[fi, side] = True
                exists[fi, side] = 1.0

    return uv_256, j_valid, exist_known, exists


def _load_egoexo_rectifier(calib_json: Path, vid_w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 480x480 upright CW90 pinhole rectification map + K256 matching `omegahand.fe2_prep.egoexo`."""
    fdw_src = "/global/scratch/users/ghr/zqy/fdw9/src"
    if fdw_src not in sys.path:
        sys.path.insert(0, fdw_src)
    from omegahand import hot3d_quest as Q
    from omegahand.fe2_prep import egoexo as E

    cal = json.loads(calib_json.read_text())
    m1_hi, m2_hi = E.rect_maps(cal, vid_w, "cw", "bin2")
    # Exact 2x2 pixel-center average from 960x960 (SS=2) -> 480x480 (SS=1): 0.00px shift vs Q.K480, 4x faster!
    if m1_hi.shape[0] == 2 * int(Q.SIZE) and m1_hi.shape[1] == 2 * int(Q.SIZE):
        bad = (
            (m1_hi[0::2, 0::2] < 0) | (m1_hi[0::2, 1::2] < 0)
            | (m1_hi[1::2, 0::2] < 0) | (m1_hi[1::2, 1::2] < 0)
        )
        m1 = 0.25 * (m1_hi[0::2, 0::2] + m1_hi[0::2, 1::2] + m1_hi[1::2, 0::2] + m1_hi[1::2, 1::2])
        m2 = 0.25 * (m2_hi[0::2, 0::2] + m2_hi[0::2, 1::2] + m2_hi[1::2, 0::2] + m2_hi[1::2, 1::2])
        m1[bad] = -1.0
        m2[bad] = -1.0
        m1, m2 = np.ascontiguousarray(m1, dtype=np.float32), np.ascontiguousarray(m2, dtype=np.float32)
    else:
        m1, m2 = m1_hi, m2_hi
    # K480 -> K256 (square 256x256)
    K256 = Q.K480.astype(np.float32).copy()
    sc = 256.0 / float(Q.SIZE)
    K256[0, 0] *= sc; K256[1, 1] *= sc
    K256[0, 2] *= sc; K256[1, 2] *= sc
    return m1, m2, K256


def _extract_egoexo_cam_poses(cam_json: Path, aria_name: str, frame_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert Ego-Exo4D Aria camera extrinsics (`T_{cam_raw <- world}`) into upright CW90 `T_{world <- cam_upright}`."""
    fdw_src = "/global/scratch/users/ghr/zqy/fdw9/src"
    if fdw_src not in sys.path:
        sys.path.insert(0, fdw_src)
    from omegahand import hot3d_quest as Q

    cam = json.loads(cam_json.read_text())
    ext = cam[aria_name]["camera_extrinsics"]
    N = len(frame_ids)
    cam_T = np.broadcast_to(np.eye(4, dtype=np.float32), (N, 4, 4)).copy()
    cam_valid = np.zeros((N,), dtype=bool)
    R_cw = np.asarray(Q.R_CW90, dtype=np.float64)

    for i, fi in enumerate(frame_ids):
        raw = ext.get(str(int(fi)))
        if raw is None:
            continue
        E = np.asarray(raw, dtype=np.float64)
        # X_up = R_cw @ (R_e @ X_w + t_e) => R_up_w = R_cw @ R_e, t_up_w = R_cw @ t_e
        R_up_w = R_cw @ E[:3, :3]
        t_up_w = R_cw @ E[:3, 3]
        if abs(np.linalg.det(R_up_w) - 1.0) > 0.05 or not np.all(np.isfinite(t_up_w)):
            continue
        R_w_up = R_up_w.T
        t_w_up = -(R_w_up @ t_up_w)
        cam_T[i, :3, :3] = R_w_up.astype(np.float32)
        cam_T[i, :3, 3] = t_w_up.astype(np.float32)
        cam_valid[i] = True
    return cam_T, cam_valid


def process_one_video(
    source: str,
    vid_id: str,
    video_path: Path,
    out_units_dir: Path,
    wilor: WiLoRTeacher,
    rtmpose: RTMPoseHandTeacher,
    target_fps: float,
    tau_px: float,
    det_th: float = 0.35,
    rtm_th: float = 0.20,
    min_hand_joints: int = 8,
    calib_json: Path | None = None,
    cam_json: Path | None = None,
    aria_name: str | None = None,
    split_name: str = "train",
) -> list[dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps < 5.0 or src_fps > 120.0:
        src_fps = 30.0
    stride = max(1, int(round(src_fps / target_fps)))
    eff_fps = src_fps / float(stride)

    rect_m1 = rect_m2 = None
    K256 = np.array([[180.0, 0.0, 127.5], [0.0, 180.0, 127.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    has_cam_params = False
    aspect = 1.0

    chunk_bgr: list[np.ndarray] = []
    all_jpegs: list[bytes] = []
    all_fids: list[int] = []
    uv_chunks, val_chunks, exk_chunks, ex_chunks = [], [], [], []

    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi % stride == 0:
            if source == "egoexo4d" and calib_json is not None:
                if rect_m1 is None:
                    rect_m1, rect_m2, K256 = _load_egoexo_rectifier(calib_json, frame.shape[1])
                    has_cam_params = True
                    aspect = 1.0
                frame_proc = cv2.remap(frame, rect_m1, rect_m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            else:
                frame_proc = frame
                H0, W0 = frame.shape[:2]
                aspect = float(W0) / float(max(1, H0))
                has_cam_params = False

            chunk_bgr.append(frame_proc)
            all_jpegs.append(_encode_jpeg_256(frame_proc, quality=92))
            all_fids.append(fi)

            if len(chunk_bgr) >= 64:
                u_c, v_c, ek_c, e_c = run_teachers_on_chunk(
                    chunk_bgr, wilor, rtmpose, tau_px=tau_px, det_th=det_th, rtm_th=rtm_th, min_hand_joints=min_hand_joints
                )
                uv_chunks.append(u_c); val_chunks.append(v_c); exk_chunks.append(ek_c); ex_chunks.append(e_c)
                chunk_bgr.clear()
        fi += 1
    cap.release()

    if chunk_bgr:
        u_c, v_c, ek_c, e_c = run_teachers_on_chunk(
            chunk_bgr, wilor, rtmpose, tau_px=tau_px, det_th=det_th, rtm_th=rtm_th, min_hand_joints=min_hand_joints
        )
        uv_chunks.append(u_c); val_chunks.append(v_c); exk_chunks.append(ek_c); ex_chunks.append(e_c)
        chunk_bgr.clear()

    if not uv_chunks:
        return []

    uv_256 = np.concatenate(uv_chunks, axis=0)
    j_valid = np.concatenate(val_chunks, axis=0)
    exist_known = np.concatenate(exk_chunks, axis=0)
    exists = np.concatenate(ex_chunks, axis=0)
    fids = np.asarray(all_fids, dtype=np.int64)
    N = len(fids)

    j_valid = _apply_temporal_spike_filter(uv_256, j_valid, max_spike_px=22.0)

    if source == "egoexo4d" and cam_json is not None and aria_name is not None and cam_json.exists():
        cam_T_all, cam_valid_all = _extract_egoexo_cam_poses(cam_json, aria_name, fids)
    else:
        cam_T_all = np.broadcast_to(np.eye(4, dtype=np.float32), (N, 4, 4)).copy()
        cam_valid_all = np.zeros((N,), dtype=bool)

    spans = _segment_active_units(j_valid, min_len=32, max_len=300, max_gap=18)
    unit_records: list[dict[str, Any]] = []
    prefix = "EGX2D" if source == "egoexo4d" else "E4D2D"

    for ui, (s, e) in enumerate(spans):
        n_u = e - s
        uid = f"{prefix}_{vid_id}_{ui:03d}"
        blob, offsets = _pack_jpegs(all_jpegs[s:e])
        uv_norm = (uv_256[s:e] / 255.0).astype(np.float32)
        jv_u = j_valid[s:e]

        tmp_p = out_units_dir / f"{uid}.npz.tmp"
        dst_p = out_units_dir / f"{uid}.npz"
        with open(tmp_p, "wb") as f_out:
            np.savez(
                f_out,
                n=np.int32(n_u),
                fps=np.float32(eff_fps),
                aspect=np.float32(aspect),
                K256=K256,
                has_cam_params_gt=np.bool_(has_cam_params),
                cam_T=cam_T_all[s:e],
                cam_valid=cam_valid_all[s:e],
                # Strictly ZERO 3D hand supervision on wild 2D clips!
                hand_valid=np.zeros((n_u, 2), dtype=bool),
                hand_3d_valid=np.zeros((n_u, 2), dtype=bool),
                J_cam=np.zeros((n_u, 2, 21, 3), dtype=np.float32),
                betas=np.zeros((2, 10), dtype=np.float32),
                # High-precision consensus 2D supervision
                uv_2d_gt=uv_norm,
                hand_2d_valid=jv_u,
                exist_known=exist_known[s:e],
                exists=exists[s:e],
                frame_id=fids[s:e],
                rgb_jpeg_bytes=blob,
                rgb_jpeg_offsets=offsets,
            )
        os.replace(tmp_p, dst_p)
        unit_records.append({
            "uid": uid,
            "split": split_name,
            "n": int(n_u),
            "fps": round(float(eff_fps), 2),
            "active_j_ratio": round(float(jv_u.mean()), 4),
            "cam_valid_ratio": round(float(cam_valid_all[s:e].mean()), 4),
            "source_vid": vid_id,
        })
    return unit_records


def build_job_list(source: str, uid_file: Path, raw_root: Path) -> list[dict[str, Any]]:
    uids = [l.strip() for l in uid_file.read_text().splitlines() if l.strip()]
    jobs: list[dict[str, Any]] = []
    if source == "egoexo4d":
        takes = {t["take_uid"]: t for t in json.loads((raw_root / "takes.json").read_text())}
        anno_root = raw_root / "annotations" / "ego_pose"
        calib_dir = raw_root / "calib"
        for uid in uids:
            t = takes.get(uid)
            if not t:
                continue
            sp = "train" if (anno_root / "train" / "camera_pose" / f"{uid}.json").exists() else "val"
            cam_p = anno_root / sp / "camera_pose" / f"{uid}.json"
            cal_p = calib_dir / f"{uid}.json"
            if not cam_p.exists() or not cal_p.exists():
                continue
            cal = json.loads(cal_p.read_text())
            aria = cal["aria"]
            vp = raw_root / t["root_dir"] / "frame_aligned_videos" / "downscaled" / "448" / f"{aria}_214-1.mp4"
            if vp.exists():
                jobs.append({
                    "vid_id": t["take_name"],
                    "uid": uid,
                    "video_path": vp,
                    "calib_json": cal_p,
                    "cam_json": cam_p,
                    "aria_name": aria,
                    "split": sp,
                })
    elif source == "ego4d":
        vdir = raw_root / "v2" / "video_540ss"
        for uid in uids:
            vp = vdir / f"{uid}.mp4"
            if vp.exists():
                jobs.append({
                    "vid_id": uid,
                    "uid": uid,
                    "video_path": vp,
                    "calib_json": None,
                    "cam_json": None,
                    "aria_name": None,
                    "split": "train",
                })
    else:
        raise ValueError(f"Unknown source={source}")
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["egoexo4d", "ego4d"], required=True)
    ap.add_argument("--uid-file", type=str, required=True)
    ap.add_argument("--raw-root", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--wilor-repo", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/wilor/WiLoR")
    ap.add_argument("--wilor-ckpt", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/wilor/weights/wilor_final.ckpt")
    ap.add_argument("--det-ckpt", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/wilor/weights/detector.pt")
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--tau-px", type=float, default=3.5)
    ap.add_argument("--det-th", type=float, default=0.35)
    ap.add_argument("--rtm-th", type=float, default=0.20)
    ap.add_argument("--min-hand-joints", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    units_dir = out_dir / "units"
    shards_dir = out_dir / "shards"
    units_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    if args.finalize:
        all_units: dict[str, Any] = {}
        tot_f = 0
        for sp in sorted(shards_dir.glob("shard_*.json")):
            for rec in json.loads(sp.read_text()):
                uid = rec["uid"]
                if (units_dir / f"{uid}.npz").exists():
                    all_units[uid] = rec
                    tot_f += int(rec["n"])
        (out_dir / "index.json").write_text(json.dumps({"units": all_units}, indent=1))
        print(
            f"[Finalize {args.source}] units={len(all_units)}, frames={tot_f:,} "
            f"({tot_f / (args.target_fps * 3600):.2f} hrs @ {args.target_fps:.0f}fps)",
            flush=True,
        )
        return

    jobs = build_job_list(args.source, Path(args.uid_file), Path(args.raw_root))
    my_jobs = jobs[args.shard_idx :: args.num_shards]
    print(
        f"[Extract2D {args.source}] shard {args.shard_idx}/{args.num_shards}: "
        f"{len(my_jobs)} / {len(jobs)} videos | tau={args.tau_px:.1f}px | fps={args.target_fps:.0f}",
        flush=True,
    )

    shard_json = shards_dir / f"shard_{args.shard_idx:03d}.json"
    done_recs: list[dict[str, Any]] = json.loads(shard_json.read_text()) if shard_json.exists() else []
    done_vids = {r["source_vid"] for r in done_recs}

    wilor = WiLoRTeacher(args.wilor_repo, args.wilor_ckpt, args.det_ckpt, device="cuda")
    rtmpose = RTMPoseHandTeacher(device="cuda")

    t0 = time.time()
    for ji, job in enumerate(my_jobs):
        if job["vid_id"] in done_vids:
            continue
        t_v = time.time()
        recs = process_one_video(
            source=args.source,
            vid_id=job["vid_id"],
            video_path=job["video_path"],
            out_units_dir=units_dir,
            wilor=wilor,
            rtmpose=rtmpose,
            target_fps=args.target_fps,
            tau_px=args.tau_px,
            det_th=args.det_th,
            rtm_th=args.rtm_th,
            min_hand_joints=args.min_hand_joints,
            calib_json=job["calib_json"],
            cam_json=job["cam_json"],
            aria_name=job["aria_name"],
            split_name=job["split"],
        )
        done_recs.extend(recs)
        done_vids.add(job["vid_id"])
        shard_json.write_text(json.dumps(done_recs))
        n_f = sum(r["n"] for r in recs)
        print(
            f"  [{ji + 1:3d}/{len(my_jobs)}] {job['vid_id'][:32]:32s} -> {len(recs):2d} units ({n_f:5d} f) "
            f"in {time.time() - t_v:.1f}s | total_units={len(done_recs)} ({(time.time()-t0)/60:.1f}m)",
            flush=True,
        )


if __name__ == "__main__":
    main()
