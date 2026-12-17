#!/usr/bin/env python3
"""Export 600-frame (20s uncut @ 30 FPS) zero-shot in-the-wild BuildAI Egocentric-10K
4D reconstruction from Soma4D-Final step-3500 EMA (100% blind lens, 0 detector, 0 SLAM).
Uses `red_parts` tile (1, 0) directly from `readme_sample.mp4` (frames 300..899 = 600 uncut frames).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path("/global/scratch/users/ghr/zqy/soma4d_final")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from hand_d4rt.closed_form_ik import differentiable_swing_ik
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, load_soma4d_state_dict
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.mano_layer import _ChumpySafeUnpickler
from hand_d4rt.streaming_fast import TurboPersistentStaticAnchorStream
from export_demo_assets import query_dense_scene_cloud, skin_mano_batch


def extract_buildai_long_tile(
    mp4_path: Path,
    tile_rc: tuple[int, int] = (1, 0),
    start_f: int = 300,
    n_frames: int = 600,
    out_wh: tuple[int, int] = (448, 252),
) -> tuple[np.ndarray, torch.Tensor]:
    """Extract `n_frames` uncut continuous frames from BuildAI 3x3 mosaic, undistort with README example lens
    only for clean 16:9 display (Soma4D STILL runs 100% BLIND with unknown intrinsics!), and return:
      - `rgb_disp_u8 [N, H, W, 3]` (448x252 RGB uint8)
      - `video_256 [N, 3, 256, 256]` float32 in [0, 1]
    """
    TW, TH = 200, 112
    W, H = out_wh
    s = TW / 1920.0
    Kf = np.array([[1030.59 * s, 0, 966.69 * s], [0, 1032.82 * TH / 1080.0, 539.69 * TH / 1080.0], [0, 0, 1]])
    Df = np.array([-0.1166, -0.0236, 0.0694, -0.0463])
    f = Kf[0, 0] * W / TW
    Kn = np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]])
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(Kf, Df, np.eye(3), Kn, (W, H), cv2.CV_32FC1)

    r, c = tile_rc
    cap = cv2.VideoCapture(str(mp4_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    disp_list, vid_list = [], []
    for _ in range(n_frames):
        ok, fr = cap.read()
        if not ok:
            break
        tile = fr[r * TH : (r + 1) * TH, c * TW : (c + 1) * TW]
        undist_bgr = cv2.remap(tile, m1, m2, cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(undist_bgr, cv2.COLOR_BGR2RGB)
        disp_list.append(rgb)
        rgb256 = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        vid_list.append(np.transpose(rgb256.astype(np.float32) / 255.0, (2, 0, 1)))
    cap.release()
    rgb_disp_u8 = np.stack(disp_list, axis=0)
    video_256 = torch.from_numpy(np.stack(vid_list, axis=0))
    return rgb_disp_u8, video_256


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    ckpt_path = REPO / "runs/exp_soma4d_final_stage2_5k/ckpt_latest.pt"
    mp4_path = Path("/global/scratch/users/ghr/zqy/dataset/buildai_sample/readme_sample.mp4")
    out_dir = REPO / "runs/demo_video"
    out_dir.mkdir(parents=True, exist_ok=True)

    faces = {}
    for side, fn in [("left", "MANO_LEFT.pkl"), ("right", "MANO_RIGHT.pkl")]:
        with open(Path(mano_dir) / fn, "rb") as f:
            d = _ChumpySafeUnpickler(f, encoding="latin1").load()
        faces[side] = np.asarray(d["f"], dtype=np.int32)

    cfg = HandD4RTUCPEConfig.final_soma4d(mano_dir=mano_dir, use_grad_ckpt=False)
    model = HandD4RTMaster(cfg, num_anchor_tubelets=6).to(device).eval()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_soma4d_state_dict(model, ck.get("ema", ck["model"]), strict=True)
    step_val = int(ck.get("step", -1))
    print(f"[BuildAI-Long] Loaded step={step_val} EMA in {time.time()-t0:.1f}s", flush=True)

    # Extract 600 uncut frames (20.0 seconds @ 30 FPS) of BuildAI `red_parts` (tile 1,0, frames 300..899)
    rgb_disp_u8, video_256 = extract_buildai_long_tile(mp4_path, tile_rc=(1, 0), start_f=300, n_frames=600)
    T = int(video_256.shape[0])
    aspect = 448.0 / 252.0
    print(f"[BuildAI-Long] Extracted red_parts uncut {T}f ({T/30.0:.1f}s) aspect={aspect:.3f}", flush=True)

    streamer = TurboPersistentStaticAnchorStream.soma4d_final(model, device=device)
    # Warmup CUDA graphs on first 40f so reported streaming FPS is true steady-state
    _ = streamer.run_sequence(video_256[:40], aspect_ratio=aspect, return_extra=False)
    out = streamer.run_sequence(video_256, aspect_ratio=aspect, return_extra=True)
    T = out["num_frames"]
    cam_pos = out["T_w_cam"][:, :3, 3].numpy()
    path_m = float(np.linalg.norm(np.diff(cam_pos, axis=0), axis=-1).sum())
    cp_last = out["cam_hist"][-1].numpy()
    print(
        f"[BuildAI-Long red_parts] T={T}f ({T/30.0:.1f}s) | FPS={out['fps']:.1f} | path={path_m:.2f}m | "
        f"prom={out['promoted_frames']} | s={out['s_metric']:.3f} | "
        f"blind_cam=[fx={cp_last[0]:.1f}, fy={cp_last[1]:.1f}, a={cp_last[4]:.2f}]",
        flush=True,
    )

    # Batched GPU MANO 778-vert skinning for ALL 600 frames
    J_cam = out["mano_xyz_cam"].to(device).float()
    g_R, p_R = differentiable_swing_ik(J_cam.unsqueeze(0), model.mano_rest_op21, gn_iters=3)
    g_R, p_R = g_R[0], p_R[0]
    zeros_b = torch.zeros((T, 10), device=device, dtype=torch.float32)
    Twc = out["T_w_cam"].to(device).float()
    vL_w = (torch.bmm(skin_mano_batch(model.mano.left, g_R[:, 0], p_R[:, 0], zeros_b) + J_cam[:, 0, 0:1, :], Twc[:, :3, :3].transpose(1, 2)) + Twc[:, :3, 3].unsqueeze(1)).cpu().numpy()
    vR_w = (torch.bmm(skin_mano_batch(model.mano.right, g_R[:, 1], p_R[:, 1], zeros_b) + J_cam[:, 1, 0:1, :], Twc[:, :3, :3].transpose(1, 2)) + Twc[:, :3, 3].unsqueeze(1)).cpu().numpy()

    # Build a rich multi-moment static factory workbench point cloud from 3 windows across the 20s take
    pts_all, rgb_all, conf_all = [], [], []
    ar_t = torch.tensor([[aspect]], device=device, dtype=torch.float32)
    for c0 in (60, 280, 480):
        v32 = video_256[c0 : c0 + 32].unsqueeze(0).to(device).float()
        pw, pr, pc = query_dense_scene_cloud(
            model, v32, ar_t, float(out["s_metric"]), out["T_w_cam"][c0 : c0 + 32], [0, 10, 20, 31], grid_n=48, device=str(device)
        )
        pts_all.append(pw); rgb_all.append(pr); conf_all.append(pc)
    pts_w = np.concatenate(pts_all, axis=0)
    rgb_pts = np.concatenate(rgb_all, axis=0)
    conf_pts = np.concatenate(conf_all, axis=0)

    # Save 320x180 crisp 16:9 display RGB frames so npz stays fast (~28 MB for 600 frames!)
    rgb_disp_320 = np.stack([cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA) for fr in rgb_disp_u8[:T]], axis=0)

    npz_p = out_dir / "demo_buildai_red_parts_600f.npz"
    np.savez_compressed(
        npz_p,
        step=np.int32(step_val),
        clip_name="BuildAI_red_parts_600f",
        total_T=np.int32(T),
        fps=np.float32(out["fps"]),
        path_m=np.float32(path_m),
        s_metric=np.float32(out["s_metric"]),
        cam_params_last=cp_last.astype(np.float32),
        promoted_frames=np.asarray(out["promoted_frames"], dtype=np.int32),
        T_w_cam=out["T_w_cam"].numpy().astype(np.float32),
        mano_xyz_world=out["mano_xyz_world"].numpy().astype(np.float32),
        mano_uv=out["mano_uv"].numpy().astype(np.float32),
        hand_prob=out["hand_prob"].numpy().astype(np.float32),
        rgb_u8=rgb_disp_320,
        verts_world_L=vL_w.astype(np.float32),
        verts_world_R=vR_w.astype(np.float32),
        faces_L=faces["left"],
        faces_R=faces["right"],
        scene_pts_w=pts_w.astype(np.float32),
        scene_rgb=rgb_pts.astype(np.float32),
        scene_conf=conf_pts.astype(np.float32),
    )
    meta = {
        "step": step_val,
        "clip": "BuildAI red_parts (600f = 20.0s uncut zero-shot wild factory)",
        "fps": round(float(out["fps"]), 1),
        "path_m": round(path_m, 2),
        "s_metric": round(float(out["s_metric"]), 3),
        "blind_cam": [round(float(x), 2) for x in cp_last],
        "promoted_frames": [int(x) for x in out["promoted_frames"]],
        "npz_mb": round(npz_p.stat().st_size / 1e6, 2),
    }
    (out_dir / "demo_buildai_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[BuildAI-Long] SAVED {npz_p} ({npz_p.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
