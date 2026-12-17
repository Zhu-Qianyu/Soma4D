#!/usr/bin/env python3
"""Export compact real Soma4D-Final (step-3500 EMA) per-frame 4D streaming assets
(RGB frames, 778-vert MANO world meshes, 600f camera trajectories, promoted anchors,
dense metric colored 3D scene cloud, and 18-frame rollover jitter diagnostics) for local HD demo rendering.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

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
from eval_streaming_long_anchor import compute_long_horizon_metrics, load_long_holdout_sequences


@torch.no_grad()
def skin_mano_batch(mano_side, gR: torch.Tensor, pR: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
    N = gR.shape[0]
    dev = gR.device
    full_R = torch.cat([gR.unsqueeze(1), pR], dim=1)
    v_shaped = mano_side.v_template.unsqueeze(0) + torch.einsum("vcd,nd->nvc", mano_side.shapedirs, betas)
    J_rest = torch.einsum("jv,nvc->njc", mano_side.J_regressor, v_shaped)
    eye3 = torch.eye(3, device=dev).view(1, 1, 3, 3)
    pose_feat = (pR - eye3).reshape(N, 135)
    v_posed = v_shaped + (pose_feat @ mano_side.posedirs.T).reshape(N, 778, 3)

    G_world = []
    for i in range(16):
        parent = mano_side.parents[i]
        T_loc = torch.zeros((N, 4, 4), device=dev)
        T_loc[:, :3, :3] = full_R[:, i]
        T_loc[:, 3, 3] = 1.0
        if parent < 0:
            T_loc[:, :3, 3] = J_rest[:, 0]
            G_world.append(T_loc)
        else:
            T_loc[:, :3, 3] = J_rest[:, i] - J_rest[:, parent]
            G_world.append(G_world[parent] @ T_loc)
    G = torch.stack(G_world, dim=1)
    J_rest_h = torch.cat([J_rest, torch.zeros((N, 16, 1), device=dev)], dim=-1)
    G_rel = G.clone()
    G_rel[:, :, :, 3] = G[:, :, :, 3] - (G @ J_rest_h.unsqueeze(-1)).squeeze(-1)
    T_v = torch.einsum("vj,njab->nvab", mano_side.lbs_weights, G_rel)
    v_h = torch.cat([v_posed, torch.ones((N, 778, 1), device=dev)], dim=-1)
    verts = (T_v @ v_h.unsqueeze(-1)).squeeze(-1)[:, :, :3]
    wrist = G[:, 0, :3, 3]
    return verts - wrist.unsqueeze(1)


@torch.no_grad()
def query_dense_scene_cloud(
    model,
    video_32: torch.Tensor,
    aspect: torch.Tensor,
    s_metric: float,
    T_w_cam_32: torch.Tensor,
    frame_indices: list[int],
    grid_n: int = 56,
    device: str = "cuda",
):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        mem = model.d4rt.encode_video(video_32, aspect_ratio=aspect)
    us = torch.linspace(0.05, 0.95, grid_n, device=device)
    vs = torch.linspace(0.05, 0.95, grid_n, device=device)
    gy, gx = torch.meshgrid(vs, us, indexing="ij")
    u_flat = gx.reshape(1, -1)
    v_flat = gy.reshape(1, -1)
    Nq = u_flat.shape[1]

    all_pts_w, all_rgb, all_conf = [], [], []
    for fi in frame_indices:
        t_idx = torch.full((1, Nq), int(fi), device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q_tok = model.d4rt.query_embedder(video_32, u_flat, v_flat, t_idx, t_idx, t_idx)
            dec = model._decode_queries(q_tok, mem, attn_mask=None)
            raw = model.d4rt.heads(dec)
        xyz_cam = raw["xyz_3d"][0].float() * float(s_metric)
        conf = torch.sigmoid(raw["confidence"][0].float())
        vis = torch.sigmoid(raw["visibility"][0].float())
        w = conf * vis
        img = video_32[0, int(fi)].float()
        ix = (u_flat[0] * 255.0).round().long().clamp(0, 255)
        iy = (v_flat[0] * 255.0).round().long().clamp(0, 255)
        rgb = img[:, iy, ix].T
        z = xyz_cam[:, 2]
        ok = (z > 0.18) & (z < 2.2) & (w > 0.40)
        Twc = T_w_cam_32[int(fi)].to(device).float()
        xyz_w = xyz_cam[ok] @ Twc[:3, :3].T + Twc[:3, 3].unsqueeze(0)
        all_pts_w.append(xyz_w.cpu().numpy())
        all_rgb.append(rgb[ok].cpu().numpy())
        all_conf.append(w[ok].cpu().numpy())
    return (
        np.concatenate(all_pts_w, axis=0),
        np.concatenate(all_rgb, axis=0),
        np.concatenate(all_conf, axis=0),
    )


def compute_rollover_diagnostics(out: dict[str, Any], seq: dict[str, Any]) -> dict[str, Any]:
    J_pred = out["mano_xyz_cam"].float().numpy()
    J_gt = seq["J_cam"].float().numpy()[: len(J_pred)]
    hv = seq["hand_valid"].bool().numpy()[: len(J_pred)]
    valid_pair = hv[1:] & hv[:-1]
    d_err = np.linalg.norm((J_pred[1:] - J_pred[:-1]) - (J_gt[1:] - J_gt[:-1]), axis=-1).mean(axis=-1) * 1000.0

    phase_bins: list[list[float]] = [[] for _ in range(18)]
    for t in range(22, len(J_pred)):
        m = valid_pair[t - 1]
        if not m.any():
            continue
        phase_bins[(t - 22) % 18].append(float(d_err[t - 1][m].mean()))
    per_phase = [round(float(np.mean(b)), 2) if b else 0.0 for b in phase_bins]
    intra = [per_phase[i] for i in range(1, 18, 2) if per_phase[i] > 0]
    inter = [per_phase[i] for i in range(2, 18, 2) if per_phase[i] > 0]
    return {
        "switch_mm": per_phase[0],
        "intra_mm": round(float(np.mean(intra)), 2) if intra else 0.0,
        "inter_mm": round(float(np.mean(inter)), 2) if inter else 0.0,
        "per_phase_18": per_phase,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    ckpt_path = REPO / "runs/exp_soma4d_final_stage2_5k/ckpt_latest.pt"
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
    print(f"[ExportDemo] Loaded step={step_val} EMA in {time.time()-t0:.1f}s", flush=True)

    streamer = TurboPersistentStaticAnchorStream.soma4d_final(model, device=device)
    data_root = Path("/global/scratch/users/ghr/zqy/fe2_data")
    summary: dict[str, Any] = {"step": step_val}

    for ds in ("h2o", "arctic"):
        seqs = load_long_holdout_sequences(data_root, ds, max_seqs=2, max_frames=600)
        best_pack = None
        for seq in seqs:
            out = streamer.run_sequence(seq["video"], aspect_ratio=seq["aspect"], return_extra=True)
            m = compute_long_horizon_metrics(out, seq)
            rd = compute_rollover_diagnostics(out, seq)
            print(
                f"[{ds} {seq['unit_id']}] ATE={m['ate_all_mm']:.2f}mm World={m['mano_world_all_mm']:.2f}mm "
                f"FPS={out['fps']:.1f} prom={out['promoted_frames']} | "
                f"jitter(switch/inter/intra)={rd['switch_mm']}/{rd['inter_mm']}/{rd['intra_mm']} mm",
                flush=True,
            )
            if best_pack is None or m["ate_all_mm"] < best_pack[2]["ate_all_mm"]:
                best_pack = (seq, out, m, rd)

        seq, out, m, rd = best_pack
        T = out["num_frames"]
        hp = out["hand_prob"].numpy()
        n_f = min(240, T - 10)
        both_s = np.minimum(hp[:, 0], hp[:, 1])
        best_s0, best_sc = 0, -1.0
        for s0 in range(0, max(1, T - n_f), 10):
            sc = float(both_s[s0 : s0 + n_f].mean())
            if sc > best_sc:
                best_sc = sc
                best_s0 = s0
        s1 = best_s0 + n_f

        # Batched GPU skinning ONLY for the active window [best_s0:s1]
        J_cam = out["mano_xyz_cam"][best_s0:s1].to(device).float()
        g_R, p_R = differentiable_swing_ik(J_cam.unsqueeze(0), model.mano_rest_op21, gn_iters=3)
        g_R, p_R = g_R[0], p_R[0]
        zeros_b = torch.zeros((n_f, 10), device=device, dtype=torch.float32)
        Twc_sub = out["T_w_cam"][best_s0:s1].to(device).float()
        vL_w = (torch.bmm(skin_mano_batch(model.mano.left, g_R[:, 0], p_R[:, 0], zeros_b) + J_cam[:, 0, 0:1, :], Twc_sub[:, :3, :3].transpose(1, 2)) + Twc_sub[:, :3, 3].unsqueeze(1)).cpu().numpy()
        vR_w = (torch.bmm(skin_mano_batch(model.mano.right, g_R[:, 1], p_R[:, 1], zeros_b) + J_cam[:, 1, 0:1, :], Twc_sub[:, :3, :3].transpose(1, 2)) + Twc_sub[:, :3, 3].unsqueeze(1)).cpu().numpy()

        mid_t = best_s0 + n_f // 2
        c0 = max(0, min(T - 32, mid_t - 16))
        v32 = seq["video"][c0 : c0 + 32].unsqueeze(0).to(device).float()
        ar_t = torch.tensor([[float(seq["aspect"])]], device=device, dtype=torch.float32)
        pts_w, rgb_pts, conf_pts = query_dense_scene_cloud(
            model, v32, ar_t, float(out["s_metric"]), out["T_w_cam"][c0 : c0 + 32], [0, 8, 16, 24, 31], grid_n=56, device=str(device)
        )

        vid_sub = seq["video"][best_s0:s1].cpu().numpy()
        if vid_sub.max() <= 1.5:
            vid_sub = (vid_sub * 255.0).clip(0, 255).astype(np.uint8)
        else:
            vid_sub = vid_sub.clip(0, 255).astype(np.uint8)
        rgb_u8 = np.transpose(vid_sub, (0, 2, 3, 1))

        npz_p = out_dir / f"demo_{ds}.npz"
        np.savez_compressed(
            npz_p,
            step=np.int32(step_val),
            unit_id=str(seq["unit_id"]),
            total_T=np.int32(T),
            start_f=np.int32(best_s0),
            n_frames=np.int32(n_f),
            fps=np.float32(out["fps"]),
            ate_mm=np.float32(m["ate_all_mm"]),
            world_hand_mm=np.float32(m["mano_world_all_mm"]),
            promoted_frames=np.asarray(out["promoted_frames"], dtype=np.int32),
            T_w_cam=out["T_w_cam"].numpy().astype(np.float32),
            mano_xyz_world_sub=out["mano_xyz_world"][best_s0:s1].numpy().astype(np.float32),
            mano_uv_sub=out["mano_uv"][best_s0:s1].numpy().astype(np.float32),
            hand_prob_sub=hp[best_s0:s1].astype(np.float32),
            rgb_u8_sub=rgb_u8,
            verts_world_L_sub=vL_w.astype(np.float32),
            verts_world_R_sub=vR_w.astype(np.float32),
            faces_L=faces["left"],
            faces_R=faces["right"],
            scene_pts_w=pts_w.astype(np.float32),
            scene_rgb=rgb_pts.astype(np.float32),
            scene_conf=conf_pts.astype(np.float32),
        )
        summary[ds] = {
            "unit_id": seq["unit_id"],
            "start_f": int(best_s0),
            "n_frames": int(n_f),
            "ate_mm": round(float(m["ate_all_mm"]), 2),
            "world_hand_mm": round(float(m["mano_world_all_mm"]), 2),
            "fps": round(float(out["fps"]), 1),
            "promoted_frames": [int(x) for x in out["promoted_frames"]],
            "jitter": rd,
            "npz_mb": round(npz_p.stat().st_size / 1e6, 2),
        }
        print(f"Saved {npz_p} ({npz_p.stat().st_size/1e6:.2f} MB)", flush=True)

    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[ExportDemo] ALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
