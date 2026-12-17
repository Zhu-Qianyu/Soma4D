#!/usr/bin/env python3
"""Export real Soma4D-Final 3D reconstructions (RGB frames, 778-vert MANO meshes,
metric colored 3D scene point clouds, 600f world camera trajectories, and promoted
anchor keyframes) from holdout HOT3D, H2O, and ARCTIC sequences for Figure 2 & Hero Renders.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
import numpy as np
import torch

REPO = Path("/global/scratch/users/ghr/zqy/soma4d_final")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from hand_d4rt.hand_d4rt_master import HandD4RTMaster, load_soma4d_state_dict
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_fast import TurboPersistentStaticAnchorStream
from hand_d4rt.closed_form_ik import differentiable_swing_ik
from hand_d4rt.mano_layer import _ChumpySafeUnpickler
from eval_streaming_long_anchor import load_long_holdout_sequences, compute_long_horizon_metrics


def skin_full_mano_verts(mano_side, gR: torch.Tensor, pR: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
    gR = gR.float().unsqueeze(0)
    pR = pR.float().unsqueeze(0)
    b = betas.float().unsqueeze(0)
    full_R = torch.cat([gR.unsqueeze(1), pR], dim=1)  # [1, 16, 3, 3]
    v_shaped = mano_side.v_template.unsqueeze(0) + torch.einsum("vcd,nd->nvc", mano_side.shapedirs, b)
    J_rest = torch.einsum("jv,nvc->njc", mano_side.J_regressor, v_shaped)
    eye3 = torch.eye(3, device=gR.device).view(1, 1, 3, 3)
    pose_feat = (pR - eye3).reshape(1, 135)
    v_posed = v_shaped + (pose_feat @ mano_side.posedirs.T).reshape(1, 778, 3)
    G_world = []
    for i in range(16):
        parent = mano_side.parents[i]
        T_loc = torch.zeros((1, 4, 4), device=gR.device)
        T_loc[:, :3, :3] = full_R[:, i]
        T_loc[:, 3, 3] = 1.0
        if parent < 0:
            T_loc[:, :3, 3] = J_rest[:, 0]
            G_world.append(T_loc)
        else:
            T_loc[:, :3, 3] = J_rest[:, i] - J_rest[:, parent]
            G_world.append(G_world[parent] @ T_loc)
    G = torch.stack(G_world, dim=1)
    J_rest_h = torch.cat([J_rest, torch.zeros((1, 16, 1), device=gR.device)], dim=-1)
    G_rel = G.clone()
    G_rel[:, :, :, 3] = G[:, :, :, 3] - (G @ J_rest_h.unsqueeze(-1)).squeeze(-1)
    T_v = torch.einsum("vj,njab->nvab", mano_side.lbs_weights, G_rel)
    v_h = torch.cat([v_posed, torch.ones((1, 778, 1), device=gR.device)], dim=-1)
    verts = (T_v @ v_h.unsqueeze(-1)).squeeze(-1)[0, :, :3]
    wrist = G[0, 0, :3, 3]
    return verts - wrist.unsqueeze(0)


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
        xyz_c = xyz_cam[ok]
        rgb_c = rgb[ok]
        w_c = w[ok]
        Twc = T_w_cam_32[int(fi)].to(device).float()
        xyz_w = xyz_c @ Twc[:3, :3].T + Twc[:3, 3].unsqueeze(0)
        all_pts_w.append(xyz_w.cpu().numpy())
        all_rgb.append(rgb_c.cpu().numpy())
        all_conf.append(w_c.cpu().numpy())
    return (
        np.concatenate(all_pts_w, axis=0),
        np.concatenate(all_rgb, axis=0),
        np.concatenate(all_conf, axis=0),
    )


def to_u8_hwc(frame_chw: torch.Tensor) -> np.ndarray:
    fr = frame_chw.cpu().numpy()
    if fr.max() <= 1.5:
        fr = (fr * 255.0).clip(0, 255).astype(np.uint8)
    else:
        fr = fr.clip(0, 255).astype(np.uint8)
    return np.transpose(fr, (1, 2, 0))


def main() -> None:
    device = torch.device("cuda")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    ckpt_path = REPO / "runs/exp_soma4d_final_stage2_5k/ckpt_best.pt"
    out_dir = REPO / "runs/fig2_real_assets"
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
    step_val = ck.get("step")
    print(f"Loaded ckpt_best step={step_val}", flush=True)

    streamer = TurboPersistentStaticAnchorStream.soma4d_final(model, device=device)
    data_root = Path("/global/scratch/users/ghr/zqy/fe2_data")
    summary = {}

    for ds_name in ("hot3d", "h2o", "arctic"):
        seqs = load_long_holdout_sequences(data_root, ds_name, max_seqs=2, max_frames=600)
        best_pack = None
        for si, seq in enumerate(seqs):
            out = streamer.run_sequence(seq["video"], aspect_ratio=seq["aspect"], return_extra=True)
            m = compute_long_horizon_metrics(out, seq)
            uid = seq["unit_id"]
            ate_v = m["ate_all_mm"]
            w_v = m["mano_world_all_mm"]
            fps_v = out["fps"]
            prom_v = out["promoted_frames"]
            print(f"[{ds_name} #{si} {uid}] ATE={ate_v:.2f}mm W={w_v:.2f}mm FPS={fps_v:.1f} prom={prom_v}", flush=True)
            if best_pack is None or m["ate_all_mm"] < best_pack[2]["ate_all_mm"]:
                best_pack = (seq, out, m)

        seq, out, m = best_pack
        T = out["num_frames"]
        hp = out["hand_prob"].numpy()
        muv = out["mano_uv"].numpy()
        best_t, best_sc = 240, -1e9
        for t in range(140, min(T - 40, 520)):
            both_p = float(min(hp[t, 0], hp[t, 1]))
            uv_c = muv[t].mean(axis=1)
            in_box = float(((muv[t] > 0.14) & (muv[t] < 0.86)).mean())
            sep = float(np.linalg.norm(uv_c[0] - uv_c[1]))
            sc = both_p * 2.0 + in_box * 1.5 + min(sep, 0.35)
            if sc > best_sc:
                best_sc, best_t = sc, t

        t0 = max(0, best_t - 31)
        t1 = t0 + 32
        local_idx = best_t - t0
        vid_raw = seq["video"][t0:t1]
        scale_f = 255.0 if (vid_raw.dtype == torch.uint8 or vid_raw.max() > 1.5) else 1.0
        vid_32 = vid_raw.float().unsqueeze(0).to(device) / scale_f
        asp = torch.tensor([float(seq["aspect"])], device=device, dtype=torch.float32)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fwd = model(vid_32, aspect_ratio=asp)
            x_q = fwd["query_xyz_cam"][0, local_idx].float()
            w_j = torch.sigmoid(fwd["query_vis_logits"][0, local_idx].float())
            betas = fwd["betas"][0].float()
            gR, pR = differentiable_swing_ik(
                x_q.unsqueeze(0).unsqueeze(0),
                model.mano_rest_op21,
                w_joints=w_j.unsqueeze(0).unsqueeze(0),
                gn_iters=3,
            )
            gR, pR = gR[0, 0], pR[0, 0]
            vL_loc = skin_full_mano_verts(model.mano.left, gR[0], pR[0], betas[0])
            vR_loc = skin_full_mano_verts(model.mano.right, gR[1], pR[1], betas[1])

            j_cam_hero = out["mano_xyz_cam"][best_t].to(device).float()
            vL_cam = vL_loc + j_cam_hero[0, 0:1]
            vR_cam = vR_loc + j_cam_hero[1, 0:1]
            Twc = out["T_w_cam"][best_t].to(device).float()
            vL_w = (vL_cam @ Twc[:3, :3].T + Twc[:3, 3:4].T).cpu().numpy()
            vR_w = (vR_cam @ Twc[:3, :3].T + Twc[:3, 3:4].T).cpu().numpy()

            cloud_pts, cloud_rgb, cloud_conf = [], [], []
            win_starts = sorted(set([0, max(0, best_t // 2 - 16), t0]))
            for ws in win_starts:
                we = min(T, ws + 32)
                if we - ws < 32:
                    ws = max(0, T - 32)
                    we = T
                vr = seq["video"][ws:we]
                vf = vr.float().unsqueeze(0).to(device) / (255.0 if (vr.dtype == torch.uint8 or vr.max() > 1.5) else 1.0)
                f_sel = [0, 15, 31] if ws == t0 else [0, 20]
                p_w, r_c, c_w = query_dense_scene_cloud(
                    model, vf, asp, out["s_metric"], out["T_w_cam"][ws:we], f_sel, grid_n=56, device=device
                )
                cloud_pts.append(p_w)
                cloud_rgb.append(r_c)
                cloud_conf.append(c_w)
            pts_w = np.concatenate(cloud_pts, axis=0)
            rgb_pts = np.concatenate(cloud_rgb, axis=0)
            conf_pts = np.concatenate(cloud_conf, axis=0)

        strip_idx = [max(0, best_t - 24), max(0, best_t - 12), best_t]
        strip_rgb = np.stack([to_u8_hwc(seq["video"][i]) for i in strip_idx], axis=0)

        prom = [int(x) for x in out["promoted_frames"] if 0 <= int(x) < T]
        key_idx = sorted(set([0] + prom[:4] + [best_t]))
        key_rgb = np.stack([to_u8_hwc(seq["video"][i]) for i in key_idx], axis=0)

        npz_path = out_dir / f"{ds_name}_real.npz"
        np.savez_compressed(
            npz_path,
            unit_id=seq["unit_id"],
            best_t=best_t,
            strip_idx=np.asarray(strip_idx, dtype=np.int32),
            strip_rgb=strip_rgb,
            strip_uv=out["mano_uv"][strip_idx].numpy(),
            key_idx=np.asarray(key_idx, dtype=np.int32),
            key_rgb=key_rgb,
            T_w_cam=out["T_w_cam"].numpy(),
            promoted_frames=np.asarray(prom, dtype=np.int32),
            mano_xyz_world_hero=out["mano_xyz_world"][best_t].numpy(),
            mano_uv_hero=out["mano_uv"][best_t].numpy(),
            verts_world_L=vL_w,
            verts_world_R=vR_w,
            faces_L=faces["left"],
            faces_R=faces["right"],
            scene_pts_w=pts_w,
            scene_rgb=rgb_pts,
            scene_conf=conf_pts,
            s_metric=np.float32(out["s_metric"]),
            fps=np.float32(out["fps"]),
            ate_all_mm=np.float32(m["ate_all_mm"]),
            world_hand_mm=np.float32(m["mano_world_all_mm"]),
        )
        summary[ds_name] = {
            "unit_id": seq["unit_id"],
            "best_t": best_t,
            "promoted_frames": prom,
            "ate_all_mm": round(float(m["ate_all_mm"]), 2),
            "world_hand_mm": round(float(m["mano_world_all_mm"]), 2),
            "fps": round(float(out["fps"]), 1),
            "n_scene_pts": int(len(pts_w)),
        }
        print(f"Saved {npz_path} -> {summary[ds_name]}", flush=True)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
