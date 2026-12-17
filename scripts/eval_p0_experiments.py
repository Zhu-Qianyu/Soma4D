#!/usr/bin/env python3
"""Comprehensive P0 Evaluation Suite for Soma4D (Zero Selection Bias + Self-Gauging Scale Ablation).

Runs TWO decisive CVPR Highlight/Oral-level verification suites using the EXACT SAME frozen checkpoint:

1. P0-1: Decisive `Self-Gauging` Scale-Source Ablation
   - Computes `s_train_const` strictly on the `train` split (zero holdout leakage).
   - Fixes weights, camera intrinsics (`cam_params_running`), anchor promotion slots, and Kabsch correspondences;
     isolates ONLY the metric scale source across 4 modes (plus exact bit-equivalence check vs `PersistentStaticAnchorStream`):
       * `dynamic_mano_full`: online cumulative MANO bone-length gauge with predicted per-wearer `betas` (Ours)
       * `dynamic_mano_beta0`: online cumulative MANO bone-length gauge with fixed template `betas = 0`
       * `const_train_mean`: fixed constant `s_train_const` from the training split
       * `raw_unscaled`: raw backbone scale `s = 1.0`
   - Reports world hand error, camera-frame hand error, raw query 3D error, camera metric ATE, camera path-length
     scale error, and true metric scene depth (`AbsRel`, `RMSE`, `delta1`, median scale ratio on H2O & TACO).
   - Stratifies by: Dataset, Hand Visibility (`0 / 1 / 2` hands & pre/post first hand sight), and Subject ID
     (HOT3D 8 holdout subjects + OakInk 4 holdout subjects paired with GT mean hand bone length).
   - Also runs a 9-suite Cross-Camera & Optical-Stress 32-frame clip ablation (H2O, HOT3D, ARCTIC, HOI4D, TACO [depth],
     OakInk, zero-shot OOD ACE, HOT3D-Fish, ARCTIC-Fish).

2. P0-2: Unbiased Full-Holdout Long-Horizon Streaming + Revisit/Excursion Stratification + Multi-Minute Stress Test
   - ZERO `revisit_bonus` / zero cherry-picking: evaluates 100% of eligible holdout sequences in
     H2O (46), HOT3D (35, FULL native length 1,288-4,682 frames!), ARCTIC (34), plus 16 diverse OakInk holdout
     sequences (4 subjects, up to 3,600 frames) with BOTH `Anchors ON` and `Anchors OFF`.
   - Scores BOTH `[:600]` (fair comparison against 600f benchmarks, including `ATE_sim3_mm` and `WA_mpjpe`)
     AND full multi-minute uncut sequences (time-binned `0-20s`, `20-40s`, `40-80s`, `80-155s`, peak VRAM, KV-cache MB, FPS).
   - Explicitly stratifies BOTH frame-level (`revisit` vs `excursion` frames far from origin) AND sequence-level
     (`non-revisit / high-excursion` vs `revisit`) behavior.

Supports multi-GPU sharding via `--rank` / `--world-size` and `--merge` to combine shard JSONs cleanly.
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

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.dataset import _load_rgb
from hand_d4rt.dataset_streaming import HandD4RTStreamingAnchorDataset
from hand_d4rt.dataset_ucpe import HandD4RTUCPEClipDataset
from hand_d4rt.hand_d4rt import OPENPOSE21_PARENTS, differentiable_weighted_kabsch_se3, rot6d_to_matrix
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import (
    HandD4RTUCPEConfig,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    unify_mano_wrist_unit_rays,
    unproject_universal_rays,
)
from hand_d4rt.streaming_anchor import (
    AnchorSlotState,
    PersistentStaticAnchorStream,
    StreamingKVCacheEngine,
)


SCALE_MODES: tuple[str, ...] = (
    "dynamic_mano_full",
    "dynamic_mano_beta0",
    "const_train_mean",
    "raw_unscaled",
)


def _umeyama_sim3(pred: np.ndarray, gt: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray] | None:
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if len(p) < 3:
        return None
    mu_p = p.mean(axis=0)
    mu_g = g.mean(axis=0)
    pc = p - mu_p
    gc = g - mu_g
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
    t = mu_g - scale * (R @ mu_p)
    return scale, R, t


def _apply_sim3(pts: np.ndarray, sim: tuple[float, np.ndarray, np.ndarray] | None) -> np.ndarray:
    if sim is None:
        return pts
    s, R, t = sim
    return s * (pts @ R.T) + t


def _anchor_world_at_frame0(T_c2w: np.ndarray, J_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T0 = T_c2w[0].astype(np.float64)
    R0_inv = T0[:3, :3].T
    t0_inv = -(R0_inv @ T0[:3, 3])
    T0_inv = np.eye(4, dtype=np.float64)
    T0_inv[:3, :3] = R0_inv
    T0_inv[:3, 3] = t0_inv
    T_w0 = np.einsum("ij,njk->nik", T0_inv, T_c2w.astype(np.float64))
    J_w0 = np.einsum("nij,nskj->nski", T_w0[:, :3, :3], J_cam.astype(np.float64)) + T_w0[:, None, None, :3, 3]
    return T_w0, J_w0


def _subject_from_uid(ds: str, uid: str) -> str:
    toks = uid.split("_")
    if ds == "hot3d" and len(toks) >= 2:
        return toks[1]  # P0001, P0010, ...
    if ds in ("h2o", "arctic", "oakink") and len(toks) >= 2:
        return toks[1]  # s4, s05, s01..s04
    return toks[0]


def _gt_mean_bone_length_mm(J_cam: np.ndarray, hand_valid: np.ndarray) -> float:
    parents = list(OPENPOSE21_PARENTS)[1:]
    if not hand_valid.any():
        return -1.0
    J_v = J_cam[hand_valid]  # [M, 21, 3]
    bl = np.linalg.norm(J_v[:, 1:, :] - J_v[:, parents, :], axis=-1)  # [M, 20]
    return float(bl.mean() * 1000.0)


@torch.no_grad()
def compute_train_scale_constant(
    model: HandD4RTMaster,
    data_root: Path,
    device: torch.device,
    num_clips: int = 64,
    seed: int = 12345,
) -> dict[str, Any]:
    """Compute fixed scale constant strictly from the training split (zero holdout leakage)."""
    train_ds = HandD4RTStreamingAnchorDataset(
        data_root=data_root,
        split="train",
        num_anchor_tubelets=6,
        virtual_size=num_clips,
        optical_aug=False,
        seed=seed,
    )
    s_all: list[float] = []
    s_by_ds: dict[str, list[float]] = {}
    for i in range(num_clips):
        sample = train_ds[i]
        ds = str(sample["dataset"])
        vid = sample["video"].unsqueeze(0).to(device)
        ar = sample["aspect_ratio"].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred = model(video=vid, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=None)
        sv = float(pred["s_metric"][0].item())
        if math.isfinite(sv) and sv > 0.05:
            s_all.append(sv)
            s_by_ds.setdefault(ds, []).append(sv)

    arr = np.asarray(s_all, dtype=np.float64)
    geo_mean = float(np.exp(np.mean(np.log(arr))))
    arith_mean = float(np.mean(arr))
    med = float(np.median(arr))
    std = float(np.std(arr))
    per_ds = {k: round(float(np.exp(np.mean(np.log(v)))), 5) for k, v in sorted(s_by_ds.items())}
    return {
        "num_clips": len(s_all),
        "geo_mean": round(geo_mean, 6),
        "arith_mean": round(arith_mean, 6),
        "median": round(med, 6),
        "std": round(std, 6),
        "per_ds_geo_mean": per_ds,
    }


@torch.no_grad()
def run_lockstep_scale_stream(
    model: HandD4RTMaster,
    video_long: torch.Tensor,
    aspect_ratio: float,
    s_train_const: float,
    device: torch.device,
    use_static_anchors: bool = True,
    depth_pts: np.ndarray | None = None,
    depth_val: np.ndarray | None = None,
    K256: np.ndarray | None = None,
    depth_every_pairs: int = 10,
    max_depth_pts: int = 128,
) -> dict[str, Any]:
    """Run KV-causal streaming ONCE while executing closed-form Kabsch + Wrist-Unifier in lockstep for all 4 scale modes.

    Mathematically bit-for-bit identical for `dynamic_mano_full` to `PersistentStaticAnchorStream.run_sequence` because
    encoder tokens, `cam_params_running`, `j_mano_local`, `uv_q`, and anchor promotion decisions are strictly scale-invariant.
    """
    H, W = model.cfg.image_hw
    K_a = 6
    K_l = 16 - K_a
    promote_min_frame_gap = 16
    G = model.cfg.static_grid_size
    Ng = G * G
    parents = list(OPENPOSE21_PARENTS)[1:]

    gy_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
    gx_lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / float(G)
    gy, gx = torch.meshgrid(gy_lin, gx_lin, indexing="ij")
    u_grid_1 = gx.reshape(1, Ng)
    v_grid_1 = gy.reshape(1, Ng)
    u_grid_2 = u_grid_1.repeat(1, 2)
    v_grid_2 = v_grid_1.repeat(1, 2)
    uv_grid_64 = torch.stack([u_grid_1[0], v_grid_1[0]], dim=-1)
    uv_s2 = torch.stack([u_grid_2, v_grid_2], dim=-1)

    N_total = (video_long.shape[0] // 2) * 2
    num_pairs = N_total // 2
    ar_t = torch.tensor([[aspect_ratio]], device=device, dtype=torch.float32)
    slot_video = torch.zeros((1, 32, 3, H, W), device=device, dtype=torch.float32)

    kv_engine = StreamingKVCacheEngine(
        model.d4rt,
        batch_size=1,
        num_tubelets=16,
        num_anchor_tubelets=K_a,
        device=device,
        dtype=torch.bfloat16,
    )
    kv_engine.init_stream(ar_t)

    qe = model.d4rt.query_embedder
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        uv_tok_1 = qe.uv_proj(qe.uv_encoder(uv_grid_64.unsqueeze(0)).to(qe.uv_proj.weight.dtype))

    def _build_static_bases(f0: int, f1: int) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = uv_tok_1.dtype
        f0_c = max(0, min(f0, qe.max_frames - 1))
        f1_c = max(0, min(f1, qe.max_frames - 1))
        ts_g2 = torch.empty((1, 2 * Ng), device=device, dtype=torch.long)
        ts_g2[:, :Ng] = f0_c
        ts_g2[:, Ng:] = f1_c
        patches_2 = qe._extract_local_patches(slot_video, u_grid_2, v_grid_2, ts_g2).to(dtype)
        patch_tok_2 = qe.patch_proj(patches_2)
        t_pair_idx = torch.tensor([f0_c, f1_c], device=device, dtype=torch.long)
        t_st = qe.t_src_embed(t_pair_idx) + qe.t_tgt_embed(t_pair_idx)
        return (
            uv_tok_1 + t_st[0:1].unsqueeze(0) + patch_tok_2[:, :Ng],
            uv_tok_1 + t_st[1:2].unsqueeze(0) + patch_tok_2[:, Ng:],
        )

    def _make_ref_queries(base_f: torch.Tensor, ref_frame_slots: list[int]) -> torch.Tensor:
        tc = torch.tensor(ref_frame_slots, device=device, dtype=torch.long).clamp(0, qe.max_frames - 1)
        tc_emb = qe.t_cam_embed(tc)
        q_k = qe.out_norm(base_f.expand(len(ref_frame_slots), -1, -1) + tc_emb.unsqueeze(1))
        return q_k.reshape(1, len(ref_frame_slots) * Ng, -1)

    active_modes = SCALE_MODES if use_static_anchors else ("dynamic_mano_full",)

    anchors_meta: dict[int, tuple[int, int]] = {}  # slot_idx -> (g_frame, g_frame+1)
    next_anchor_slot = 0
    last_promoted_global_frame = -999
    promoted_frames: list[int] = []
    reappear_counts = torch.zeros((N_total,), device=device, dtype=torch.float32)

    # Per-mode state
    scale_log_num = {m: torch.tensor(0.0, device=device, dtype=torch.float32) for m in active_modes}
    scale_log_den = {m: torch.tensor(0.0, device=device, dtype=torch.float32) for m in active_modes}
    s_cur_t = {
        "dynamic_mano_full": torch.tensor(0.5, device=device, dtype=torch.float32),
        "dynamic_mano_beta0": torch.tensor(0.5, device=device, dtype=torch.float32),
        "const_train_mean": torch.tensor(float(s_train_const), device=device, dtype=torch.float32),
        "raw_unscaled": torch.tensor(1.0, device=device, dtype=torch.float32),
    }

    T_world_all = {m: torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(N_total, 1, 1) for m in active_modes}
    mano_cam_all = {m: torch.zeros((N_total, 2, 21, 3), device=device, dtype=torch.float32) for m in active_modes}
    mano_world_all = {m: torch.zeros((N_total, 2, 21, 3), device=device, dtype=torch.float32) for m in active_modes}
    query_cam_all = {m: torch.zeros((N_total, 2, 21, 3), device=device, dtype=torch.float32) for m in active_modes}
    s_hist_all = {m: torch.zeros((N_total,), device=device, dtype=torch.float32) for m in active_modes}
    anchors_T: dict[str, dict[int, torch.Tensor]] = {m: {} for m in active_modes}
    live_poses_T: dict[str, list[tuple[int, torch.Tensor]]] = {m: [] for m in active_modes}
    prev_live_T: dict[str, torch.Tensor] = {m: torch.eye(4, device=device, dtype=torch.float32) for m in active_modes}

    # Optional GT metric scene depth evaluation buffers (raw predicted Z & GT Z at queried points)
    depth_gt_z_list: list[np.ndarray] = []
    depth_raw_z_list: list[np.ndarray] = []
    depth_frame_idx_list: list[np.ndarray] = []

    cam_params_running: torch.Tensor | None = None
    prev_live_frame_slot: int | None = None
    live_slot_indices: list[int] = []
    live_cursor = K_a
    eye4_gpu = torch.eye(4, device=device, dtype=torch.float32)
    hand_prob_all = torch.zeros((N_total, 2), device=device, dtype=torch.float32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    for p_idx in range(num_pairs):
        pair_rgb = video_long[2 * p_idx : 2 * p_idx + 2].to(device, non_blocking=True).float()
        if p_idx == 0 and use_static_anchors:
            s_cur = 0
            slot_video[0, 0:2] = pair_rgb
            kv_engine.push_tubelet(pair_rgb.unsqueeze(0), slot_idx=0, is_anchor=True)
            next_anchor_slot = 1
        else:
            if live_cursor >= 16:
                keep_n = min(4, K_l - 2)
                src_s0 = 16 - keep_n
                keep_rgb = slot_video[0, 2 * src_s0 : 32].clone()
                slot_video[0, 2 * K_a : 2 * (K_a + keep_n)] = keep_rgb
                kv_engine.clear_live_slots()
                kv_engine.push_tubelets_batch(keep_rgb.unsqueeze(0), list(range(K_a, K_a + keep_n)))
                live_cursor = K_a + keep_n
                slot_shift = 2 * (src_s0 - K_a)
                live_slot_indices = [f_sl - slot_shift for f_sl in live_slot_indices if f_sl >= 2 * src_s0]
                for m in active_modes:
                    live_poses_T[m] = [(f_sl - slot_shift, T_sl) for f_sl, T_sl in live_poses_T[m] if f_sl >= 2 * src_s0]
                prev_live_frame_slot = live_slot_indices[-1] if live_slot_indices else (2 * (K_a + keep_n - 1) + 1)

            s_cur = live_cursor
            live_cursor += 1
            slot_video[0, 2 * s_cur : 2 * s_cur + 2] = pair_rgb
            kv_engine.push_tubelet(pair_rgb.unsqueeze(0), slot_idx=s_cur, is_anchor=False)

        f0, f1 = 2 * s_cur, 2 * s_cur + 1
        f_pair_slots = (f0, f1)
        t_pair = torch.tensor([[f0, f1]], device=device, dtype=torch.long)
        g0 = 2 * p_idx

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            base_f0, base_f1 = _build_static_bases(f0, f1)
            tc_self = qe.t_cam_embed(torch.tensor([f0, f1], device=device, dtype=torch.long).clamp(0, qe.max_frames - 1))
            q_stat_self = torch.cat([
                qe.out_norm(base_f0 + tc_self[0:1].unsqueeze(0)),
                qe.out_norm(base_f1 + tc_self[1:2].unsqueeze(0)),
            ], dim=1)
            n_stat2 = 2 * Ng

            if cam_params_running is None:
                dec_stat = kv_engine.decode_queries(q_stat_self)
                stat_self_raw = model.d4rt.heads(dec_stat)
                P_self_2 = stat_self_raw["xyz_3d"].float().view(2, Ng, 3)
                conf_self_2 = torch.sigmoid(stat_self_raw["confidence"].float()).view(2, Ng)
                disp_self_2 = stat_self_raw["displacement"].float().view(2, Ng, 3)
                mot_gate_2 = torch.exp(-2.0 * disp_self_2.norm(dim=-1))
                cam_params_running = estimate_universal_camera_from_queries(
                    P_self_2.view(1, -1, 3), uv_s2, (conf_self_2 * mot_gate_2).view(1, -1), ar_t, (H, W)
                )
                q_hp1 = model.build_hand_queries(slot_video, t_pair, t_pair, cam_params=cam_params_running, discovered_uv=None)
                dec_hp1 = kv_engine.decode_queries(q_hp1)
                uv_seed = model.d4rt.heads.uv_head(dec_hp1).float().view(1, 2, 2, 21, 2)
            else:
                q_hp1 = model.build_hand_queries(slot_video, t_pair, t_pair, cam_params=cam_params_running, discovered_uv=None)
                dec_1 = kv_engine.decode_queries(torch.cat([q_stat_self, q_hp1], dim=1))
                stat_self_raw = model.d4rt.heads(dec_1[:, :n_stat2])
                P_self_2 = stat_self_raw["xyz_3d"].float().view(2, Ng, 3)
                conf_self_2 = torch.sigmoid(stat_self_raw["confidence"].float()).view(2, Ng)
                disp_self_2 = stat_self_raw["displacement"].float().view(2, Ng, 3)
                mot_gate_2 = torch.exp(-2.0 * disp_self_2.norm(dim=-1))
                uv_seed = model.d4rt.heads.uv_head(dec_1[:, n_stat2:]).float().view(1, 2, 2, 21, 2)

            q_hp2 = model.build_hand_queries(slot_video, t_pair, t_pair, cam_params=cam_params_running, discovered_uv=uv_seed)
            n_hp2 = q_hp2.shape[1]

            cur_anc_slots = sorted(anchors_meta.keys()) if use_static_anchors else []
            live_refs_0_fsl: list[int] = []
            live_Ts_0: dict[str, list[torch.Tensor]] = {m: [] for m in active_modes}
            anc_slots_0: list[int] = []
            q_call2_parts: list[torch.Tensor] = [q_hp2]

            if g0 > 0:
                used_0: set[int] = set()
                if len(live_slot_indices) > 0:
                    for back_k in (1, 4, 8):
                        if len(live_slot_indices) >= back_k:
                            r_sl = live_slot_indices[-back_k]
                            if r_sl < f0 and r_sl not in used_0:
                                live_refs_0_fsl.append(r_sl)
                                for m in active_modes:
                                    live_Ts_0[m].append(live_poses_T[m][-back_k][1])
                                used_0.add(r_sl)
                if not live_refs_0_fsl:
                    assert prev_live_frame_slot is not None
                    live_refs_0_fsl.append(prev_live_frame_slot)
                    for m in active_modes:
                        live_Ts_0[m].append(prev_live_T[m])
                anc_slots_0 = [a_sl for a_sl in cur_anc_slots if (2 * a_sl) < f0]
                ref_slots_0 = live_refs_0_fsl + [2 * a_sl for a_sl in anc_slots_0]
                q_call2_parts.append(_make_ref_queries(base_f0, ref_slots_0))

            live_extra_1_fsl: list[int] = []
            live_Ts_extra_1: dict[str, list[torch.Tensor]] = {m: [] for m in active_modes}
            if g0 > 0 and len(live_slot_indices) > 0:
                used_1: set[int] = {f0}
                for back_prev in (3, 7):
                    if len(live_slot_indices) >= back_prev:
                        r_sl = live_slot_indices[-back_prev]
                        if r_sl < f1 and r_sl not in used_1:
                            live_extra_1_fsl.append(r_sl)
                            for m in active_modes:
                                live_Ts_extra_1[m].append(live_poses_T[m][-back_prev][1])
                            used_1.add(r_sl)
            if g0 == 0 and use_static_anchors:
                anc_slots_1 = [0]
            else:
                anc_slots_1 = [a_sl for a_sl in cur_anc_slots if (2 * a_sl) < f1]
            ref_slots_1 = [f0] + live_extra_1_fsl + [2 * a_sl for a_sl in anc_slots_1]
            q_call2_parts.append(_make_ref_queries(base_f1, ref_slots_1))

            dec_2 = kv_engine.decode_queries(torch.cat(q_call2_parts, dim=1))
            dec_hp2 = dec_2[:, :n_hp2]
            dec_kab = dec_2[:, n_hp2:]

            hp2_raw = model.d4rt.heads(dec_hp2)
            h_dec = dec_hp2.view(1, 2, 2, 21, -1)
            X_q_raw = hp2_raw["xyz_3d"].float().view(1, 2, 2, 21, 3)
            uv_q = hp2_raw["uv_2d"].float().view(1, 2, 2, 21, 2)
            j_vis = torch.sigmoid(hp2_raw["visibility"].float().view(1, 2, 2, 21)) * torch.sigmoid(
                hp2_raw["confidence"].float().view(1, 2, 2, 21)
            )

            kab_xyz_raw = model.d4rt.heads.xyz_head(dec_kab)[0].float()
            kab_conf_all = torch.sigmoid(model.d4rt.heads.confidence_head(dec_kab)[0].squeeze(-1).float())

            X_rel = X_q_raw - X_q_raw[..., 0:1, :]
            rms = X_rel.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-3)
            mano_in = torch.cat([h_dec.mean(dim=-2), h_dec[..., 0, :], (X_rel / rms).reshape(1, 2, 2, 63).to(h_dec.dtype)], dim=-1)
            mano_raw = model.mano_mlp(mano_in).float()
            g_R = rot6d_to_matrix(mano_raw[..., :6])
            p_R = rot6d_to_matrix(mano_raw[..., 6:96].reshape(1, 2, 2, 15, 6))
            betas = 3.0 * torch.tanh(mano_raw[..., 96:106])
            hand_prob = torch.sigmoid(mano_raw[..., 106])
            j_mano_local = model.mano(g_R, p_R, betas).float()
            j_mano_local_beta0 = model.mano(g_R, p_R, torch.zeros_like(betas)).float() if use_static_anchors else j_mano_local

            # Update running universal camera (100% scale-invariant!)
            in_soft = ((uv_q[..., 0] > 0.0) & (uv_q[..., 0] < 1.0) & (uv_q[..., 1] > 0.0) & (uv_q[..., 1] < 1.0)).float()
            cam_obs = estimate_universal_camera_from_queries(
                torch.cat([P_self_2.view(1, -1, 3), X_q_raw.view(1, -1, 3)], dim=1),
                torch.cat([uv_s2, uv_q.view(1, -1, 2)], dim=1),
                torch.cat([(conf_self_2 * mot_gate_2).view(1, -1), (hand_prob.unsqueeze(-1) * j_vis * in_soft).view(1, -1)], dim=1),
                ar_t,
                (H, W),
            )
            cam_params_running = (cam_params_running * float(p_idx) + cam_obs) / float(p_idx + 1)

            # Optional GT metric scene depth evaluation on frame g0 (every depth_every_pairs)
            if use_static_anchors and depth_pts is not None and depth_val is not None and K256 is not None and (p_idx % depth_every_pairs == 0):
                d_ok = depth_val[g0]
                pts_g0 = depth_pts[g0][d_ok]
                if len(pts_g0) > 8:
                    valid_z = np.isfinite(pts_g0).all(axis=-1) & (pts_g0[:, 2] > 0.15) & (pts_g0[:, 2] < 15.0)
                    pts_g0 = pts_g0[valid_z]
                    if len(pts_g0) > 8:
                        fx_gt, fy_gt = float(K256[0, 0]), float(K256[1, 1])
                        cx_gt, cy_gt = float(K256[0, 2]), float(K256[1, 2])
                        un = (fx_gt * (pts_g0[:, 0] / pts_g0[:, 2]) + cx_gt) / float(W - 1)
                        vn = (fy_gt * (pts_g0[:, 1] / pts_g0[:, 2]) + cy_gt) / float(H - 1)
                        in_box = (un >= 0.03) & (un <= 0.97) & (vn >= 0.03) & (vn <= 0.97)
                        pts_g0, un, vn = pts_g0[in_box], un[in_box], vn[in_box]
                        if len(pts_g0) > 4:
                            if len(pts_g0) > max_depth_pts:
                                idx_sub = np.linspace(0, len(pts_g0) - 1, max_depth_pts, dtype=np.int64)
                                pts_g0, un, vn = pts_g0[idx_sub], un[idx_sub], vn[idx_sub]
                            u_dt = torch.from_numpy(un.astype(np.float32)).to(device).unsqueeze(0)
                            v_dt = torch.from_numpy(vn.astype(np.float32)).to(device).unsqueeze(0)
                            f0_dt = torch.full((1, len(un)), max(0, min(f0, qe.max_frames - 1)), device=device, dtype=torch.long)
                            q_dep = qe(slot_video, u_dt, v_dt, f0_dt, f0_dt, f0_dt)
                            dec_dep = kv_engine.decode_queries(q_dep)
                            xyz_dep_raw = model.d4rt.heads.xyz_head(dec_dep)[0].float()  # [M, 3]
                            depth_gt_z_list.append(pts_g0[:, 2].astype(np.float32))
                            depth_raw_z_list.append(xyz_dep_raw[:, 2].cpu().numpy().astype(np.float32))
                            depth_frame_idx_list.append(np.full((len(pts_g0),), g0, dtype=np.int64))

        # Update cumulative online scales for dynamic modes
        len_d = (X_q_raw[..., 1:, :] - X_q_raw[..., parents, :]).norm(dim=-1).clamp(min=0.025)
        w_b = (hand_prob.unsqueeze(-1) * j_vis[..., 1:]).clamp(min=0.0)
        w_b_sum = w_b.sum()
        has_b = w_b_sum > 1e-2

        for m in active_modes:
            if m == "dynamic_mano_full":
                len_m = (j_mano_local[..., 1:, :] - j_mano_local[..., parents, :]).norm(dim=-1).clamp(min=1e-3)
                log_r = torch.log(len_m / len_d).clamp(-3.0, 2.3)
                scale_log_num[m] = torch.where(has_b, scale_log_num[m] + (w_b * log_r).sum(), scale_log_num[m])
                scale_log_den[m] = torch.where(has_b, scale_log_den[m] + w_b_sum, scale_log_den[m])
                s_cur_t[m] = torch.where(
                    scale_log_den[m] > 1e-6,
                    torch.exp((scale_log_num[m] / scale_log_den[m].clamp(min=1e-6)).clamp(-3.0, 2.3)),
                    s_cur_t[m],
                )
            elif m == "dynamic_mano_beta0":
                len_m0 = (j_mano_local_beta0[..., 1:, :] - j_mano_local_beta0[..., parents, :]).norm(dim=-1).clamp(min=1e-3)
                log_r0 = torch.log(len_m0 / len_d).clamp(-3.0, 2.3)
                scale_log_num[m] = torch.where(has_b, scale_log_num[m] + (w_b * log_r0).sum(), scale_log_num[m])
                scale_log_den[m] = torch.where(has_b, scale_log_den[m] + w_b_sum, scale_log_den[m])
                s_cur_t[m] = torch.where(
                    scale_log_den[m] > 1e-6,
                    torch.exp((scale_log_num[m] / scale_log_den[m].clamp(min=1e-6)).clamp(-3.0, 2.3)),
                    s_cur_t[m],
                )
            s_hist_all[m][g0 : g0 + 2] = s_cur_t[m]

        hand_prob_all[g0 : g0 + 2] = hand_prob[0]

        # Per-mode camera-frame hands (fixing j_mano_local & rays_q; varying ONLY s_cur_t[m]!)
        w_unify = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3)
        rays_q = unproject_universal_rays(uv_q, cam_params_running, (H, W))
        j_mano_cam_by_m: dict[str, torch.Tensor] = {}
        for m in active_modes:
            X_q_m = X_q_raw * s_cur_t[m]
            t_w = unify_mano_wrist_unit_rays(j_mano_local, X_q_m, rays_q, w_unify)
            j_cam_m = (j_mano_local + t_w.unsqueeze(-2))[0]
            j_mano_cam_by_m[m] = j_cam_m
            mano_cam_all[m][g0 : g0 + 2] = j_cam_m
            query_cam_all[m][g0 : g0 + 2] = X_q_m[0]

        # Scale-invariant hand-exclusion mask
        h_xy_2 = uv_q[0].reshape(2, 1, 42, 2)
        h_v_2 = (hand_prob[0].unsqueeze(-1) * j_vis[0]).reshape(2, 1, 42)
        dist2_2 = ((uv_grid_64.view(1, Ng, 1, 2) - h_xy_2) ** 2).sum(dim=-1)
        no_hand_2 = (1.0 - (torch.exp(-dist2_2 / (2.0 * 0.06 ** 2)) * h_v_2).max(dim=-1).values).clamp(0.0, 1.0)

        # Lockstep Kabsch SE(3) across all active scale modes
        kab_cursor = 0
        for sub_i in (0, 1):
            g_frame = g0 + sub_i
            f_slot = f_pair_slots[sub_i]
            no_hand = no_hand_2[sub_i]
            P_cur_raw = P_self_2[sub_i]
            pos_z = (P_cur_raw[:, 2] > 0.0).float()

            if g_frame == 0:
                for m in active_modes:
                    T_world_all[m][0] = eye4_gpu
                    mano_world_all[m][0] = j_mano_cam_by_m[m][0]
                    if use_static_anchors:
                        anchors_T[m][0] = eye4_gpu.clone()
                    prev_live_T[m] = eye4_gpu
                    live_poses_T[m].append((f_slot, eye4_gpu))
                if use_static_anchors:
                    anchors_meta[0] = (0, 1)
                    last_promoted_global_frame = 0
                    promoted_frames.append(0)
                prev_live_frame_slot = f_slot
                live_slot_indices.append(f_slot)
                continue

            if sub_i == 0:
                n_live = len(live_refs_0_fsl)
                anc_list_slots = anc_slots_0
            else:
                n_live = 1 + len(live_extra_1_fsl)
                anc_list_slots = anc_slots_1

            # Slice raw Kabsch tensors ONCE for this frame (shared across modes!)
            live_P_raw: list[torch.Tensor] = []
            live_w: list[torch.Tensor] = []
            inv_k_live = 1.0 / float(n_live)
            live_conf_mass = torch.tensor(0.0, device=device, dtype=torch.float32)
            for _ in range(n_live):
                P_in_r = kab_xyz_raw[kab_cursor : kab_cursor + Ng]
                c_in_r = kab_conf_all[kab_cursor : kab_cursor + Ng]
                kab_cursor += Ng
                w_r = pos_z * (P_in_r[:, 2] > 0.0).float() * no_hand * c_in_r
                live_conf_mass = live_conf_mass + w_r.sum() * inv_k_live
                live_P_raw.append(P_in_r)
                live_w.append(w_r * inv_k_live)

            anc_P_raw: list[torch.Tensor] = []
            anc_w: list[torch.Tensor] = []
            max_anc_mass = torch.tensor(0.0, device=device, dtype=torch.float32)
            for _ in anc_list_slots:
                P_in_a = kab_xyz_raw[kab_cursor : kab_cursor + Ng]
                c_in_a = kab_conf_all[kab_cursor : kab_cursor + Ng]
                kab_cursor += Ng
                uv_in_a = project_universal_camera(P_in_a.view(1, Ng, 3), cam_params_running, (H, W))[0]
                in_a = (
                    (P_in_a[:, 2] > 0.0)
                    & (uv_in_a[:, 0] >= 0.0)
                    & (uv_in_a[:, 0] <= 1.0)
                    & (uv_in_a[:, 1] >= 0.0)
                    & (uv_in_a[:, 1] <= 1.0)
                ).float()
                w_a = pos_z * in_a * no_hand * c_in_a
                max_anc_mass = torch.maximum(max_anc_mass, w_a.sum())
                anc_P_raw.append(P_in_a)
                anc_w.append(w_a)

            reappear_counts[g_frame] = (max_anc_mass >= 0.25 * live_conf_mass.clamp(min=1e-6)).float()
            w_all = (torch.cat(live_w + anc_w, dim=0) + 1e-6).unsqueeze(0)

            should_promote = (
                use_static_anchors
                and sub_i == 0
                and (g_frame - last_promoted_global_frame) >= promote_min_frame_gap
                and bool((max_anc_mass < 0.35 * live_conf_mass.clamp(min=1e-6)).item())
            )
            p_slot = -1
            if should_promote:
                p_slot = next_anchor_slot if next_anchor_slot < K_a else (1 + ((len(promoted_frames) - 1) % max(1, K_a - 1)))
                next_anchor_slot = min(K_a, next_anchor_slot + 1)
                pair_frames_copy = slot_video[0, 2 * s_cur : 2 * s_cur + 2].detach().clone()
                slot_video[0, 2 * p_slot : 2 * p_slot + 2] = pair_frames_copy
                kv_engine.push_tubelet(pair_frames_copy.unsqueeze(0), slot_idx=p_slot, is_anchor=True)
                anchors_meta[p_slot] = (g_frame, g_frame + 1)
                last_promoted_global_frame = g_frame
                promoted_frames.append(g_frame)

            for m in active_modes:
                s_m = s_cur_t[m]
                P_cur_m = P_cur_raw * s_m
                if sub_i == 0:
                    live_Ts = live_Ts_0[m]
                else:
                    live_Ts = [prev_live_T[m]] + live_Ts_extra_1[m]

                src_list: list[torch.Tensor] = []
                dst_list: list[torch.Tensor] = []
                for P_in_r, r_T in zip(live_P_raw, live_Ts):
                    X_w_r = ((P_in_r * s_m) @ r_T[:3, :3].T) + r_T[:3, 3].unsqueeze(0)
                    src_list.append(P_cur_m)
                    dst_list.append(X_w_r)
                for P_in_a, a_sl in zip(anc_P_raw, anc_list_slots):
                    a_T = anchors_T[m][a_sl]
                    X_w_a = ((P_in_a * s_m) @ a_T[:3, :3].T) + a_T[:3, 3].unsqueeze(0)
                    src_list.append(P_cur_m)
                    dst_list.append(X_w_a)

                T_w_cur = differentiable_weighted_kabsch_se3(
                    torch.cat(src_list, dim=0).unsqueeze(0),
                    torch.cat(dst_list, dim=0).unsqueeze(0),
                    w_all,
                )[0]
                T_world_all[m][g_frame] = T_w_cur
                mano_world_all[m][g_frame] = (j_mano_cam_by_m[m][sub_i] @ T_w_cur[:3, :3].T) + T_w_cur[:3, 3].view(1, 1, 3)

                if should_promote:
                    anchors_T[m][p_slot] = T_w_cur.detach().clone()
                prev_live_T[m] = T_w_cur
                live_poses_T[m].append((f_slot, T_w_cur.detach().clone()))

            prev_live_frame_slot = f_slot
            live_slot_indices.append(f_slot)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t_start, 1e-6)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

    res: dict[str, Any] = {
        "num_frames": N_total,
        "fps": float(N_total) / elapsed,
        "elapsed_sec": elapsed,
        "peak_vram_mb": peak_vram_mb,
        "kv_cache_mb": kv_engine.kv_cache_megabytes(),
        "promoted_frames": promoted_frames,
        "reappear_frac": float(reappear_counts.mean().item()),
        "hand_prob": hand_prob_all.cpu().numpy(),
        "modes": {},
    }
    for m in active_modes:
        res["modes"][m] = {
            "T_w_cam": T_world_all[m].cpu().numpy(),
            "mano_xyz_cam": mano_cam_all[m].cpu().numpy(),
            "mano_xyz_world": mano_world_all[m].cpu().numpy(),
            "query_xyz_cam": query_cam_all[m].cpu().numpy(),
            "s_hist": s_hist_all[m].cpu().numpy(),
        }
    if depth_gt_z_list:
        res["depth_gt_z"] = np.concatenate(depth_gt_z_list, axis=0)
        res["depth_raw_z"] = np.concatenate(depth_raw_z_list, axis=0)
        res["depth_frame_idx"] = np.concatenate(depth_frame_idx_list, axis=0)
    return res


def score_stream_window(
    T_pr: np.ndarray,
    J_cam_pr: np.ndarray,
    J_q_pr: np.ndarray,
    s_hist: np.ndarray,
    cam_T_gt: np.ndarray,
    cam_valid: np.ndarray,
    J_cam_gt: np.ndarray,
    hand_valid: np.ndarray,
    n_limit: int | None = None,
    depth_gt_z: np.ndarray | None = None,
    depth_raw_z: np.ndarray | None = None,
    depth_frame_idx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute strict frame-0 world metrics, Sim(3) metrics, path scale error, visibility buckets, and excursion/revisit splits."""
    N = min(len(T_pr), len(cam_valid))
    if n_limit is not None:
        N = min(N, n_limit)

    T_gt_w0, J_w_gt = _anchor_world_at_frame0(cam_T_gt[:N], J_cam_gt[:N])
    T_pr_w0, J_w_pr = _anchor_world_at_frame0(T_pr[:N], J_cam_pr[:N])

    cv = cam_valid[:N].astype(bool)
    hv = hand_valid[:N].astype(bool) & np.isfinite(J_cam_pr[:N]).all(axis=(-1, -2))
    hv_w = hv & cv[:, None]

    # Per-frame camera translation & rotation errors
    ate_f = np.linalg.norm(T_pr_w0[:, :3, 3] - T_gt_w0[:, :3, 3], axis=-1) * 1000.0
    tr_rot = np.einsum("nii->n", np.einsum("nji,njk->nik", T_pr_w0[:, :3, :3], T_gt_w0[:, :3, :3]))
    rot_f = np.degrees(np.arccos(np.clip((tr_rot - 1.0) * 0.5, -1.0, 1.0)))

    # Camera excursion relative to frame 0 (GT)
    dist_0 = np.linalg.norm(T_gt_w0[:, :3, 3], axis=-1)
    ang_0 = np.degrees(np.arccos(np.clip((np.einsum("nii->n", T_gt_w0[:, :3, :3]) - 1.0) * 0.5, -1.0, 1.0)))
    late_mask = cv.copy()
    late_mask[: int(N * 0.65)] = False

    # Revisit vs Excursion frames (explicitly defined!)
    rev_mask = cv & (np.arange(N) >= min(180, N // 3)) & (dist_0 < 0.25) & (ang_0 < 28.0)
    exc_mask = cv & ((dist_0 >= 0.30) | (ang_0 >= 30.0))

    # Path length metric scale accuracy
    pos_gt = T_gt_w0[cv, :3, 3]
    pos_pr = T_pr_w0[cv, :3, 3]
    gt_path_m = float(np.linalg.norm(np.diff(pos_gt, axis=0), axis=-1).sum()) if len(pos_gt) > 1 else 0.0
    pr_path_m = float(np.linalg.norm(np.diff(pos_pr, axis=0), axis=-1).sum()) if len(pos_pr) > 1 else 0.0
    path_ratio = (pr_path_m / gt_path_m) if gt_path_m > 0.15 else -1.0
    path_scale_err_pct = abs(path_ratio - 1.0) * 100.0 if path_ratio > 0 else -1.0

    # Per-hand errors [N, 2]
    cam_err = np.linalg.norm(J_cam_pr[:N] - J_cam_gt[:N], axis=-1).mean(axis=-1) * 1000.0
    q_err = np.linalg.norm(J_q_pr[:N] - J_cam_gt[:N], axis=-1).mean(axis=-1) * 1000.0
    w_err = np.linalg.norm(J_w_pr - J_w_gt, axis=-1).mean(axis=-1) * 1000.0

    # Post-hoc Sim(3) camera ATE & WA-MPJPE
    sim_cam = _umeyama_sim3(T_pr_w0[cv, :3, 3], T_gt_w0[cv, :3, 3], with_scale=True)
    ate_sim3 = float(np.linalg.norm(_apply_sim3(T_pr_w0[cv, :3, 3], sim_cam) - T_gt_w0[cv, :3, 3], axis=-1).mean() * 1000.0) if sim_cam is not None else -1.0
    sim_scale = float(sim_cam[0]) if sim_cam is not None else -1.0

    wa_all_list: list[float] = []
    wa_100_list: list[float] = []
    for s in (0, 1):
        ms = hv_w[:, s]
        if ms.sum() >= 2:
            p_a = J_w_pr[ms, s].reshape(-1, 3)
            g_a = J_w_gt[ms, s].reshape(-1, 3)
            sim_a = _umeyama_sim3(p_a, g_a, with_scale=True)
            p_al = _apply_sim3(p_a, sim_a).reshape(-1, 21, 3)
            wa_all_list.extend((np.linalg.norm(p_al - J_w_gt[ms, s], axis=-1).mean(axis=-1) * 1000.0).tolist())
        for c0 in range(0, N, 100):
            c1 = min(N, c0 + 100)
            mc = hv_w[c0:c1, s]
            if mc.sum() < 2:
                continue
            p_ck = J_w_pr[c0:c1][mc, s]
            g_ck = J_w_gt[c0:c1][mc, s]
            sim_wa = _umeyama_sim3(p_ck.reshape(-1, 3), g_ck.reshape(-1, 3), with_scale=True)
            p_wa = _apply_sim3(p_ck.reshape(-1, 3), sim_wa).reshape(-1, 21, 3)
            wa_100_list.extend((np.linalg.norm(p_wa - g_ck, axis=-1).mean(axis=-1) * 1000.0).tolist())

    # Hand visibility buckets (`0`, `1`, `2` hands valid in GT per frame)
    n_hands_f = hand_valid[:N].sum(axis=-1)  # [N] in {0, 1, 2}
    vis_stats: dict[str, Any] = {}
    for nh in (0, 1, 2):
        fm = cv & (n_hands_f == nh)
        hm = hv_w & (n_hands_f[:, None] == nh)
        vis_stats[f"h{nh}"] = {
            "n_frames": int(fm.sum()),
            "ate_mm": round(float(ate_f[fm].mean()), 2) if fm.any() else None,
            "world_mm": round(float(w_err[hm].mean()), 2) if hm.any() else None,
            "cam_mm": round(float(cam_err[hm].mean()), 2) if hm.any() else None,
        }

    # Pre-first-hand vs Post-first-hand frames (for sequences that start without hands)
    first_hand_f = int(np.where(n_hands_f > 0)[0][0]) if (n_hands_f > 0).any() else N
    pre_m = cv & (np.arange(N) < first_hand_f)
    post_m = cv & (np.arange(N) >= first_hand_f)
    vis_stats["pre_first_hand"] = {
        "n_frames": int(pre_m.sum()),
        "ate_mm": round(float(ate_f[pre_m].mean()), 2) if pre_m.any() else None,
    }
    vis_stats["post_first_hand"] = {
        "n_frames": int(post_m.sum()),
        "ate_mm": round(float(ate_f[post_m].mean()), 2) if post_m.any() else None,
    }

    # Time-windowed drift profile (30 FPS bins: 0-20s, 20-40s, 40-80s, 80s+)
    time_bins: dict[str, Any] = {}
    for bname, b0, b1 in (("0_600", 0, 600), ("600_1200", 600, 1200), ("1200_2400", 1200, 2400), ("2400_plus", 2400, N)):
        if b0 >= N:
            continue
        hi = min(b1, N)
        bm = cv.copy()
        bm[:b0] = False
        bm[hi:] = False
        bhm = hv_w & bm[:, None]
        if bm.any():
            time_bins[bname] = {
                "n_frames": int(bm.sum()),
                "ate_mm": round(float(ate_f[bm].mean()), 2),
                "rot_deg": round(float(rot_f[bm].mean()), 2),
                "world_mm": round(float(w_err[bhm].mean()), 2) if bhm.any() else None,
                "cam_mm": round(float(cam_err[bhm].mean()), 2) if bhm.any() else None,
            }

    # Metric Scene Depth evaluation (on H2O)
    depth_metrics: dict[str, float] | None = None
    if depth_gt_z is not None and depth_raw_z is not None and depth_frame_idx is not None and len(depth_gt_z) > 0:
        dm = depth_frame_idx < N
        if dm.any():
            gt_z = depth_gt_z[dm].astype(np.float64)
            s_at_f = s_hist[:N][depth_frame_idx[dm]].astype(np.float64)
            pr_z = depth_raw_z[dm].astype(np.float64) * s_at_f
            ok_d = np.isfinite(pr_z) & (pr_z > 0.05) & (gt_z > 0.10)
            if ok_d.any():
                gt_z, pr_z = gt_z[ok_d], pr_z[ok_d]
                abs_rel = float(np.mean(np.abs(pr_z - gt_z) / gt_z) * 100.0)
                rmse_mm = float(np.sqrt(np.mean((pr_z - gt_z) ** 2)) * 1000.0)
                ratio = np.maximum(pr_z / gt_z, gt_z / pr_z)
                delta1 = float(np.mean(ratio < 1.25) * 100.0)
                med_ratio = float(np.median(pr_z / gt_z))
                scale_err_pct = float(abs(med_ratio - 1.0) * 100.0)
                depth_metrics = {
                    "n_pts": int(ok_d.sum()),
                    "abs_rel_pct": round(abs_rel, 2),
                    "rmse_mm": round(rmse_mm, 2),
                    "delta1_pct": round(delta1, 2),
                    "med_z_ratio": round(med_ratio, 4),
                    "scale_err_pct": round(scale_err_pct, 2),
                }

    out: dict[str, Any] = {
        "n_frames": N,
        "gt_path_m": round(gt_path_m, 3),
        "max_dist0_m": round(float(dist_0[cv].max()), 3) if cv.any() else 0.0,
        "late_min_dist0_m": round(float(dist_0[late_mask].min()), 3) if late_mask.any() else 0.0,
        "late_mean_dist0_m": round(float(dist_0[late_mask].mean()), 3) if late_mask.any() else 0.0,
        "has_revisit": bool(rev_mask.any()),
        "has_excursion": bool(exc_mask.any()),
        "excursion_frac": round(float(exc_mask.sum()) / max(1, int(cv.sum())), 4),
        "mano_cam_mm": round(float(cam_err[hv].mean()), 2) if hv.any() else None,
        "query_cam_mm": round(float(q_err[hv].mean()), 2) if hv.any() else None,
        "mano_world_all_mm": round(float(w_err[hv_w].mean()), 2) if hv_w.any() else None,
        "mano_world_late_mm": round(float(w_err[hv_w & late_mask[:, None]].mean()), 2) if (hv_w & late_mask[:, None]).any() else None,
        "ate_all_mm": round(float(ate_f[cv].mean()), 2) if cv.any() else None,
        "ate_late_mm": round(float(ate_f[late_mask].mean()), 2) if late_mask.any() else None,
        "ate_revisit_mm": round(float(ate_f[rev_mask].mean()), 2) if rev_mask.any() else None,
        "ate_excursion_mm": round(float(ate_f[exc_mask].mean()), 2) if exc_mask.any() else None,
        "world_revisit_mm": round(float(w_err[hv_w & rev_mask[:, None]].mean()), 2) if (hv_w & rev_mask[:, None]).any() else None,
        "world_excursion_mm": round(float(w_err[hv_w & exc_mask[:, None]].mean()), 2) if (hv_w & exc_mask[:, None]).any() else None,
        "rot_late_deg": round(float(rot_f[late_mask].mean()), 2) if late_mask.any() else None,
        "ATE_sim3_mm": round(ate_sim3, 2) if ate_sim3 >= 0 else None,
        "sim3_scale": round(sim_scale, 4) if sim_scale > 0 else None,
        "WA_mpjpe_all_mm": round(float(np.mean(wa_all_list)), 2) if wa_all_list else None,
        "WA_mpjpe_100_mm": round(float(np.mean(wa_100_list)), 2) if wa_100_list else None,
        "path_scale_ratio": round(path_ratio, 4) if path_ratio > 0 else None,
        "path_scale_err_pct": round(path_scale_err_pct, 2) if path_scale_err_pct >= 0 else None,
        "s_final": round(float(s_hist[N - 1]), 4),
        "s_mean": round(float(s_hist[:N].mean()), 4),
        "vis_stats": vis_stats,
        "time_bins": time_bins,
        "depth_metrics": depth_metrics,
    }
    return out


@torch.no_grad()
def run_clip32_scale_ablation(
    model: HandD4RTMaster,
    data_root: Path,
    s_train_const: float,
    device: torch.device,
    clips_per_suite: int = 16,
) -> dict[str, Any]:
    """Cross-camera & optical-stress 32-frame clip ablation across 9 suites (including OOD ACE, TACO depth, fisheye)."""
    suites = [
        ("h2o", "h2o", "holdout", False),
        ("hot3d", "hot3d", "holdout", False),
        ("arctic", "arctic", "holdout", False),
        ("hoi4d", "hoi4d", "holdout", False),
        ("taco", "taco", "holdout", False),
        ("oakink", "oakink", "holdout", False),
        ("ace", "ace", "val", False),
        ("hot3d_fish", "hot3d", "holdout", True),
        ("arctic_fish", "arctic", "holdout", True),
    ]
    parents = list(OPENPOSE21_PARENTS)[1:]
    H, W = model.cfg.image_hw
    results: dict[str, Any] = {}

    for sname, ds, sp, is_fish in suites:
        if not (data_root / ds / "index.json").exists():
            continue
        eval_ds = HandD4RTUCPEClipDataset(
            data_root=data_root,
            split=sp,
            virtual_size=clips_per_suite,
            datasets_weights={ds: 1.0},
            optical_aug=False,
            eval_fisheye=is_fish,
            seed=777,
        )
        agg: dict[str, dict[str, list[float]]] = {m: {} for m in SCALE_MODES}

        for idx in range(clips_per_suite):
            sample = eval_ds[idx]
            vid = sample["video"].unsqueeze(0).to(device)
            ar = sample["aspect_ratio"].unsqueeze(0).to(device)
            sq = {k: v.unsqueeze(0).to(device) for k, v in sample["scene_queries"].items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(video=vid, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=None, extra_scene_queries=sq)

            # Recover unscaled raw predictions from `pred` (which was scaled by `s_dyn`)
            s_dyn = float(pred["s_metric"][0].item())
            X_q_raw = pred["query_xyz_cam"][0].float() / max(s_dyn, 1e-6)  # [T, 2, 21, 3]
            P_self_raw = pred["static_pts_self"][0].float() / max(s_dyn, 1e-6)
            P_ref_raw = pred["static_pts_ref"][0].float() / max(s_dyn, 1e-6)
            w_stat = pred["static_weights"][0].float()
            j_mano_local = pred["mano_xyz_local"][0].float()
            uv_q = pred["query_uv"][0].float()
            cam_p = pred["cam_params"].float()
            hand_prob = torch.sigmoid(pred["hand_exist_logits"][0].float())
            j_vis = torch.sigmoid(pred["query_vis_logits"][0].float())

            # Also compute `dynamic_mano_beta0` scale using template betas=0!
            # We derive ratio of beta0 bone length vs predicted betas bone length from `mano`:
            # `j_mano_local` already encodes predicted betas; run template zero-beta skeleton in canonical pose:
            len_m = (j_mano_local[..., 1:, :] - j_mano_local[..., parents, :]).norm(dim=-1).clamp(min=1e-3)
            # Compute mean template bone ratio (exact beta=0 scaling factor per hand):
            eye_g = torch.eye(3, device=device).view(1, 1, 1, 3, 3).expand(1, 1, 2, 3, 3)
            eye_p = torch.eye(3, device=device).view(1, 1, 1, 1, 3, 3).expand(1, 1, 2, 15, 3, 3)
            j_t_pred = model.mano(eye_g, eye_p, pred["betas"].unsqueeze(1)).float()[0, 0]  # [2, 21, 3]
            j_t_zero = model.mano(eye_g, eye_p, torch.zeros_like(pred["betas"]).unsqueeze(1)).float()[0, 0]
            bl_pred = (j_t_pred[:, 1:, :] - j_t_pred[:, parents, :]).norm(dim=-1).clamp(min=1e-3)
            bl_zero = (j_t_zero[:, 1:, :] - j_t_zero[:, parents, :]).norm(dim=-1).clamp(min=1e-3)
            beta0_ratio = (bl_zero / bl_pred).mean().item()
            s_beta0 = float(np.clip(s_dyn * beta0_ratio, 0.22, 1.25))

            s_map = {
                "dynamic_mano_full": s_dyn,
                "dynamic_mano_beta0": s_beta0,
                "const_train_mean": float(s_train_const),
                "raw_unscaled": 1.0,
            }

            J_cam_gt = sample["J_cam_gt"].numpy().astype(np.float64)
            hand_valid = sample["hand_valid"].numpy().astype(bool)
            cam_T_gt = sample["cam_T_raw"].numpy().astype(np.float64)
            cam_valid = sample["cam_valid"].numpy().astype(bool)
            T_gt_w0, J_w_gt = _anchor_world_at_frame0(cam_T_gt, J_cam_gt)
            hv_w = hand_valid & cam_valid[:, None]

            rays_q = unproject_universal_rays(uv_q.unsqueeze(0), cam_p, (H, W))
            w_u = (hand_prob.unsqueeze(-1) * j_vis).clamp(min=1e-3).unsqueeze(0)

            sq_xyz_raw = (pred["scene_query_xyz"][0].float() / max(s_dyn, 1e-6)).cpu().numpy() if "scene_query_xyz" in pred else None
            sq_gt = sample["scene_queries"]["xyz_gt"].numpy()
            sq_val = sample["scene_queries"]["valid"].numpy() > 0.5
            sq_same_cam = (sample["scene_queries"]["idx_src"].numpy() == sample["scene_queries"]["idx_cam"].numpy())

            for m, sm in s_map.items():
                X_q_m = X_q_raw * sm
                t_w = unify_mano_wrist_unit_rays(j_mano_local.unsqueeze(0), X_q_m.unsqueeze(0), rays_q, w_u)
                J_cam_m = (j_mano_local + t_w[0].unsqueeze(-2)).cpu().numpy().astype(np.float64)
                T_wc_m = differentiable_weighted_kabsch_se3(
                    P_self_raw * sm, P_ref_raw * sm, w_stat
                ).cpu().numpy().astype(np.float64)
                T_wc_m[0] = np.eye(4, dtype=np.float64)
                T_pr_w0, J_w_pr = _anchor_world_at_frame0(T_wc_m, J_cam_m)

                if hand_valid.any():
                    ce = float(np.linalg.norm(J_cam_m[hand_valid] - J_cam_gt[hand_valid], axis=-1).mean() * 1000.0)
                    qe_v = float(np.linalg.norm(X_q_m.cpu().numpy()[hand_valid] - J_cam_gt[hand_valid], axis=-1).mean() * 1000.0)
                    agg[m].setdefault("mano_cam_mm", []).append(ce)
                    agg[m].setdefault("query_cam_mm", []).append(qe_v)
                if hv_w.any():
                    we = float(np.linalg.norm(J_w_pr[hv_w] - J_w_gt[hv_w], axis=-1).mean() * 1000.0)
                    agg[m].setdefault("mano_world_mm", []).append(we)
                if cam_valid.any():
                    ate = float(np.linalg.norm(T_pr_w0[cam_valid, :3, 3] - T_gt_w0[cam_valid, :3, 3], axis=-1).mean() * 1000.0)
                    agg[m].setdefault("cam_ate_mm", []).append(ate)
                agg[m].setdefault("s_val", []).append(sm)

                if sq_xyz_raw is not None:
                    dm = sq_val & sq_same_cam & (sq_gt[:, 2] > 0.15)
                    if dm.sum() >= 4:
                        gz = sq_gt[dm, 2].astype(np.float64)
                        pz = (sq_xyz_raw[dm, 2] * sm).astype(np.float64)
                        ok = np.isfinite(pz) & (pz > 0.05)
                        if ok.any():
                            gz, pz = gz[ok], pz[ok]
                            agg[m].setdefault("depth_abs_rel_pct", []).append(float(np.mean(np.abs(pz - gz) / gz) * 100.0))
                            agg[m].setdefault("depth_rmse_mm", []).append(float(np.sqrt(np.mean((pz - gz) ** 2)) * 1000.0))
                            agg[m].setdefault("depth_med_ratio", []).append(float(np.median(pz / gz)))
                            agg[m].setdefault("depth_scale_err_pct", []).append(float(abs(np.median(pz / gz) - 1.0) * 100.0))

        results[sname] = {
            m: {k: round(float(np.mean(v)), 3) for k, v in md.items() if v}
            for m, md in agg.items()
        }
        print(f"[P0-1 Clip32] {sname} done: dyn={results[sname]['dynamic_mano_full']} | const={results[sname]['const_train_mean']}", flush=True)
    return results


def build_unbiased_sequence_list(data_root: Path, oakink_max: int = 16) -> list[dict[str, Any]]:
    """Build 100% unbiased holdout sequence list (ZERO revisit_bonus!) across H2O, HOT3D, ARCTIC, plus diverse OakInk."""
    items: list[dict[str, Any]] = []

    # 1. ALL eligible holdout sequences in H2O (46), HOT3D (35, full native length!), ARCTIC (34)
    for ds, max_f in (("h2o", 1200), ("hot3d", 5000), ("arctic", 1200)):
        idx_p = data_root / ds / "index.json"
        if not idx_p.exists():
            continue
        raw = json.loads(idx_p.read_text())
        units = raw.get("units", raw)
        ud = data_root / ds / "units"
        fd = data_root / ds / "frames"
        ex_npz = set(os.listdir(ud))
        ex_frm = set(os.listdir(fd))
        ds_entries: list[tuple[int, str]] = []
        for uid, uinfo in sorted(units.items()):
            if not isinstance(uinfo, dict) or uinfo.get("split") != "holdout":
                continue
            nf = int(uinfo.get("n", 0))
            if nf < 300 or f"{uid}.npz" not in ex_npz or uid not in ex_frm:
                continue
            ds_entries.append((nf, uid))
        for _, uid in sorted(ds_entries, key=lambda x: (-x[0], x[1])):
            items.append({"dataset": ds, "unit_id": uid, "max_frames": max_f})

    # 2. Diverse multi-subject & multi-minute OakInk holdout sequences (evenly sampled across 4 subjects, preferring >=1500f)
    oak_p = data_root / "oakink" / "index.json"
    if oak_p.exists() and oakink_max > 0:
        raw = json.loads(oak_p.read_text())
        units = raw.get("units", raw)
        ud = data_root / "oakink" / "units"
        fd = data_root / "oakink" / "frames"
        ex_npz = set(os.listdir(ud))
        ex_frm = set(os.listdir(fd))
        by_subj: dict[str, list[tuple[int, str]]] = {}
        for uid, uinfo in sorted(units.items()):
            if not isinstance(uinfo, dict) or uinfo.get("split") != "holdout":
                continue
            nf = int(uinfo.get("n", 0))
            if nf < 600 or f"{uid}.npz" not in ex_npz or uid not in ex_frm:
                continue
            subj = _subject_from_uid("oakink", uid)
            by_subj.setdefault(subj, []).append((nf, uid))
        per_s = max(1, oakink_max // max(1, len(by_subj)))
        oak_picks: list[str] = []
        for subj, lst in sorted(by_subj.items()):
            # Deterministic spread across lengths (longest + medium) with zero revisit filtering!
            lst_sorted = sorted(lst, key=lambda x: (-x[0], x[1]))
            pick_idx = np.linspace(0, len(lst_sorted) - 1, min(per_s, len(lst_sorted)), dtype=np.int64)
            for pi in pick_idx:
                oak_picks.append(lst_sorted[int(pi)][1])
        for uid in oak_picks[:oakink_max]:
            items.append({"dataset": "oakink", "unit_id": uid, "max_frames": 3600})

    return items


def _mean_valid(vals: list[float | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(np.mean(xs)), 2) if xs else None


def _median_valid(vals: list[float | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(np.median(xs)), 2) if xs else None


def summarize_results(all_seq_records: list[dict[str, Any]], train_scale_info: dict[str, Any], clip32_res: dict[str, Any]) -> dict[str, Any]:
    """Build clean publication-ready summary tables for BOTH P0-1 and P0-2."""
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for rec in all_seq_records:
        by_ds.setdefault(rec["dataset"], []).append(rec)

    # --- Table 1 (P0-2A): Unbiased Full-Holdout 600f (Anchors ON vs OFF) ---
    p02_full_600: dict[str, Any] = {}
    for ds, recs in sorted(by_ds.items()):
        p02_full_600[ds] = {"n_seqs": len(recs)}
        for cond in ("anchor_on", "anchor_off"):
            w600 = [r[cond]["win600"] for r in recs]
            p02_full_600[ds][cond] = {
                "mano_cam_mm": _mean_valid([x["mano_cam_mm"] for x in w600]),
                "mano_world_all_mm": _mean_valid([x["mano_world_all_mm"] for x in w600]),
                "mano_world_all_med": _median_valid([x["mano_world_all_mm"] for x in w600]),
                "mano_world_late_mm": _mean_valid([x["mano_world_late_mm"] for x in w600]),
                "ate_all_mm": _mean_valid([x["ate_all_mm"] for x in w600]),
                "ate_late_mm": _mean_valid([x["ate_late_mm"] for x in w600]),
                "ATE_sim3_mm": _mean_valid([x["ATE_sim3_mm"] for x in w600]),
                "WA_mpjpe_600_mm": _mean_valid([x["WA_mpjpe_all_mm"] for x in w600]),
                "WA_mpjpe_100_mm": _mean_valid([x["WA_mpjpe_100_mm"] for x in w600]),
                "rot_late_deg": _mean_valid([x["rot_late_deg"] for x in w600]),
                "fps": _mean_valid([r[f"{cond}_fps"] for r in recs]),
            }
    # 3-dataset equal-weight mean (H2O, HOT3D, ARCTIC)
    core3 = [d for d in ("h2o", "hot3d", "arctic") if d in p02_full_600]
    if core3:
        p02_full_600["MEAN_H2O_HOT3D_ARCTIC"] = {
            "n_seqs": sum(p02_full_600[d]["n_seqs"] for d in core3),
            **{
                cond: {
                    k: _mean_valid([p02_full_600[d][cond][k] for d in core3])
                    for k in p02_full_600[core3[0]][cond].keys()
                }
                for cond in ("anchor_on", "anchor_off")
            },
        }

    # --- Table 2 (P0-2B): Revisit vs Excursion / Non-Revisit Stratification ---
    p02_strat: dict[str, Any] = {}
    for scope_key in ("win600", "full"):
        # Frame-level revisit vs excursion across all sequences
        frame_split: dict[str, Any] = {}
        for ds, recs in sorted(by_ds.items()):
            frame_split[ds] = {}
            for cond in ("anchor_on", "anchor_off"):
                xs = [r[cond][scope_key] for r in recs]
                frame_split[ds][cond] = {
                    "n_with_revisit": sum(1 for x in xs if x["ate_revisit_mm"] is not None),
                    "n_with_excursion": sum(1 for x in xs if x["ate_excursion_mm"] is not None),
                    "ate_revisit_mm": _mean_valid([x["ate_revisit_mm"] for x in xs]),
                    "ate_excursion_mm": _mean_valid([x["ate_excursion_mm"] for x in xs]),
                    "world_revisit_mm": _mean_valid([x["world_revisit_mm"] for x in xs]),
                    "world_excursion_mm": _mean_valid([x["world_excursion_mm"] for x in xs]),
                }
        # Sequence-level stratification by excursion / non-revisit:
        #   - `non_revisit`: no revisit to origin (`has_revisit == False`) OR late_mean_dist0_m >= 0.45m
        #   - `high_excursion`: max_dist0_m >= 0.60m
        #   - `revisit_local`: has_revisit == True and late_mean_dist0_m < 0.45m
        seq_groups: dict[str, list[dict[str, Any]]] = {
            "strict_non_revisit": [r for r in all_seq_records if not r["anchor_on"][scope_key]["has_revisit"]],
            "far_late_excursion_ge045m": [r for r in all_seq_records if r["anchor_on"][scope_key]["late_mean_dist0_m"] >= 0.45],
            "large_excursion_max_ge080m": [r for r in all_seq_records if r["anchor_on"][scope_key]["max_dist0_m"] >= 0.80],
            "revisit_near_origin": [r for r in all_seq_records if r["anchor_on"][scope_key]["has_revisit"] and r["anchor_on"][scope_key]["late_mean_dist0_m"] < 0.45],
        }
        seq_split: dict[str, Any] = {}
        for gname, grecs in seq_groups.items():
            seq_split[gname] = {"n_seqs": len(grecs)}
            for cond in ("anchor_on", "anchor_off"):
                xs = [r[cond][scope_key] for r in grecs]
                seq_split[gname][cond] = {
                    "mano_world_all_mm": _mean_valid([x["mano_world_all_mm"] for x in xs]),
                    "mano_world_late_mm": _mean_valid([x["mano_world_late_mm"] for x in xs]),
                    "ate_all_mm": _mean_valid([x["ate_all_mm"] for x in xs]),
                    "ate_late_mm": _mean_valid([x["ate_late_mm"] for x in xs]),
                    "ATE_sim3_mm": _mean_valid([x["ATE_sim3_mm"] for x in xs]),
                    "max_dist0_m": _mean_valid([x["max_dist0_m"] for x in xs]),
                }
        p02_strat[scope_key] = {"frame_level": frame_split, "sequence_level": seq_split}

    # --- Table 3 (P0-2C): True Multi-Minute Uncut Stress Test (>= 1500 frames) ---
    long_recs = [r for r in all_seq_records if r["num_frames"] >= 1500]
    p02_multimin: dict[str, Any] = {"n_seqs": len(long_recs), "by_dataset": {}}
    for ds in sorted(set(r["dataset"] for r in long_recs)):
        drecs = [r for r in long_recs if r["dataset"] == ds]
        ds_entry: dict[str, Any] = {
            "n_seqs": len(drecs),
            "mean_frames": round(float(np.mean([r["num_frames"] for r in drecs])), 1),
            "max_frames": int(max(r["num_frames"] for r in drecs)),
            "mean_gt_path_m": _mean_valid([r["anchor_on"]["full"]["gt_path_m"] for r in drecs]),
            "peak_vram_mb": _mean_valid([r["peak_vram_mb"] for r in drecs]),
            "kv_cache_mb": _mean_valid([r["kv_cache_mb"] for r in drecs]),
        }
        for cond in ("anchor_on", "anchor_off"):
            xs = [r[cond]["full"] for r in drecs]
            bins_out: dict[str, Any] = {}
            for bname in ("0_600", "600_1200", "1200_2400", "2400_plus"):
                b_vals = [x["time_bins"][bname] for x in xs if bname in x["time_bins"]]
                if b_vals:
                    bins_out[bname] = {
                        "n_seqs": len(b_vals),
                        "ate_mm": _mean_valid([b["ate_mm"] for b in b_vals]),
                        "world_mm": _mean_valid([b["world_mm"] for b in b_vals]),
                        "cam_mm": _mean_valid([b["cam_mm"] for b in b_vals]),
                        "rot_deg": _mean_valid([b["rot_deg"] for b in b_vals]),
                    }
            ds_entry[cond] = {
                "mano_cam_mm": _mean_valid([x["mano_cam_mm"] for x in xs]),
                "mano_world_all_mm": _mean_valid([x["mano_world_all_mm"] for x in xs]),
                "mano_world_late_mm": _mean_valid([x["mano_world_late_mm"] for x in xs]),
                "ate_all_mm": _mean_valid([x["ate_all_mm"] for x in xs]),
                "ate_late_mm": _mean_valid([x["ate_late_mm"] for x in xs]),
                "ATE_sim3_mm": _mean_valid([x["ATE_sim3_mm"] for x in xs]),
                "WA_mpjpe_all_mm": _mean_valid([x["WA_mpjpe_all_mm"] for x in xs]),
                "fps": _mean_valid([r[f"{cond}_fps"] for r in drecs]),
                "time_bins": bins_out,
            }
        p02_multimin["by_dataset"][ds] = ds_entry

    # --- Table 4 (P0-1A): Decisive Self-Gauging Scale Ablation (Streaming 600f & Full) ---
    p01_stream: dict[str, Any] = {}
    for scope_key in ("win600", "full"):
        p01_stream[scope_key] = {}
        for ds, recs in sorted(by_ds.items()):
            p01_stream[scope_key][ds] = {"n_seqs": len(recs)}
            for m in SCALE_MODES:
                xs = [r["scale_ablation"][m][scope_key] for r in recs]
                d_list = [x["depth_metrics"] for x in xs if x["depth_metrics"] is not None]
                entry = {
                    "s_mean": _mean_valid([x["s_mean"] for x in xs]),
                    "s_std": round(float(np.std([x["s_final"] for x in xs])), 4),
                    "mano_world_all_mm": _mean_valid([x["mano_world_all_mm"] for x in xs]),
                    "mano_world_late_mm": _mean_valid([x["mano_world_late_mm"] for x in xs]),
                    "mano_cam_mm": _mean_valid([x["mano_cam_mm"] for x in xs]),
                    "query_cam_mm": _mean_valid([x["query_cam_mm"] for x in xs]),
                    "ate_all_mm": _mean_valid([x["ate_all_mm"] for x in xs]),
                    "path_scale_ratio": _mean_valid([x["path_scale_ratio"] for x in xs]),
                    "path_scale_err_pct": _mean_valid([x["path_scale_err_pct"] for x in xs]),
                }
                if d_list:
                    entry["scene_depth_abs_rel_pct"] = _mean_valid([d["abs_rel_pct"] for d in d_list])
                    entry["scene_depth_rmse_mm"] = _mean_valid([d["rmse_mm"] for d in d_list])
                    entry["scene_depth_delta1_pct"] = _mean_valid([d["delta1_pct"] for d in d_list])
                    entry["scene_depth_med_ratio"] = _mean_valid([d["med_z_ratio"] for d in d_list])
                    entry["scene_depth_scale_err_pct"] = _mean_valid([d["scale_err_pct"] for d in d_list])
                p01_stream[scope_key][ds][m] = entry
        if core3:
            p01_stream[scope_key]["MEAN_H2O_HOT3D_ARCTIC"] = {
                m: {
                    k: _mean_valid([p01_stream[scope_key][d][m].get(k) for d in core3])
                    for k in ("mano_world_all_mm", "mano_world_late_mm", "mano_cam_mm", "query_cam_mm", "ate_all_mm", "path_scale_err_pct")
                }
                for m in SCALE_MODES
            }

    # --- Table 5 (P0-1B): Self-Gauging Stratified by Hand Visibility & Subject ---
    p01_vis: dict[str, Any] = {}
    for bucket in ("h0", "h1", "h2", "pre_first_hand", "post_first_hand"):
        p01_vis[bucket] = {}
        for m in SCALE_MODES:
            vs = [r["scale_ablation"][m]["win600"]["vis_stats"][bucket] for r in all_seq_records]
            total_f = sum(int(v["n_frames"]) for v in vs)
            p01_vis[bucket][m] = {
                "total_frames": total_f,
                "ate_mm": _mean_valid([v["ate_mm"] for v in vs]),
                "world_mm": _mean_valid([v.get("world_mm") for v in vs]) if "world_mm" in vs[0] else None,
                "cam_mm": _mean_valid([v.get("cam_mm") for v in vs]) if "cam_mm" in vs[0] else None,
            }

    p01_subjects: dict[str, Any] = {}
    for ds in ("hot3d", "oakink"):
        if ds not in by_ds:
            continue
        sub_map: dict[str, list[dict[str, Any]]] = {}
        for r in by_ds[ds]:
            sub_map.setdefault(r["subject"], []).append(r)
        p01_subjects[ds] = {}
        for subj, srecs in sorted(sub_map.items()):
            p01_subjects[ds][subj] = {
                "n_seqs": len(srecs),
                "gt_bone_len_mm": _mean_valid([r["gt_bone_len_mm"] for r in srecs]),
                **{
                    m: {
                        "s_final": _mean_valid([r["scale_ablation"][m]["win600"]["s_final"] for r in srecs]),
                        "mano_world_all_mm": _mean_valid([r["scale_ablation"][m]["win600"]["mano_world_all_mm"] for r in srecs]),
                        "ate_all_mm": _mean_valid([r["scale_ablation"][m]["win600"]["ate_all_mm"] for r in srecs]),
                        "path_scale_err_pct": _mean_valid([r["scale_ablation"][m]["win600"]["path_scale_err_pct"] for r in srecs]),
                        "query_cam_mm": _mean_valid([r["scale_ablation"][m]["win600"]["query_cam_mm"] for r in srecs]),
                    }
                    for m in SCALE_MODES
                },
            }

    return {
        "train_scale_constant": train_scale_info,
        "p02_unbiased_full_holdout_600f": p02_full_600,
        "p02_revisit_vs_excursion": p02_strat,
        "p02_multiminute_stress": p02_multimin,
        "p01_self_gauging_streaming": p01_stream,
        "p01_self_gauging_by_visibility": p01_vis,
        "p01_self_gauging_by_subject": p01_subjects,
        "p01_self_gauging_clip32_9suites": clip32_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/global/scratch/users/ghr/zqy/fe2_data"))
    ap.add_argument("--ckpt", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_best.pt"))
    ap.add_argument("--mano-dir", type=str, default="/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano")
    ap.add_argument("--out-dir", type=Path, default=Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/p0_eval_s13k"))
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--oakink-max", type=int, default=16)
    ap.add_argument("--train-scale-clips", type=int, default=64)
    ap.add_argument("--clip32-per-suite", type=int, default=16)
    ap.add_argument("--merge", action="store_true", help="Merge shard outputs and compute final p0_summary.json")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        train_scale_info = json.loads((args.out_dir / "train_scale_const.json").read_text())
        clip32_res = json.loads((args.out_dir / "clip32_scale_ablation.json").read_text())
        all_recs: list[dict[str, Any]] = []
        for p in sorted(args.out_dir.glob("shard_*.json")):
            all_recs.extend(json.loads(p.read_text()))
        # Deduplicate by (dataset, unit_id) in deterministic order
        seen: set[tuple[str, str]] = set()
        uniq: list[dict[str, Any]] = []
        for r in sorted(all_recs, key=lambda x: (x["dataset"], x["unit_id"])):
            key = (r["dataset"], r["unit_id"])
            if key not in seen:
                seen.add(key)
                uniq.append(r)
        summary = summarize_results(uniq, train_scale_info, clip32_res)
        (args.out_dir / "p0_all_sequences.json").write_text(json.dumps(uniq, indent=2))
        (args.out_dir / "p0_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[Merge Done] {len(uniq)} sequences -> {args.out_dir / 'p0_summary.json'}", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ckpt_step = int(payload.get("step", -1))
    print(f"[Rank {args.rank}/{args.world_size}] Loaded {args.ckpt} (step={ckpt_step}) on {device}", flush=True)

    model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=args.mano_dir, use_grad_ckpt=False), num_anchor_tubelets=6)
    state_key = "ema" if "ema" in payload else "model"
    model.load_state_dict(payload[state_key], strict=True)
    del payload
    model = model.to(device).eval()
    if device.type == "cuda":
        model.d4rt.encoder.to(torch.bfloat16)
        model.d4rt.decoder.to(torch.bfloat16)

    # Stage 0: Rank 0 computes strict train-split constant scale & writes it for all shards
    train_scale_path = args.out_dir / "train_scale_const.json"
    if args.rank == 0:
        t0 = time.perf_counter()
        train_scale_info = compute_train_scale_constant(
            model, args.data_root, device, num_clips=args.train_scale_clips, seed=12345
        )
        train_scale_info["ckpt_step"] = ckpt_step
        train_scale_info["ckpt_path"] = str(args.ckpt)
        train_scale_path.write_text(json.dumps(train_scale_info, indent=2))
        print(f"[Rank 0] Train-split s_const={train_scale_info['geo_mean']:.4f} (med={train_scale_info['median']:.4f}, std={train_scale_info['std']:.4f}, {time.perf_counter()-t0:.1f}s)", flush=True)

        # Stage 1: Rank 0 also runs the fast 9-suite 32-frame cross-camera/optical-stress scale ablation
        clip32_res = run_clip32_scale_ablation(
            model, args.data_root, s_train_const=train_scale_info["geo_mean"], device=device, clips_per_suite=args.clip32_per_suite
        )
        (args.out_dir / "clip32_scale_ablation.json").write_text(json.dumps(clip32_res, indent=2))
    else:
        while not train_scale_path.exists():
            time.sleep(2.0)
        time.sleep(0.5)
        train_scale_info = json.loads(train_scale_path.read_text())

    s_train_const = float(train_scale_info["geo_mean"])

    # Stage 2: Unbiased Full-Holdout + Multi-Minute Streaming (sharded round-robin across GPUs by length)
    all_items = build_unbiased_sequence_list(args.data_root, oakink_max=args.oakink_max)
    # Sort descending by dataset/uid for balanced shard lengths (round-robin!)
    my_items = [it for idx, it in enumerate(all_items) if (idx % args.world_size) == args.rank]
    print(f"[Rank {args.rank}/{args.world_size}] Assigned {len(my_items)}/{len(all_items)} holdout sequences (s_const={s_train_const:.4f})", flush=True)

    # Quick bit-exactness verification on rank 0's first sequence (first 120 frames)
    verified_equiv = (args.rank != 0)
    shard_records: list[dict[str, Any]] = []

    for i, item in enumerate(my_items):
        ds = item["dataset"]
        uid = item["unit_id"]
        max_f = int(item["max_frames"])
        npz_p = args.data_root / ds / "units" / f"{uid}.npz"
        f_dir = args.data_root / ds / "frames" / uid

        with np.load(npz_p, allow_pickle=False) as z:
            nf = int(z["n"])
            cam_T_all = np.asarray(z["cam_T"], dtype=np.float32)
            cam_valid_all = np.asarray(z["cam_valid"], dtype=bool)
            ok_idx = np.where(cam_valid_all)[0]
            if len(ok_idx) < 200:
                continue
            s0 = int(ok_idx[0])
            s1 = min(nf, s0 + max_f)
            n_even = ((s1 - s0) // 2) * 2
            if n_even < 200:
                continue
            s1_e = s0 + n_even

            K256 = np.asarray(z["K256"], dtype=np.float32)
            aspect = float(z["aspect"]) if "aspect" in z else 1.0
            cam_T = cam_T_all[s0:s1_e]
            cam_valid = cam_valid_all[s0:s1_e]
            J_cam = np.asarray(z["J_cam"][s0:s1_e], dtype=np.float32)
            hand_valid = np.asarray(z["hand_valid"][s0:s1_e], dtype=bool)
            d_pts = np.asarray(z["depth_pts"][s0:s1_e], dtype=np.float32) if "depth_pts" in z else None
            d_val = np.asarray(z["depth_pts_valid"][s0:s1_e], dtype=bool) if "depth_pts_valid" in z else None

        frames = np.stack([_load_rgb(f_dir / f"{fi:05d}.jpg", (256, 256)) for fi in range(s0, s1_e)], axis=0)
        vid_t = torch.from_numpy(frames)

        if not verified_equiv:
            sub_v = vid_t[:120]
            ref_runner = PersistentStaticAnchorStream(model, backend="kv_causal", use_static_anchors=True, device=device)
            ref_out = ref_runner.run_sequence(sub_v, aspect_ratio=aspect)
            chk_out = run_lockstep_scale_stream(
                model, sub_v, aspect_ratio=aspect, s_train_const=s_train_const, device=device, use_static_anchors=True
            )
            diff_T = float(np.abs(ref_out["T_w_cam"].numpy() - chk_out["modes"]["dynamic_mano_full"]["T_w_cam"]).max())
            diff_J = float(np.abs(ref_out["mano_xyz_world"].numpy() - chk_out["modes"]["dynamic_mano_full"]["mano_xyz_world"]).max())
            print(f"[Rank 0 Equiv Check] max|dT|={diff_T:.3e} max|dJ_world|={diff_J:.3e}", flush=True)
            assert diff_T < 5e-4 and diff_J < 5e-4, f"Lockstep replay mismatch: dT={diff_T}, dJ={diff_J}"
            verified_equiv = True

        # 1. Anchor ON (runs all 4 scale modes in exact lockstep + H2O scene depth!)
        out_on = run_lockstep_scale_stream(
            model,
            vid_t,
            aspect_ratio=aspect,
            s_train_const=s_train_const,
            device=device,
            use_static_anchors=True,
            depth_pts=d_pts,
            depth_val=d_val,
            K256=K256,
        )

        # 2. Anchor OFF (for P0-2 unbiased full-holdout & multi-minute anchor ablation)
        out_off = run_lockstep_scale_stream(
            model,
            vid_t,
            aspect_ratio=aspect,
            s_train_const=s_train_const,
            device=device,
            use_static_anchors=False,
        )

        scale_scores: dict[str, Any] = {}
        for m in SCALE_MODES:
            md = out_on["modes"][m]
            scale_scores[m] = {
                "win600": score_stream_window(
                    md["T_w_cam"], md["mano_xyz_cam"], md["query_xyz_cam"], md["s_hist"],
                    cam_T, cam_valid, J_cam, hand_valid, n_limit=600,
                    depth_gt_z=out_on.get("depth_gt_z"), depth_raw_z=out_on.get("depth_raw_z"), depth_frame_idx=out_on.get("depth_frame_idx"),
                ),
                "full": score_stream_window(
                    md["T_w_cam"], md["mano_xyz_cam"], md["query_xyz_cam"], md["s_hist"],
                    cam_T, cam_valid, J_cam, hand_valid, n_limit=None,
                    depth_gt_z=out_on.get("depth_gt_z"), depth_raw_z=out_on.get("depth_raw_z"), depth_frame_idx=out_on.get("depth_frame_idx"),
                ),
            }

        off_md = out_off["modes"]["dynamic_mano_full"]
        off_scores = {
            "win600": score_stream_window(
                off_md["T_w_cam"], off_md["mano_xyz_cam"], off_md["query_xyz_cam"], off_md["s_hist"],
                cam_T, cam_valid, J_cam, hand_valid, n_limit=600,
            ),
            "full": score_stream_window(
                off_md["T_w_cam"], off_md["mano_xyz_cam"], off_md["query_xyz_cam"], off_md["s_hist"],
                cam_T, cam_valid, J_cam, hand_valid, n_limit=None,
            ),
        }

        rec = {
            "dataset": ds,
            "unit_id": uid,
            "subject": _subject_from_uid(ds, uid),
            "num_frames": n_even,
            "fx_gt": round(float(K256[0, 0]), 2),
            "gt_bone_len_mm": round(_gt_mean_bone_length_mm(J_cam, hand_valid), 2),
            "peak_vram_mb": round(out_on["peak_vram_mb"], 1),
            "kv_cache_mb": round(out_on["kv_cache_mb"], 1),
            "n_anchors_promoted": len(out_on["promoted_frames"]),
            "reappear_frac": round(out_on["reappear_frac"], 3),
            "anchor_on_fps": round(out_on["fps"], 2),
            "anchor_off_fps": round(out_off["fps"], 2),
            "anchor_on": scale_scores["dynamic_mano_full"],
            "anchor_off": off_scores,
            "scale_ablation": scale_scores,
        }
        shard_records.append(rec)

        w_on = rec["anchor_on"]["win600"]["mano_world_all_mm"]
        w_off = rec["anchor_off"]["win600"]["mano_world_all_mm"]
        w_const = rec["scale_ablation"]["const_train_mean"]["win600"]["mano_world_all_mm"]
        ate_on = rec["anchor_on"]["full"]["ate_all_mm"]
        ate_off = rec["anchor_off"]["full"]["ate_all_mm"]
        print(
            f"[R{args.rank} {i+1:2d}/{len(my_items)}] {ds}/{uid} ({n_even}f, {out_on['fps']:.1f}fps) | "
            f"600f W(on/off/const)={w_on}/{w_off}/{w_const}mm | full ATE(on/off)={ate_on}/{ate_off}mm | s={rec['anchor_on']['full']['s_final']:.3f}",
            flush=True,
        )

        # Save incremental shard checkpoint every 4 sequences
        if (i + 1) % 4 == 0 or (i + 1) == len(my_items):
            (args.out_dir / f"shard_{args.rank}.json").write_text(json.dumps(shard_records, indent=2))

    (args.out_dir / f"shard_{args.rank}.json").write_text(json.dumps(shard_records, indent=2))
    print(f"[Rank {args.rank}] Finished {len(shard_records)} sequences.", flush=True)


if __name__ == "__main__":
    main()
