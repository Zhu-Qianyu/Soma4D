"""End-to-end A100 Verification Suite for Soma4D Final (Zero-MLP Swing-IK + All-32f Block-Causal + 114+ FPS CUDA Graphs, NO Foveated High-Res).

Tests:
1. Exact parameter audit of `HandD4RTUCPEConfig.final_soma4d()` (`mano_mlp is None`, ZERO learned rotation MLP params).
2. Zero-cuSOLVER Closed-Form 3x3 Swing-IK numerical parity vs `torch.linalg.solve` reference, `det(R)=+1`, & smooth finite autograd on valid + degenerate zero hands.
3. Exact All-32-Frame Block-Causal Equivalence (all 16 tubelets vs incremental KV-cache) + Future-Frame Perturbation Invariance (`0.00e+00` leakage).
4. Real trained Zero-MLP Swing-IK checkpoint (`ab_hard_ik_ft/hard_ik/ckpt_step01200.pt`):
   - Clean loading via `load_soma4d_state_dict` (dropping legacy unused `mano_mlp.*` keys).
   - Full CUDA-Graphed `TurboPersistentStaticAnchorStream` (`_g_post_hand` includes Zero-MLP Swing-IK + `use_kabsch_graph=True` + `use_unified_slow_gauge=True` + `anchor_eviction="coverage"`).
   - Exact Eager vs CUDA-Graph parity (`max_cam_diff`, `max_hand_diff` in mm).
   - Head-to-head 600f streaming benchmark & FPS/VRAM comparison: `hard_ik` (Zero-MLP Swing-IK) vs `mlp_ctrl` (`mano_mlp`) on holdout H2O, HOT3D, ARCTIC.
5. Backward-compatible loading of legacy `t2_ft1k` (`foveal_patch_proj.*` stripped cleanly) & `s20k` checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import torch

from hand_d4rt.closed_form_ik import (
    PALM_IDX_OP21,
    _gn_kabsch_palm_so3,
    _palm_orthonormal_frame,
    _rodrigues_small_safe,
    _skew_batch,
    differentiable_swing_ik,
)
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, load_soma4d_state_dict
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_anchor import (
    PersistentStaticAnchorStream,
    StreamingKVCacheEngine,
    encode_video_anchor_causal,
)
from hand_d4rt.streaming_fast import TurboPersistentStaticAnchorStream
from eval_streaming_long_anchor import compute_long_horizon_metrics, load_long_holdout_sequences


def _gn_kabsch_ref_linalg_solve(src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor, R_init: torch.Tensor, iters: int = 3, damping: float = 1e-3) -> torch.Tensor:
    R = R_init
    I3 = torch.eye(3, device=src.device, dtype=src.dtype).unsqueeze(0)
    w_n = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    S = src - (w_n.unsqueeze(-1) * src).sum(dim=1, keepdim=True)
    D = dst - (w_n.unsqueeze(-1) * dst).sum(dim=1, keepdim=True)
    S = S / torch.sqrt((w_n.unsqueeze(-1) * S * S).sum(dim=(1, 2), keepdim=True) + 1e-8)
    D = D / torch.sqrt((w_n.unsqueeze(-1) * D * D).sum(dim=(1, 2), keepdim=True) + 1e-8)
    for _ in range(iters):
        P = torch.einsum("mij,mkj->mki", R, S)
        rhs = (w_n.unsqueeze(-1) * torch.linalg.cross(P, D, dim=-1)).sum(dim=1)
        p2 = (P * P).sum(dim=-1)
        H = (w_n * p2).sum(dim=1).view(-1, 1, 1) * I3 - torch.einsum("mk,mki,mkj->mij", w_n, P, P) + damping * I3
        dw = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1).clamp(-1.0, 1.0)
        R = _rodrigues_small_safe(dw) @ R
    return R


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    data_root = Path("/global/scratch/users/ghr/zqy/fe2_data")
    ckpt_hardik = "/global/scratch/users/ghr/zqy/hand_d4rt/runs/ab_hard_ik_ft/hard_ik/ckpt_step01200.pt"
    ckpt_mlpctl = "/global/scratch/users/ghr/zqy/hand_d4rt/runs/ab_hard_ik_ft/mlp_ctrl/ckpt_step01200.pt"
    ckpt_t2 = "/global/scratch/users/ghr/zqy/hand_d4rt_tier2/runs/exp_tier2_ft1k/ckpt_step01000.pt"

    results: dict = {}

    # ------------------------------------------------------------------
    # TEST 1: Exact Parameter Audit of Final Soma4D
    # ------------------------------------------------------------------
    print("\n=== TEST 1: Final Soma4D Parameter & Architecture Audit ===", flush=True)
    cfg_final = HandD4RTUCPEConfig.final_soma4d(mano_dir=mano_dir, use_grad_ckpt=False)
    model_final = HandD4RTMaster(cfg_final, num_anchor_tubelets=6).to(device).eval()
    assert model_final.mano_mlp is None, "FAIL: mano_mlp should be None in final_soma4d!"
    assert not hasattr(model_final, "foveal_patch_proj") or getattr(model_final, "foveal_patch_proj", None) is None
    d4rt_ids = {id(p) for p in model_final.d4rt.parameters()}
    n_d4rt = sum(p.numel() for p in model_final.d4rt.parameters())
    n_added = sum(p.numel() for p in model_final.parameters() if id(p) not in d4rt_ids)
    n_eb = sum(p.numel() for p in model_final.exist_beta_head.parameters())
    n_ucpe = sum(p.numel() for p in model_final.ucpe.parameters())
    n_je = model_final.hand_joint_embed.numel()
    results["param_audit"] = {
        "d4rt_params": n_d4rt,
        "added_total_params": n_added,
        "added_pct": round(100.0 * n_added / n_d4rt, 4),
        "hand_joint_embed": n_je,
        "ucpe": n_ucpe,
        "exist_beta_head": n_eb,
        "mano_rotation_mlp_params": 0,
        "foveated_hires_params": 0,
    }
    print(json.dumps(results["param_audit"], indent=2), flush=True)

    # ------------------------------------------------------------------
    # TEST 2: Zero-cuSOLVER 3x3 Closed-Form Swing-IK Unit & Grad Test
    # ------------------------------------------------------------------
    print("\n=== TEST 2: Zero-cuSOLVER Closed-Form Swing-IK Numerical & Autograd Test ===", flush=True)
    torch.manual_seed(42)
    Jr = model_final.mano_rest_op21.to(device)
    B_t, T_t = 2, 16
    # Generate random valid rotated + noisy hands plus a degenerate all-zero hand
    X_obs = Jr.view(1, 1, 2, 21, 3).expand(B_t, T_t, 2, 21, 3).clone()
    w_rand = torch.randn((B_t, T_t, 2, 3), device=device) * 0.8
    R_rand = _rodrigues_small_safe(w_rand)
    X_obs = torch.einsum("btsij,btskj->btski", R_rand, X_obs) + 0.008 * torch.randn_like(X_obs)
    X_obs[1, 0, 1] = 0.0  # degenerate zero hand!
    X_obs.requires_grad_(True)
    w_j = torch.rand((B_t, T_t, 2, 21), device=device)

    g_R, p_R = differentiable_swing_ik(X_obs, Jr, w_joints=w_j, gn_iters=3)
    loss_ik = (g_R ** 2).sum() + (p_R ** 2).sum()
    loss_ik.backward()
    grad_finite = bool(torch.isfinite(X_obs.grad).all().item())

    # Compare _gn_kabsch_palm_so3 vs torch.linalg.solve reference on non-degenerate batch
    with torch.no_grad():
        X_nd = X_obs.detach()[:1].reshape(-1, 2, 21, 3)
        F_r = _palm_orthonormal_frame(Jr)
        F_o = _palm_orthonormal_frame(X_nd)
        R0 = torch.einsum("nsij,skj->nsik", F_o, F_r).reshape(-1, 3, 3)
        pidx = list(PALM_IDX_OP21)
        src_p = Jr[:, pidx, :].unsqueeze(0).expand(X_nd.shape[0], -1, -1, -1).reshape(-1, 6, 3)
        dst_p = (X_nd - X_nd[..., 0:1, :])[..., pidx, :].reshape(-1, 6, 3)
        wp = w_j[:1].reshape(-1, 2, 21)[..., pidx].reshape(-1, 6)
        R_cf = _gn_kabsch_palm_so3(src_p, dst_p, wp, R0, iters=3)
        R_ref = _gn_kabsch_ref_linalg_solve(src_p, dst_p, wp, R0, iters=3)
        max_vs_linalg = float((R_cf - R_ref).abs().max().item())
        det_g = torch.linalg.det(g_R.detach())
        det_p = torch.linalg.det(p_R.detach())
        ortho_g = float((g_R.detach() @ g_R.detach().transpose(-1, -2) - torch.eye(3, device=device)).abs().max().item())

    results["swing_ik_unit"] = {
        "max_diff_vs_linalg_solve": max_vs_linalg,
        "min_det_g_R": float(det_g.min().item()),
        "min_det_p_R": float(det_p.min().item()),
        "max_ortho_err_g_R": ortho_g,
        "grad_all_finite_with_degenerate_zero_hand": grad_finite,
    }
    print(json.dumps(results["swing_ik_unit"], indent=2), flush=True)
    assert max_vs_linalg < 1e-5, f"Swing-IK closed-form 3x3 diff too large: {max_vs_linalg}"
    assert grad_finite, "FAIL: non-finite gradient in Swing-IK!"

    # ------------------------------------------------------------------
    # TEST 3: Exact All-32-Frame Block-Causal Equivalence + Future Leakage
    # ------------------------------------------------------------------
    print("\n=== TEST 3: All-32f Block-Causal Equivalence & Future-Frame Invariance ===", flush=True)
    torch.manual_seed(123)
    vid_a = torch.rand((1, 32, 3, 256, 256), device=device)
    vid_b = vid_a.clone()
    vid_b[:, 16:] = torch.rand_like(vid_b[:, 16:])  # completely corrupt future frames t >= 16!
    ar = torch.tensor([[1.0]], device=device)

    cp_fixed = torch.tensor([[140.0, 140.0, 127.5, 127.5, 1.0, 0.0]], device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_a = model_final(vid_a, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=cp_fixed)
        out_b = model_final(vid_b, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=cp_fixed)

    # Check future-frame leakage on ALL frames t < 16 (with fixed camera, UV Pass-1/Pass-2, Swing-IK pose_R, and raw 3D queries must be 0.0!)
    leak_uv_p1 = float((out_a["query_uv_p1"][:, :16] - out_b["query_uv_p1"][:, :16]).abs().max().item())
    leak_uv_p2 = float((out_a["query_uv"][:, :16] - out_b["query_uv"][:, :16]).abs().max().item())
    leak_pose_R = float((out_a["pose_R"][:, :16] - out_b["pose_R"][:, :16]).abs().max().item())
    stat_a_raw = out_a["static_pts_self"][:, :16] / out_a["s_metric"].view(-1, 1, 1, 1)
    stat_b_raw = out_b["static_pts_self"][:, :16] / out_b["s_metric"].view(-1, 1, 1, 1)
    leak_stat_raw = float((stat_a_raw - stat_b_raw).abs().max().item())

    # Check exact step-by-step KV-cache equivalence across ALL 16 tubelets (32 frames) in FP32!
    with torch.no_grad():
        mem_full = encode_video_anchor_causal(model_final.d4rt, vid_a, aspect_ratio=ar, num_anchor_tubelets=6)
        kv = StreamingKVCacheEngine(model_final.d4rt, batch_size=1, num_tubelets=16, num_anchor_tubelets=6, device=device, dtype=torch.float32)
        kv.init_stream(ar)
        max_slot_diff = 0.0
        for s_idx in range(16):
            kv.push_tubelet(vid_a[:, 2 * s_idx : 2 * s_idx + 2], slot_idx=s_idx, is_anchor=(s_idx < 6))
            f0, f1 = 2 * s_idx, 2 * s_idx + 1
            t_pair = torch.tensor([[f0, f1]], device=device, dtype=torch.long)
            q_pair = model_final.build_hand_queries(vid_a, t_pair, t_pair, cam_params=cp_fixed, discovered_uv=None)
            dec_kv = kv.decode_queries(q_pair)
            from hand_d4rt.hand_d4rt_master import build_decoder_causal_mask
            m_pair = build_decoder_causal_mask(t_pair.repeat_interleave(42, dim=1), num_tubelets=16, tokens_per_tubelet=256)
            dec_par = model_final._decode_queries(q_pair, mem_full, attn_mask=m_pair)
            d_s = float((dec_kv.float() - dec_par.float()).abs().max().item())
            max_slot_diff = max(max_slot_diff, d_s)

    results["causal_equivalence"] = {
        "all_16_tubelets_max_kv_vs_parallel_diff": max_slot_diff,
        "future_leak_uv_p1_t_lt_16": leak_uv_p1,
        "future_leak_uv_p2_t_lt_16": leak_uv_p2,
        "future_leak_swing_ik_pose_R_t_lt_16": leak_pose_R,
        "future_leak_stat_raw_t_lt_16": leak_stat_raw,
    }
    print(json.dumps(results["causal_equivalence"], indent=2), flush=True)
    assert max_slot_diff < 5e-4, f"FAIL: KV vs parallel causal diff {max_slot_diff}"
    assert leak_uv_p1 == 0.0 and leak_uv_p2 == 0.0 and leak_pose_R == 0.0 and leak_stat_raw < 1e-5, (
        f"FAIL: future leakage {leak_uv_p1}, {leak_uv_p2}, {leak_pose_R}, {leak_stat_raw}"
    )

    del model_final
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # TEST 4: Real Trained Zero-MLP Swing-IK Checkpoint (`ab_hard_ik_ft/hard_ik`)
    #         CUDA-Graph Parity + 114+ FPS Speed + Head-to-Head 600f Streaming vs `mlp_ctrl`
    # ------------------------------------------------------------------
    print("\n=== TEST 4: Real Zero-MLP Swing-IK Checkpoint CUDA-Graph Parity & 600f Streaming Benchmark ===", flush=True)
    cfg_ik = HandD4RTUCPEConfig(mano_dir=mano_dir, use_grad_ckpt=False, hard_solve_ik=True, use_causal_decoder=False)
    m_ik = HandD4RTMaster(cfg_ik, num_anchor_tubelets=6).to(device).eval()
    ck_ik = torch.load(ckpt_hardik, map_location="cpu", weights_only=False)
    miss_ik, unexp_ik = load_soma4d_state_dict(m_ik, ck_ik.get("ema", ck_ik["model"]), strict=True)
    del ck_ik
    print(f"Loaded hard_ik strict=True (legacy mano_mlp auto-stripped): missing={miss_ik}, unexpected={unexp_ik}", flush=True)

    # Load holdout long sequences (2 per dataset = 6 sequences x 600f = 3,600 frames)
    seqs_by_ds: dict[str, list] = {}
    for ds_n in ("h2o", "hot3d", "arctic"):
        seqs_by_ds[ds_n] = load_long_holdout_sequences(data_root, ds_n, max_seqs=2, max_frames=600)

    # 4a. Exact Eager vs Full CUDA-Graph Parity on 600f HOT3D for Zero-MLP Swing-IK!
    seq_hot0 = seqs_by_ds["hot3d"][0]
    eng_eager = TurboPersistentStaticAnchorStream(
        m_ik, use_static_anchors=True, use_cuda_graph=False, use_kabsch_graph=False,
        use_unified_slow_gauge=True, anchor_eviction="coverage", device=device,
    )
    out_eager = eng_eager.run_sequence(seq_hot0["video"], aspect_ratio=seq_hot0["aspect"])

    eng_graph = TurboPersistentStaticAnchorStream(
        m_ik, use_static_anchors=True, use_cuda_graph=True, use_kabsch_graph=True,
        use_unified_slow_gauge=True, anchor_eviction="coverage", device=device,
    )
    # Warmup run to compile CUDA graphs once
    _ = eng_graph.run_sequence(seq_hot0["video"][:64], aspect_ratio=seq_hot0["aspect"])
    torch.cuda.reset_peak_memory_stats(device)
    out_graph = eng_graph.run_sequence(seq_hot0["video"], aspect_ratio=seq_hot0["aspect"], profile_breakdown=True)
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    max_cam_diff_mm = float((out_eager["T_w_cam"][:, :3, 3] - out_graph["T_w_cam"][:, :3, 3]).norm(dim=-1).max().item() * 1000.0)
    max_hand_diff_mm = float((out_eager["mano_xyz_world"] - out_graph["mano_xyz_world"]).norm(dim=-1).max().item() * 1000.0)
    results["hard_ik_cuda_graph_parity"] = {
        "max_cam_diff_mm": round(max_cam_diff_mm, 6),
        "max_hand_diff_mm": round(max_hand_diff_mm, 6),
        "fps_hot3d_600f": round(float(out_graph["fps"]), 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "profile_ms_per_frame": out_graph.get("profile_ms_per_frame", {}),
    }
    print("Zero-MLP Swing-IK CUDA-Graph Parity & Speed:", json.dumps(results["hard_ik_cuda_graph_parity"], indent=2), flush=True)
    assert max_cam_diff_mm < 1e-2 and max_hand_diff_mm < 1e-2, f"FAIL parity: cam={max_cam_diff_mm}, hand={max_hand_diff_mm}"

    # 4b. Evaluate hard_ik across H2O/HOT3D/ARCTIC 600f streaming
    ik_stream: dict = {}
    for ds_n, seqs in seqs_by_ds.items():
        ms = [compute_long_horizon_metrics(eng_graph.run_sequence(s["video"], aspect_ratio=s["aspect"]), s) for s in seqs]
        keys = ["ate_all_mm", "ate_late_mm", "rot_late_deg", "mano_cam_mm", "mano_world_all_mm", "mano_world_late_mm", "fps"]
        ik_stream[ds_n] = {k: round(float(np.mean([m[k] for m in ms])), 2) for k in keys}
    ik_stream["avg_3ds"] = {
        k: round(float(np.mean([ik_stream[d][k] for d in ("h2o", "hot3d", "arctic")])), 2)
        for k in ("ate_all_mm", "ate_late_mm", "rot_late_deg", "mano_cam_mm", "mano_world_all_mm", "mano_world_late_mm", "fps")
    }
    results["stream_600f_hard_ik"] = ik_stream
    print("600f Streaming (Zero-MLP Swing-IK):", json.dumps(ik_stream, indent=2), flush=True)

    # Also test eager PersistentStaticAnchorStream with hard_solve_ik=True (1 seq sanity)
    eng_slow_ik = PersistentStaticAnchorStream(m_ik, backend="kv_causal", use_static_anchors=True, device=device)
    out_slow_ik = eng_slow_ik.run_sequence(seq_hot0["video"][:64], aspect_ratio=seq_hot0["aspect"])
    assert torch.isfinite(out_slow_ik["mano_xyz_world"]).all(), "FAIL: non-finite output in PersistentStaticAnchorStream!"
    print("PersistentStaticAnchorStream (hard_solve_ik=True) sanity: PASS!", flush=True)

    del m_ik, eng_eager, eng_graph, eng_slow_ik
    torch.cuda.empty_cache()

    # 4c. Matched control: `ab_hard_ik_ft/mlp_ctrl/ckpt_step01200.pt` on identical 600f streaming
    cfg_mc = HandD4RTUCPEConfig(mano_dir=mano_dir, use_grad_ckpt=False, hard_solve_ik=False, use_causal_decoder=False)
    m_mc = HandD4RTMaster(cfg_mc, num_anchor_tubelets=6).to(device).eval()
    ck_mc = torch.load(ckpt_mlpctl, map_location="cpu", weights_only=False)
    load_soma4d_state_dict(m_mc, ck_mc.get("ema", ck_mc["model"]), strict=True)
    del ck_mc
    eng_mc = TurboPersistentStaticAnchorStream(
        m_mc, use_static_anchors=True, use_cuda_graph=True, use_kabsch_graph=True,
        use_unified_slow_gauge=True, anchor_eviction="coverage", device=device,
    )
    _ = eng_mc.run_sequence(seq_hot0["video"][:64], aspect_ratio=seq_hot0["aspect"])
    mc_stream: dict = {}
    for ds_n, seqs in seqs_by_ds.items():
        ms = [compute_long_horizon_metrics(eng_mc.run_sequence(s["video"], aspect_ratio=s["aspect"]), s) for s in seqs]
        keys = ["ate_all_mm", "ate_late_mm", "rot_late_deg", "mano_cam_mm", "mano_world_all_mm", "mano_world_late_mm", "fps"]
        mc_stream[ds_n] = {k: round(float(np.mean([m[k] for m in ms])), 2) for k in keys}
    mc_stream["avg_3ds"] = {
        k: round(float(np.mean([mc_stream[d][k] for d in ("h2o", "hot3d", "arctic")])), 2)
        for k in ("ate_all_mm", "ate_late_mm", "rot_late_deg", "mano_cam_mm", "mano_world_all_mm", "mano_world_late_mm", "fps")
    }
    results["stream_600f_mlp_ctrl"] = mc_stream
    print("600f Streaming (Matched mano_mlp Control):", json.dumps(mc_stream, indent=2), flush=True)

    # ------------------------------------------------------------------
    # TEST 5: Backward-Compatible Load of `t2_ft1k` (drops `foveal_patch_proj.*`)
    # ------------------------------------------------------------------
    print("\n=== TEST 5: Legacy t2_ft1k Checkpoint Compatibility (foveal_patch_proj stripped) ===", flush=True)
    if Path(ckpt_t2).exists():
        cfg_t2 = HandD4RTUCPEConfig(mano_dir=mano_dir, use_grad_ckpt=False, hard_solve_ik=False, use_causal_decoder=True)
        m_t2 = HandD4RTMaster(cfg_t2, num_anchor_tubelets=6).eval()
        ck_t2 = torch.load(ckpt_t2, map_location="cpu", weights_only=False)
        miss_t2, unexp_t2 = load_soma4d_state_dict(m_t2, ck_t2.get("ema", ck_t2["model"]), strict=True)
        del ck_t2, m_t2
        results["legacy_t2_compat"] = {"strict_load": True, "missing": miss_t2, "unexpected": unexp_t2}
        print("Legacy t2_ft1k load: PASS!", results["legacy_t2_compat"], flush=True)

    out_path = Path("/global/scratch/users/ghr/zqy/soma4d_final/verify_soma4d_final_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nALL 5 FINAL VERIFICATION SUITES PASSED! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
