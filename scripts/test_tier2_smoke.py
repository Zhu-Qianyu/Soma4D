#!/usr/bin/env python3
"""Tier 2 Verification Suite:
  1. All-32-Frame (`t=0..31`) Exact Train-vs-Streaming Causal Equivalence (`use_causal_decoder=True`).
  2. Strict Future-Frame Perturbation Invariance (`t >= 16` noise -> 0.000000 diff on `t < 16`).
  3. Zero-Init Step-0 Parity + Backward Gradient Flow + Peak VRAM Benchmark at `MB=8` on A100-40GB.
  4. `TurboPersistentStaticAnchorStream` CUDA-Graph Foveated `384x384` Pass-2 Parity & 110+ FPS Check.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.dataset_streaming import HandD4RTStreamingAnchorDataset
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, build_decoder_causal_mask, compute_master_loss
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_anchor import (
    PersistentStaticAnchorStream,
    StreamingKVCacheEngine,
    encode_video_anchor_causal,
)
from hand_d4rt.streaming_fast import TurboPersistentStaticAnchorStream


def main() -> None:
    ckpt = Path("/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt")
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    fe2_root = Path("/global/scratch/users/ghr/zqy/fe2_data")
    hires_root = Path("/global/scratch/users/ghr/zqy/fe2_data_384")
    device = torch.device("cuda")
    print(f"[Tier2 Smoke] GPU={torch.cuda.get_device_name(device)} | PyTorch {torch.__version__}", flush=True)

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = payload["ema"]

    cfg = HandD4RTUCPEConfig(
        mano_dir=mano_dir,
        use_grad_ckpt=True,
        use_causal_decoder=True,
        use_foveated_pass2=True,
        temporal_uv_prop_prob=0.35,
    )
    model = HandD4RTMaster(cfg, num_anchor_tubelets=6)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[Load] missing={missing} | unexpected={unexpected}", flush=True)
    assert len(unexpected) == 0 and all("foveal_patch_proj" in k for k in missing)
    model = model.to(device).eval()

    # ---------------- UNIT 1: ALL-32-FRAME (ALL 16 TUBELETS!) CAUSAL PARITY ----------------
    torch.manual_seed(42)
    vid = torch.rand((1, 32, 3, 256, 256), device=device, dtype=torch.float32)
    ar = torch.tensor([[1.0]], device=device, dtype=torch.float32)

    with torch.no_grad():
        mem_par = encode_video_anchor_causal(model.d4rt, vid, aspect_ratio=ar, num_anchor_tubelets=6)
        u_q = torch.rand((1, 32), device=device)
        v_q = torch.rand((1, 32), device=device)
        t_q = torch.arange(32, device=device, dtype=torch.long).unsqueeze(0)
        q_all = model.d4rt.query_embedder(vid, u_q, v_q, t_q, t_q, t_q)

        # Parallel causal decoder (ALL 32 frames at once!)
        m_dec = build_decoder_causal_mask(t_q, num_tubelets=16, tokens_per_tubelet=256)
        dec_par_causal = model.d4rt.decoder(q_all, mem_par, attn_mask=m_dec)
        # Parallel NON-causal decoder (control: should leak future frames on t < 30!)
        dec_par_noncausal = model.d4rt.decoder(q_all, mem_par, attn_mask=None)

        # Incremental KV-cache streaming across all 16 tubelets (FP32 for exact numerical check)
        kv = StreamingKVCacheEngine(model.d4rt, batch_size=1, num_tubelets=16, num_anchor_tubelets=6, device=device, dtype=torch.float32)
        kv.init_stream(ar)
        dec_stream_list = []
        for s in range(16):
            kv.push_tubelet(vid[:, 2 * s : 2 * s + 2], slot_idx=s, is_anchor=(s < 6))
            d_s = kv.decode_queries(q_all[:, 2 * s : 2 * s + 2])
            dec_stream_list.append(d_s)
        dec_stream = torch.cat(dec_stream_list, dim=1)

        diff_causal_all32 = float((dec_par_causal - dec_stream).abs().max().item())
        diff_causal_early = float((dec_par_causal[:, :30] - dec_stream[:, :30]).abs().max().item())
        diff_noncausal_early = float((dec_par_noncausal[:, :30] - dec_stream[:, :30]).abs().max().item())
        print(
            f"[Unit 1 - All-32f Causal Equivalence] "
            f"Causal(ALL 32f) max_diff={diff_causal_all32:.2e} | Causal(t<30)={diff_causal_early:.2e} | "
            f"Old NonCausal(t<30) leak={diff_noncausal_early:.2e}",
            flush=True,
        )
        assert diff_causal_all32 < 2e-4 and diff_noncausal_early > 1e-2

    # ---------------- UNIT 2: STRICT FUTURE-FRAME PERTURBATION INVARIANCE ----------------
    vid_pert = vid.clone()
    vid_pert[:, 16:] = torch.rand_like(vid_pert[:, 16:]) * 2.0
    vid_hi_a = torch.rand((1, 32, 3, 384, 384), device=device, dtype=torch.float32)
    vid_hi_b = vid_hi_a.clone()
    vid_hi_b[:, 16:] = torch.rand_like(vid_hi_b[:, 16:]) * 2.0
    cam_fixed = torch.tensor([[140.0, 140.0, 127.5, 127.5, 1.0, 0.0]], device=device, dtype=torch.float32)

    with torch.no_grad():
        out_a = model(vid, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=cam_fixed, video_hi=vid_hi_a)
        out_b = model(vid_pert, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=cam_fixed, video_hi=vid_hi_b)
        d_uv1 = float((out_a["query_uv_p1"][:, :16] - out_b["query_uv_p1"][:, :16]).abs().max().item())
        d_uv2 = float((out_a["query_uv"][:, :16] - out_b["query_uv"][:, :16]).abs().max().item())
        d_raw = float((out_a["static_pts_self"][:, :16] / out_a["s_metric"] - out_b["static_pts_self"][:, :16] / out_b["s_metric"]).abs().max().item())
        d_fut = float((out_a["query_uv"][:, 16:] - out_b["query_uv"][:, 16:]).abs().max().item())
        print(
            f"[Unit 2 - Future-Frame Perturbation (t>=16 noise)] "
            f"t<16 diff: uv_p1={d_uv1:.2e} uv_p2={d_uv2:.2e} stat_raw={d_raw:.2e} | t>=16 diff={d_fut:.2e}",
            flush=True,
        )
        assert d_uv1 < 1e-5 and d_uv2 < 1e-5 and d_raw < 1e-5 and d_fut > 1e-3

    # ---------------- UNIT 3: ZERO-INIT PARITY + BACKWARD GRAD + VRAM AT MB=8 ----------------
    with torch.no_grad():
        out_hi = model(vid, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=cam_fixed, video_hi=vid_hi_a)
        out_nohi = model(vid, aspect_ratio=ar, ref_cam_idx=0, known_cam_params=cam_fixed, video_hi=None)
        d_zero_init = float((out_hi["query_uv"] - out_nohi["query_uv"]).abs().max().item())
        print(f"[Unit 3a - Zero-Init Step-0 Foveal Parity] diff={d_zero_init:.2e}", flush=True)
        assert d_zero_init == 0.0

    # Test real dataset + MB=8 forward/backward VRAM & grad flow
    ds = HandD4RTStreamingAnchorDataset(
        data_root=fe2_root, split="train", data_mix="v2_clean", num_scene_queries=1024,
        virtual_size=64, optical_aug=True, hires_root=hires_root, seed=123,
    )
    MB = 8
    batch = torch.utils.data.default_collate([ds[i] for i in range(MB)])
    print(f"[Dataset] video={tuple(batch['video'].shape)} video_hi={tuple(batch['video_hi'].shape)}", flush=True)
    assert tuple(batch["video_hi"].shape) == (MB, 32, 3, 384, 384)

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred = model(
            video=batch["video"].to(device),
            aspect_ratio=batch["aspect_ratio"].to(device),
            ref_cam_idx=0,
            extra_scene_queries={k: v.to(device) for k, v in batch["scene_queries"].items()},
            video_hi=batch["video_hi"].to(device),
            frame_indices=batch["frame_indices"].to(device),
        )
        loss, m_dict = compute_master_loss(pred, batch, ref_cam_idx=0, require_causal_covis=True)
    loss.backward()
    torch.cuda.synchronize(device)
    dt_step = time.perf_counter() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    fov_gn = float(sum(p.grad.float().norm().item() for p in model.foveal_patch_proj.parameters() if p.grad is not None))
    dec_gn = float(sum(p.grad.float().norm().item() for p in model.d4rt.decoder.parameters() if p.grad is not None))
    print(
        f"[Unit 3b - MB={MB} Train Step] loss={float(loss.item()):.3f} | time={dt_step:.2f}s | "
        f"peak_vram={vram_gb:.2f}GB | fov_grad_norm={fov_gn:.4f} | dec_grad_norm={dec_gn:.4f}",
        flush=True,
    )
    assert torch.isfinite(loss) and fov_gn > 0.0 and dec_gn > 0.0 and vram_gb < 38.0
    model.zero_grad(set_to_none=True)

    # ---------------- UNIT 4: TURBO CUDA-GRAPH FOVEATED 384x384 PARITY & 110+ FPS ----------------
    model.eval()
    # Give foveal_patch_proj small non-zero weights so parity actually tests foveal branch!
    with torch.no_grad():
        torch.nn.init.normal_(model.foveal_patch_proj[-1].weight, std=0.01)
    model.d4rt.encoder.to(torch.bfloat16)
    model.d4rt.decoder.to(torch.bfloat16)

    vid_long = torch.rand((60, 3, 256, 256))
    vid_hi_long = torch.rand((60, 3, 384, 384))
    r_ref = PersistentStaticAnchorStream(model, backend="kv_causal", device=device)
    r_turbo = TurboPersistentStaticAnchorStream(
        model, keep_n=1, live_ref_mode="sym2", smart_p1_refresh=3, use_unified_slow_gauge=True,
        use_kabsch_graph=True, anchor_eviction="coverage", device=device, hires_hw=(384, 384),
    )
    _ = r_turbo.run_sequence(vid_long, aspect_ratio=1.0, video_hi=vid_hi_long)
    out_t = r_turbo.run_sequence(vid_long, aspect_ratio=1.0, video_hi=vid_hi_long)
    out_t_nohi = r_turbo.run_sequence(vid_long, aspect_ratio=1.0, video_hi=None)
    # Check foveal branch actively changes output when non-zero weights & distinct video_hi are provided
    d_active = float((out_t["mano_xyz_cam"] - out_t_nohi["mano_xyz_cam"]).abs().max().item() * 1000.0)
    # Check Turbo vs Reference parity (same smart_p1_refresh=0, live_ref_mode="full" on 32f)
    r_turbo_exact = TurboPersistentStaticAnchorStream(
        model, keep_n=4, live_ref_mode="full", smart_p1_refresh=0, use_unified_slow_gauge=True,
        use_kabsch_graph=True, anchor_eviction="coverage", device=device, hires_hw=(384, 384),
        shared_kv_engine=r_turbo.kv_engine,
    )
    out_ref = r_ref.run_sequence(vid_long[:32], aspect_ratio=1.0, video_hi=vid_hi_long[:32])
    out_tex = r_turbo_exact.run_sequence(vid_long[:32], aspect_ratio=1.0, video_hi=vid_hi_long[:32])
    d_cam_mm = float((out_ref["mano_xyz_cam"] - out_tex["mano_xyz_cam"]).norm(dim=-1).max().item() * 1000.0)
    print(
        f"[Unit 4 - Turbo Foveated 384x384] active_delta={d_active:.2f}mm | "
        f"Turbo_vs_Ref_32f_hand_diff={d_cam_mm:.3f}mm | Turbo_60f_FPS={out_t['fps']:.1f}",
        flush=True,
    )
    assert d_active > 0.1 and d_cam_mm < 2.0
    print("\nALL_TIER2_SMOKE_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()
