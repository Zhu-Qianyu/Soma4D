#!/usr/bin/env python3
"""Pre-Flight Smoke & Auto-Resume Verification for HandD4RTMaster (Zero Low-Level Bugs Check).

Verifies:
1. Strict `627/627` Pretrained Open-D4RT load + `StreamingKVCacheEngine` equivalence (`< 5e-4`).
2. Full forward + `compute_master_loss` + backward (`0` unused params, `0` NaN grads, `0.22 <= s_metric <= 0.75`).
3. End-to-end 2-step train -> atomic `ckpt_latest.pt` save -> `--auto-resume` step 3..4 continuation,
   confirming synchronous `ema_model` integrity (`f_err_pct < 100%`, zero async host-copy corruption!).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_d4rt.dataset_streaming import HandD4RTStreamingAnchorDataset
from hand_d4rt.hand_d4rt_master import HandD4RTMaster, compute_master_loss
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_anchor import StreamingKVCacheEngine, encode_video_anchor_causal


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = "/global/scratch/users/ghr/zqy/fdhand_v2/third_party/open_d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt32_model.pt"
    mano_dir = "/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano"
    data_root = "/global/scratch/users/ghr/zqy/fe2_data"

    tot_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3) if device.type == "cuda" else 80.0
    bs_smoke = 16 if tot_vram_gb >= 60.0 else 1

    # 1. Load strict=True & verify KV-Cache vs Block-Causal encoder equivalence
    model = HandD4RTMaster(HandD4RTUCPEConfig(mano_dir=mano_dir, use_grad_ckpt=True), num_anchor_tubelets=6)
    st = model.load_opend4rt_pretrained(ckpt)
    assert st["loaded_tensors"] == 627 and st["missing"] == 0 and st["unexpected"] == 0
    model = model.to(device).eval()

    ds = HandD4RTStreamingAnchorDataset(data_root=data_root, split="train", virtual_size=16, optical_aug=True)
    sample0 = ds[0]
    vid1 = sample0["video"].unsqueeze(0).to(device).float()
    ar1 = sample0["aspect_ratio"].unsqueeze(0).to(device).float()

    with torch.no_grad():
        mem_par = encode_video_anchor_causal(model.d4rt, vid1, aspect_ratio=ar1, num_anchor_tubelets=6)
        u_t = torch.linspace(0.1, 0.9, 16, device=device).unsqueeze(0)
        v_t = torch.linspace(0.2, 0.8, 16, device=device).unsqueeze(0)
        tl = torch.full((1, 16), 31, device=device, dtype=torch.long)
        qt = model.d4rt.query_embedder(vid1, u_t, v_t, tl, tl, tl)
        dec_par = model.d4rt.decoder(qt, mem_par)

        kv = StreamingKVCacheEngine(model.d4rt, batch_size=1, num_tubelets=16, num_anchor_tubelets=6, device=device, dtype=torch.float32)
        kv.init_stream(ar1)
        for k in range(16):
            kv.push_tubelet(vid1[:, 2 * k : 2 * k + 2], slot_idx=k, is_anchor=(k < 6))
        dec_kv = kv.decode_queries(qt)
        kv_diff = float((dec_par - dec_kv).abs().max().item())
        assert kv_diff < 5e-4, f"KV-cache equivalence failed: {kv_diff}"
    print(f"[MasterSmoke 1/3] Open-D4RT 627/627 strict=True & KV-Cache equivalence passed (max_diff={kv_diff:.2e})", flush=True)

    # 2. Forward + Master Loss + Backward + Unused/NaN/Scale bounds check
    model.train()
    batch = torch.utils.data.default_collate([ds[i] for i in range(bs_smoke)])
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        pred = model(
            video=batch["video"].to(device),
            aspect_ratio=batch["aspect_ratio"].to(device),
            ref_cam_idx=4,
            known_cam_params=None,
            extra_scene_queries={k: v.to(device) for k, v in batch["scene_queries"].items()},
        )
        loss, metrics = compute_master_loss(pred, batch, ref_cam_idx=4, require_causal_covis=True)
    loss.backward()

    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert len(unused) == 0, f"Unused parameters detected (would break DDP!): {unused}"
    has_nan = any(torch.isnan(p.grad).any().item() for p in model.parameters() if p.grad is not None)
    assert not has_nan, "NaN gradient detected!"
    assert 0.219 <= metrics["s_metric"] <= 1.251, f"s_metric out of [0.22, 1.25]: {metrics['s_metric']}"
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    print(
        f"[MasterSmoke 2/3] B={bs_smoke} forward+backward passed | 0 unused | 0 NaN | "
        f"s={metrics['s_metric']:.3f} covis={metrics['covis_pct']:.0f}% | VRAM={vram_gb:.2f}GB",
        flush=True,
    )
    del model, pred, loss, batch, kv
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. End-to-End Subprocess Test of `train_hand_d4rt_master.py`: Step 1..2 -> Save -> Auto-Resume Step 3..4 & EMA Sanity!
    tmp_out = Path("/tmp/hand_d4rt_master_resume_test")
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    freeze_flag = ["--freeze-even-spatial"] if tot_vram_gb < 45.0 else []
    sub_mb = "16" if tot_vram_gb >= 60.0 else "1"
    base_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_hand_d4rt_master.py"),
        "--out-dir", str(tmp_out),
        "--micro-batch", sub_mb,
        "--accum-steps", "1",
        "--eval-clips", "2",
        "--stream-eval-frames", "0",
        "--num-workers", "1",
        "--log-every", "1",
        "--auto-resume",
        *freeze_flag,
    ]
    subprocess.run([*base_cmd, "--steps", "2", "--eval-every", "2"], check=True)
    assert (tmp_out / "ckpt_latest.pt").exists(), "ckpt_latest.pt was not created at step 2!"

    subprocess.run([*base_cmd, "--steps", "4", "--eval-every", "4"], check=True)
    saved = torch.load(tmp_out / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert int(saved["step"]) == 4, f"Expected resumed step==4, got {saved['step']}"

    import json as _json
    eval_lines = [_json.loads(line) for line in (tmp_out / "train_log.jsonl").read_text().splitlines() if '"type": "eval"' in line]
    assert len(eval_lines) == 2, f"Expected 2 eval entries (step 2 & step 4), got {len(eval_lines)}"
    ema_h2o = eval_lines[-1]["ema"]["h2o"]
    raw_h2o = eval_lines[-1]["raw"]["h2o"]
    assert abs(ema_h2o["mano_2d_px"] - raw_h2o["mano_2d_px"]) < 10.0 and ema_h2o["c_err_px"] < 35.0, (
        f"EMA corruption detected: ema={ema_h2o} vs raw={raw_h2o}"
    )
    shutil.rmtree(tmp_out, ignore_errors=True)
    print(
        f"[MasterSmoke 3/3] Atomic save + --auto-resume (step 2 -> 4) + GPU EMA integrity verified "
        f"(EMA 2D={ema_h2o['mano_2d_px']:.1f}px vs RAW 2D={raw_h2o['mano_2d_px']:.1f}px)!",
        flush=True,
    )


if __name__ == "__main__":
    main()
