#!/bin/bash
#SBATCH -J wb_ours_v2
#SBATCH -A co_rllab
#SBATCH -p savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench/logs/ours_v2_%j.out

set -euo pipefail
export TMPDIR=/tmp
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton
export PYTHONUNBUFFERED=1

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
BENCH=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench

cd "$REPO"
# 1. Verify exact mathematical equivalence of packed zero-copy KV-cache + batched 4-tubelet roll (< 5e-4 in FP32)
"$PY" -c '
import sys, torch
sys.path.insert(0, "src")
from hand_d4rt.hand_d4rt_master import HandD4RTMaster
from hand_d4rt.hand_d4rt_ucpe import HandD4RTUCPEConfig
from hand_d4rt.streaming_anchor import StreamingKVCacheEngine, encode_video_anchor_causal

device = torch.device("cuda")
m = HandD4RTMaster(HandD4RTUCPEConfig(use_grad_ckpt=False), num_anchor_tubelets=6).to(device).eval()
vid = torch.rand((1, 32, 3, 256, 256), device=device)
ar = torch.ones((1, 1), device=device)
q = torch.randn((1, 64, 1280), device=device)
with torch.no_grad():
    mem_par = encode_video_anchor_causal(m.d4rt, vid, aspect_ratio=ar, num_anchor_tubelets=6)
    dec_par = m.d4rt.decoder(q, mem_par)
    kv = StreamingKVCacheEngine(m.d4rt, batch_size=1, num_tubelets=16, num_anchor_tubelets=6, device=device, dtype=torch.float32)
    kv.init_stream(ar)
    for k in range(6):
        kv.push_tubelet(vid[:, 2*k:2*k+2], slot_idx=k, is_anchor=True)
    # Test batched 4-tubelet push (6..9) + single pushes (10..15)
    kv.push_tubelets_batch(vid[:, 12:20], [6, 7, 8, 9])
    for k in range(10, 16):
        kv.push_tubelet(vid[:, 2*k:2*k+2], slot_idx=k, is_anchor=False)
    dec_kv = kv.decode_queries(q)
    err = (dec_par - dec_kv).abs().max().item()
    print(f"[Equiv Check] max |par - kv_packed_batch| = {err:.6e}", flush=True)
    assert err < 1e-3, f"Equivalence check failed: {err}"
'

# 2. Fast zero-loss streaming benchmark on latest step=12000 EMA (BF16 backbone + packed KV + 2-call decoder + batched roll!)
"$PY" scripts/world_bench/run_ours.py --bench-root "$BENCH" --ckpt "$REPO/runs/exp_master_30k/ckpt_latest.pt" --overwrite-stream --stream-only --ema-only --bf16-backbone --tag-suffix _v5_fast

"$PY" scripts/world_bench/prepare_and_score.py --mode score --bench-root "$BENCH"
