#!/bin/bash
#SBATCH -J wb_ours
#SBATCH -A co_rllab
#SBATCH -p savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench/logs/ours_%j.out

set -euo pipefail
export TMPDIR=/tmp
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton
export PYTHONUNBUFFERED=1

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
BENCH=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench

cd "$REPO"
"$PY" scripts/world_bench/run_ours.py --bench-root "$BENCH" --ckpt "$REPO/runs/exp_master_30k/ckpt_step10000.pt" --overwrite-stream
"$PY" scripts/world_bench/prepare_and_score.py --mode score --bench-root "$BENCH"
