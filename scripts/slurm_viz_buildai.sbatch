#!/bin/bash
#SBATCH -J viz_buildai
#SBATCH -A co_rllab
#SBATCH -p savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/viz_buildai_wild/viz_%j.out

set -euo pipefail
export TMPDIR=/tmp
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton
export PYTHONUNBUFFERED=1

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
mkdir -p "$REPO/runs/viz_buildai_wild"
cd "$REPO"

"$PY" scripts/viz_buildai_wild.py \
  --ckpt "$REPO/runs/exp_master_30k/ckpt_latest.pt" \
  --out-dir "$REPO/runs/viz_buildai_wild"
