#!/bin/bash
#SBATCH -J hand_d4rt_v1_10k
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_gpu
#SBATCH --gres=gpu:A100:8
#SBATCH --cpus-per-task=40
#SBATCH --mem=256G
#SBATCH --time=11:59:00
#SBATCH --exclude=n0284.savio3,n0285.savio3,n0286.savio3,n0259.savio3
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp3_v1_10k/slurm_%j.out

set -euo pipefail

export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/inductor
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
TORCHRUN=/global/scratch/users/ghr/aadi/envs/avwam/bin/torchrun
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
OUT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp3_v1_10k
mkdir -p "$OUT"

echo "[HandD4RT-V1-10k] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date)"
cd "$REPO"

CUDA_VISIBLE_DEVICES=0 "$PY" scripts/smoke_hand_d4rt.py

"$TORCHRUN" --standalone --nproc_per_node=8 scripts/train_hand_d4rt.py \
  --out-dir "$OUT" \
  --steps 10000 \
  --micro-batch 2 \
  --accum-steps 1 \
  --lr-d4rt 2.0e-5 \
  --lr-hand 2.5e-4 \
  --warmup-steps 150 \
  --ema-decay 0.998 \
  --log-every 20 \
  --eval-every 500 \
  --eval-clips 16

echo "[HandD4RT-V1-10k] finished at $(date)"
