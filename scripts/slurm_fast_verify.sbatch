#!/bin/bash
#SBATCH -J gauged4rt_fast
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_gpu
#SBATCH --gres=gpu:A100:8
#SBATCH --cpus-per-task=40
#SBATCH --mem=256G
#SBATCH --time=02:00:00
#SBATCH --exclude=n0284.savio3,n0285.savio3,n0286.savio3,n0259.savio3
#SBATCH --output=/global/scratch/users/ghr/zqy/gauged4rt/runs/fast_verify_v1/slurm_%j.out

set -euo pipefail

export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TMPDIR=/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/inductor
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
TORCHRUN=/global/scratch/users/ghr/aadi/envs/avwam/bin/torchrun
REPO=/global/scratch/users/ghr/zqy/gauged4rt
OUT=/global/scratch/users/ghr/zqy/gauged4rt/runs/fast_verify_v1
mkdir -p "$OUT"

echo "[GaugeD4RT] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date)"
cd "$REPO"

# Fast-Iteration Small-Batch Feasibility Run (micro_batch=2 -> eff_batch=16 across 8xA100, peak VRAM <25GB)
"$TORCHRUN" --standalone --nproc_per_node=8 scripts/train_fast.py \
  --out-dir "$OUT" \
  --steps 600 \
  --micro-batch 2 \
  --accum-steps 1 \
  --lr-backbone 1.5e-5 \
  --lr-new 2.0e-4 \
  --warmup-steps 40 \
  --log-every 10 \
  --eval-every 150 \
  --eval-units 4

echo "[GaugeD4RT] finished at $(date)"
