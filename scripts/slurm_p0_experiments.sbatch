#!/bin/bash
#SBATCH -J soma4d_p0
#SBATCH -A ac_vision
#SBATCH -p savio3_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --array=0-5
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/p0_eval_s13k/slurm_%A_%a.out

set -euo pipefail

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/inductor

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
OUT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/p0_eval_s13k
CKPT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_best.pt
mkdir -p "$OUT"

RANK="${SLURM_ARRAY_TASK_ID:-0}"
echo "[Soma4D-P0 rank=$RANK/6] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date)"
cd "$REPO"

"$PY" scripts/eval_p0_experiments.py \
  --ckpt "$CKPT" \
  --out-dir "$OUT" \
  --rank "$RANK" \
  --world-size 6 \
  --oakink-max 16 \
  --train-scale-clips 64 \
  --clip32-per-suite 16

echo "[Soma4D-P0 rank=$RANK/6] DONE at $(date)"
