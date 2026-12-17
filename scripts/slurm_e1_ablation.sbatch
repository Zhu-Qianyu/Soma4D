#!/bin/bash
#SBATCH -J ablat_e1
#SBATCH -A co_rllab
#SBATCH -p savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/ablation_e1/slurm_%j.out

set -euo pipefail
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
mkdir -p "$REPO/runs/ablation_e1"
cd "$REPO"

echo "[Ablation-E1] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date)"
"$PY" scripts/eval_e1_ablations.py \
  --ckpt "$REPO/runs/exp_master_30k/ckpt_latest.pt" \
  --out-dir "$REPO/runs/ablation_e1" \
  --max-seqs 2 \
  --max-frames 600 \
  --depth-clips 16
echo "[Ablation-E1] DONE at $(date)"
