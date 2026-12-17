#!/bin/bash
#SBATCH -J demo_720p
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/demo_720p_mapping/slurm_%j.out

set -euo pipefail

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_DISABLE_NATIVE_JIT=1

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
OUT="$REPO/runs/demo_720p_mapping_p0002"
mkdir -p "$OUT"
cd "$REPO"

echo "[Demo-720p] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date)"

"$PY" scripts/demo_720p_long_mapping.py \
  --ckpt "$REPO/runs/exp_master_30k/ckpt_latest.pt" \
  --seq P0002_65085bfc \
  --n-frames 600 \
  --start-frame -1 \
  --v-crop0 300 \
  --dense-stride 10 \
  --voxel-mm 8.0 \
  --out-dir "$OUT"

echo "[Demo-720p] finished at $(date)"
