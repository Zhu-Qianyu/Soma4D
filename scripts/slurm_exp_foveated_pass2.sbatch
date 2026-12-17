#!/bin/bash
#SBATCH -J exp_fov_p2
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:58:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_foveated_pass2/slurm_%j.out
#SBATCH --error=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_foveated_pass2/slurm_%j.out

set -euo pipefail

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_DISABLE_NATIVE_JIT=1
export PYTHONPATH=/global/scratch/users/ghr/zqy/hand_d4rt/src:${PYTHONPATH:-}

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
OUT="$REPO/runs/exp_foveated_pass2"
mkdir -p "$OUT"
cd "$REPO"

echo "[FoveatedPass2] node=$(hostname -s) job=${SLURM_JOB_ID:-local} GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) start=$(date)"

"$PY" "$REPO/scripts/exp_foveated_pass2.py" \
  --data-root /global/scratch/users/ghr/zqy/fe2_data \
  --data-root-384 /global/scratch/users/ghr/zqy/fe2_data_384 \
  --ckpt "$REPO/runs/exp_master_30k/ckpt_latest.pt" \
  --dino-ckpt /global/scratch/users/ghr/cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth \
  --mano-dir /global/scratch/users/ghr/zqy/third_party_eval/hawor/mano \
  --out-dir "$OUT" \
  --steps 3000 \
  --bs 4 \
  --crop-size 168 \
  --eval-clips 8

echo "[FoveatedPass2] finished at $(date)"
