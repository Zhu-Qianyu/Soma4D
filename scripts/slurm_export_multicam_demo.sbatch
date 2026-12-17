#!/bin/bash
#SBATCH -J s4d_mcam_demo
#SBATCH -A ac_vision
#SBATCH -p savio4_gpu
#SBATCH --qos=a5k_gpu4_normal
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=/global/scratch/users/ghr/zqy/soma4d_final/runs/demo_video/multicam_demo_%j.out

set -euo pipefail
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
echo "=== Host: $(hostname) | GPU: $(nvidia-smi -i 0 --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true) ==="
"$PY" /global/scratch/users/ghr/zqy/soma4d_final/scripts/export_multicam_reproj_demo.py
"$PY" /global/scratch/users/ghr/zqy/soma4d_final/scripts/render_multicam_reproj_local.py \
  --npz /global/scratch/users/ghr/zqy/soma4d_final/runs/demo_video/multicam_reproj_s4500.npz \
  --out-mp4 /global/scratch/users/ghr/zqy/soma4d_final/runs/demo_video/soma4d_s4500_multicam_reproj_accel2_demo.mp4 \
  --out-grid /global/scratch/users/ghr/zqy/soma4d_final/runs/demo_video/soma4d_s4500_multicam_reproj_accel2_preview.png \
  --workers 4
