#!/bin/bash
#SBATCH -J s4d_xp5m_3d
#SBATCH -A ac_vision
#SBATCH -p savio4_gpu
#SBATCH --qos=a5k_gpu4_normal
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/global/scratch/users/ghr/zqy/soma4d_final/runs/demo_video/xp5m_3d_%j.out

set -euo pipefail
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
echo "=== Host: $(hostname) | GPU: $(nvidia-smi -i 0 --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true) ==="
"$PY" /global/scratch/users/ghr/zqy/soma4d_final/scripts/export_xperience_5min_html.py
