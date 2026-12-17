#!/bin/bash
#SBATCH -J bench_2d_t
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/bench_dual_teacher_2d/slurm_%j.out

set -euo pipefail
export TMPDIR=/tmp
export HOME=/tmp/home_${SLURM_JOB_ID:-local}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export ULTRALYTICS_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export TORCH_DISABLE_NATIVE_JIT=1
export YOLO_CONFIG_DIR=/tmp/yolo_cfg_${SLURM_JOB_ID:-local}
export MPLCONFIGDIR=/tmp/mpl_cfg_${SLURM_JOB_ID:-local}
export XDG_CACHE_HOME=/global/scratch/users/ghr/zqy/dataset/cache/xdg
mkdir -p "$HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" /global/scratch/users/ghr/zqy/hand_d4rt/runs/bench_dual_teacher_2d

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
AV=/global/scratch/users/ghr/aadi/envs/avwam
OV=/global/scratch/users/ghr/zqy/envs/wilor_overlay
export PYTHONPATH="${AV}/lib64/python3.12/site-packages:${AV}/lib/python3.12/site-packages:${OV}/lib64/python3.12/site-packages:${OV}/lib/python3.12/site-packages:${PYTHONPATH:-}"
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
cd "$REPO"

echo "[Bench2D] node=$(hostname -s) job=${SLURM_JOB_ID:-local} GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) start=$(date)"
"$PY" "$REPO/scripts/bench_dual_teacher_2d.py" \
  --data-root /global/scratch/users/ghr/zqy/fe2_data \
  --max-frames 120
echo "[Bench2D] done $(date)"
