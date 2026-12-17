#!/bin/bash
#SBATCH -J wb_vidihand2
#SBATCH -A ac_vision
#SBATCH -p savio4_gpu
#SBATCH --qos=a5k_gpu4_normal
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench/logs/vidihand2_%j.out

set -euo pipefail
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export HF_HOME=/global/scratch/users/ghr/zqy/third_party_eval/hf_cache
export TORCH_HOME=/tmp/torch_cache_${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/xdg_cache_${SLURM_JOB_ID}
mkdir -p "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME"

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
VDH_REPO=/global/scratch/users/ghr/zqy/third_party_eval/ViDiHand
VDH_DEPS=/global/scratch/users/ghr/zqy/third_party_eval/vidihand2_extra_pkgs
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
BENCH=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench

export PYTHONPATH="${VDH_DEPS}:${PYTHONPATH:-}"

echo "=== Host: $(hostname) | GPU: $(nvidia-smi -i 0 --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true) ==="
echo "=== Running ViDiHand2 (Cal & Blind, resize=480 & 256) ==="
"$PY" "$REPO/scripts/world_bench/run_vidihand2.py" \
  --vidihand-repo "$VDH_REPO" \
  --bench-root "$BENCH" \
  --resizes 480,256 \
  --modes cal,blind

rm -rf "$TORCH_HOME" "$XDG_CACHE_HOME"

echo "=== Scoring Unified World Baseline Benchmark ==="
"$PY" "$REPO/scripts/world_bench/prepare_and_score.py" --mode score --bench-root "$BENCH"
