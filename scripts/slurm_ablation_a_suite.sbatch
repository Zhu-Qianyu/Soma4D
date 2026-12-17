#!/bin/bash
#SBATCH -J ablat_A
#SBATCH -A co_rllab
#SBATCH -p savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --gres=gpu:A5000:4
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/ablations_2k_v2/slurm_%A_%a.out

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

TORCHRUN=/global/scratch/users/ghr/aadi/envs/avwam/bin/torchrun
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
BASE_OUT="$REPO/runs/ablations_2k_v2"
mkdir -p "$BASE_OUT"
cd "$REPO"

IDX="${SLURM_ARRAY_TASK_ID:-0}"
case "$IDX" in
  0)
    NAME="A0_full"
    EXTRA_FLAGS=""
    ;;
  1)
    NAME="A1_direct_mano"
    EXTRA_FLAGS="--direct-mano-reg"
    ;;
  2)
    NAME="A2_no_pass2_patch"
    EXTRA_FLAGS="--no-pass2-patch"
    ;;
  3)
    NAME="A3_pinhole_no_ucpe"
    EXTRA_FLAGS="--no-ucpe-rays --pinhole-only-cam"
    ;;
  *)
    echo "Invalid array id: $IDX"
    exit 1
    ;;
esac

OUT="$BASE_OUT/$NAME"
mkdir -p "$OUT"
echo "[Ablation-$NAME] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date) flags='$EXTRA_FLAGS'"

# 100% controlled 2,000-step cold-start ablation across all 4 variants (TOP-PRIORITY NON-PREEMPTIBLE rail_gpu4_high):
# Identical 4xA5000 (MB=1, accum=6 -> eff_batch=24, CPU-EMA, ~20GB/24GB VRAM), identical v1_core mix & s_max=0.75!
"$TORCHRUN" --standalone --nproc_per_node=4 scripts/train_hand_d4rt_master.py \
  --out-dir "$OUT" \
  --steps 2000 \
  --micro-batch 1 \
  --accum-steps 6 \
  --num-workers 2 \
  --num-scene-queries 256 \
  --data-mix v1_core \
  --s-max 0.75 \
  --freeze-even-spatial \
  --lr-d4rt 2.0e-5 \
  --lr-hand 2.5e-4 \
  --warmup-steps 150 \
  --ema-decay 0.995 \
  --log-every 20 \
  --eval-every 500 \
  --eval-clips 16 \
  --stream-eval-frames 0 \
  --auto-resume \
  --max-wall-hours 11.40 \
  $EXTRA_FLAGS

echo "[Ablation-$NAME] DONE at $(date)"
