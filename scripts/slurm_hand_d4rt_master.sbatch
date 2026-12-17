#!/bin/bash
#SBATCH -J hd4rt_30k
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_gpu
#SBATCH --gres=gpu:A100:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=320G
#SBATCH --time=11:58:00
#SBATCH --exclude=n0284.savio3,n0285.savio3,n0286.savio3,n0259.savio3
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/slurm_%j.out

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

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
TORCHRUN=/global/scratch/users/ghr/aadi/envs/avwam/bin/torchrun
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
OUT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k
mkdir -p "$OUT"

echo "[HandD4RT-Master-30k] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date)"
cd "$REPO"

# Verified post-AdamW + GPU-EMA VRAM at micro_batch=16 is 44.5GB / 79.2GB across 8xA100
MB=16
echo "[HandD4RT-Master-30k] Using verified packed micro_batch=$MB (eff_batch=$((8 * MB)) across 8xA100)"

# Run fast smoke check only on initial launch before ckpt_latest.pt exists
if [ ! -f "$OUT/ckpt_latest.pt" ]; then
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/smoke_hand_d4rt_master.py
fi

"$TORCHRUN" --standalone --nproc_per_node=8 scripts/train_hand_d4rt_master.py \
  --out-dir "$OUT" \
  --steps 30000 \
  --micro-batch "$MB" \
  --accum-steps 1 \
  --num-workers 5 \
  --num-scene-queries 1024 \
  --data-mix v2_clean \
  --s-max 1.25 \
  --lr-d4rt 3.0e-5 \
  --lr-hand 3.5e-4 \
  --warmup-steps 500 \
  --ema-decay 0.998 \
  --log-every 20 \
  --eval-every 1000 \
  --stream-eval-every 2000 \
  --eval-clips 16 \
  --stream-eval-frames 600 \
  --auto-resume \
  --max-wall-hours 11.30

echo "[HandD4RT-Master-30k] stage finished at $(date)"
