#!/bin/bash
#SBATCH -J soma4d_100h
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_gpu
#SBATCH --gres=gpu:A100:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=320G
#SBATCH --time=11:58:00
#SBATCH --exclude=n0284.savio3,n0285.savio3,n0286.savio3,n0259.savio3
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_soma4d_100h_v3/slurm_%j.out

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
export XDG_CACHE_HOME=/global/scratch/users/ghr/zqy/dataset/cache/xdg
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
TORCHRUN=/global/scratch/users/ghr/aadi/envs/avwam/bin/torchrun
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
OUT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_soma4d_100h_v3
mkdir -p "$OUT"

echo "[Soma4D-Main-100h-V3] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date)"
cd "$REPO"

# Clean from-scratch large-batch training (eff_batch = 8 GPUs * MB=16 * accum=2 = 256 clips = 8,192 frames/step!)
MB=16
ACCUM=2
echo "[Soma4D-Main-100h-V3] MB=$MB ACCUM=$ACCUM -> eff_batch=$((8 * MB * ACCUM)) clips/step"

if [ ! -f "$OUT/ckpt_latest.pt" ]; then
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/test_v3_2d_pipeline.py
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/smoke_hand_d4rt_master.py
fi

"$TORCHRUN" --standalone --nproc_per_node=8 scripts/train_hand_d4rt_master.py \
  --out-dir "$OUT" \
  --steps 30000 \
  --micro-batch "$MB" \
  --accum-steps "$ACCUM" \
  --num-workers 5 \
  --num-scene-queries 1024 \
  --data-mix v3_pure_ego_100h \
  --color-aug \
  --s-max 1.25 \
  --lr-d4rt 3.0e-5 \
  --lr-hand 4.0e-4 \
  --head-warmup-steps 500 \
  --warmup-steps 1000 \
  --ema-decay 0.999 \
  --log-every 20 \
  --eval-every 1000 \
  --stream-eval-every 2000 \
  --eval-clips 16 \
  --stream-eval-frames 600 \
  --auto-resume \
  --max-wall-hours 11.30

echo "[Soma4D-Main-100h-V3] stage finished at $(date)"
