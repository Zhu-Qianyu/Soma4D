#!/bin/bash
#SBATCH -J soma4d_t2_1k
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_lowprio
#SBATCH --gres=gpu:A100:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt_tier2/runs/exp_tier2_ft1k/slurm_%j.out

set -euo pipefail

export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID}
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
TORCHRUN=/global/scratch/users/ghr/aadi/envs/avwam/bin/torchrun
REPO=/global/scratch/users/ghr/zqy/hand_d4rt_tier2
OUT=/global/scratch/users/ghr/zqy/hand_d4rt_tier2/runs/exp_tier2_ft1k
INIT_CKPT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt
mkdir -p "$OUT"

echo "[Soma4D-Tier2-FT1k] node=$(hostname -s) job=${SLURM_JOB_ID:-local} start=$(date)"
cd "$REPO"

# Verified peak VRAM on A100-40GB at MB=8 (+ AdamW) ~29GB / 40GB -> eff_batch=64 across 8xA100 (~6.3s/step -> ~1.8h for 1k steps!)
"$TORCHRUN" --standalone --nproc_per_node=8 scripts/train_hand_d4rt_master.py \
  --out-dir "$OUT" \
  --init-from-ckpt "$INIT_CKPT" \
  --steps 1000 \
  --micro-batch 8 \
  --accum-steps 1 \
  --num-workers 5 \
  --num-scene-queries 1024 \
  --data-mix v2_clean \
  --s-max 1.25 \
  --use-causal-decoder \
  --use-foveated-pass2 \
  --hires-root /global/scratch/users/ghr/zqy/fe2_data_384 \
  --temporal-uv-prop-prob 0.35 \
  --lr-d4rt 1.5e-5 \
  --lr-hand 2.5e-4 \
  --warmup-steps 80 \
  --ema-decay 0.992 \
  --log-every 20 \
  --eval-step0 \
  --eval-every 500 \
  --stream-eval-every 500 \
  --eval-clips 16 \
  --stream-eval-frames 600 \
  --auto-resume \
  --max-wall-hours 5.50

echo "[Soma4D-Tier2-FT1k] finished at $(date)"
