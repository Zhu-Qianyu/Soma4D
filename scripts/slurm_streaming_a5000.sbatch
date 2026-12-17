#!/bin/bash
#SBATCH -J stream_anc
#SBATCH -A co_rllab
#SBATCH -p savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A5000:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp5_causal_stream_anchor/slurm_%j.out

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
OUT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp5_causal_stream_anchor
mkdir -p "$OUT"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$((24500 + (SLURM_JOB_ID % 1000)))

echo "[HandD4RT-CausalStream] nodes=$SLURM_JOB_NODELIST master=$MASTER_ADDR:$MASTER_PORT job=$SLURM_JOB_ID start=$(date)"
cd "$REPO"

srun --ntasks=2 --ntasks-per-node=1 "$TORCHRUN" \
  --nnodes=2 \
  --nproc_per_node=2 \
  --rdzv_id="$SLURM_JOB_ID" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
  scripts/train_streaming_causal.py \
  --out-dir "$OUT" \
  --steps 2400 \
  --micro-batch 1 \
  --accum-steps 4 \
  --num-workers 2 \
  --lr-d4rt 1.5e-5 \
  --lr-hand 1.5e-4 \
  --warmup-steps 60 \
  --eval-every 400 \
  --eval-frames 500

echo "[HandD4RT-CausalStream] finished at $(date)"
