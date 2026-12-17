#!/bin/bash
#SBATCH -J s4d_fin_s2
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:A100:8
#SBATCH --mem=320G
#SBATCH --time=12:00:00
#SBATCH --exclude=n0284.savio3,n0285.savio3,n0286.savio3,n0259.savio3,n0261.savio3
#SBATCH --output=/global/scratch/users/ghr/zqy/soma4d_final/runs/exp_soma4d_final_stage2_5k/slurm_%j.out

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

REPO=/global/scratch/users/ghr/zqy/soma4d_final
OUT_DIR="${OUT_DIR:-${REPO}/runs/exp_soma4d_final_stage2_5k}"
INIT_CKPT="${INIT_CKPT:-/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_latest.pt}"
DATA_MIX="${DATA_MIX:-v3_pure_ego_100h}"
STEPS="${STEPS:-5000}"
mkdir -p "${OUT_DIR}"

export PYTHONPATH="${REPO}/src:${REPO}/scripts:${PYTHONPATH:-}"
TORCHRUN=/global/scratch/users/ghr/aadi/envs/avwam/bin/torchrun

# Auto-detect 40GB vs 80GB A100 VRAM to keep EXACT eff_batch = 128 clips (4,096 frames/step)
GPU_MEM_MB=$(timeout 30 nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits 2>&1 | tr -d ' \r\n' || true)
if ! [[ "${GPU_MEM_MB}" =~ ^[0-9]+$ ]]; then
    echo "[WARN] nvidia-smi returned '${GPU_MEM_MB}' on $(hostname -s); querying via PyTorch..."
    GPU_MEM_MB=$(/global/scratch/users/ghr/aadi/envs/avwam/bin/python -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // (1024*1024))" 2>&1 || true)
fi
if ! [[ "${GPU_MEM_MB}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] GPU detection failed on $(hostname -s): '${GPU_MEM_MB}'" >&2
    exit 1
fi
if [ "${GPU_MEM_MB}" -ge 70000 ]; then
    MB=16
    ACCUM=1
else
    MB=8
    ACCUM=2
fi

echo "[Soma4D-Final-S2] node=$(hostname -s) job=${SLURM_JOB_ID:-local} gpu_mem=${GPU_MEM_MB}MiB | MB=${MB} ACCUM=${ACCUM} (eff_batch=$((8 * MB * ACCUM)))"
echo "[Soma4D-Final-S2] Preset: --final-soma4d (256x256, Zero-MLP Swing-IK, All-32f Block-Causal Decoder, Temporal UV Prop 0.35, NO foveated)"
echo "[Soma4D-Final-S2] INIT_CKPT=${INIT_CKPT} | DATA_MIX=${DATA_MIX} | STEPS=${STEPS} | OUT_DIR=${OUT_DIR} | start=$(date)"

${TORCHRUN} --standalone --nproc_per_node=8 \
    "${REPO}/scripts/train_hand_d4rt_master.py" \
    --final-soma4d \
    --data-root /global/scratch/users/ghr/zqy/fe2_data \
    --mano-dir /global/scratch/users/ghr/zqy/third_party_eval/hawor/mano \
    --out-dir "${OUT_DIR}" \
    --init-from-ckpt "${INIT_CKPT}" \
    --steps "${STEPS}" \
    --micro-batch "${MB}" \
    --accum-steps "${ACCUM}" \
    --num-workers 4 \
    --lr-d4rt 2.0e-5 \
    --lr-hand 3.0e-4 \
    --head-warmup-steps 50 \
    --warmup-steps 200 \
    --ema-decay 0.996 \
    --data-mix "${DATA_MIX}" \
    --color-aug \
    --s-max 1.25 \
    --num-scene-queries 1024 \
    --log-every 20 \
    --eval-every 500 \
    --stream-eval-every 1000 \
    --eval-clips 16 \
    --stream-eval-frames 600 \
    --auto-resume \
    --max-wall-hours 11.35

echo "[Soma4D-Final-S2] segment finished cleanly at $(date)"
