#!/bin/bash
#SBATCH --job-name=evict_kc
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A100:1
#SBATCH --time=00:20:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_tier1_23/slurm_kc_%j.out
#SBATCH --error=/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_tier1_23/slurm_kc_%j.err

set -eo pipefail
export TORCH_DISABLE_NATIVE_JIT=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID}
export CPATH="/global/scratch/users/ghr/aadi/envs/avwam/include/python3.12:${CPATH:-}"
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
cd /global/scratch/users/ghr/zqy/hand_d4rt

/global/scratch/users/ghr/aadi/envs/avwam/bin/python scripts/eval_eviction_kcenter.py
