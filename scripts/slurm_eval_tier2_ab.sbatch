#!/bin/bash
#SBATCH -J eval_t2_ab
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A100:1
#SBATCH --time=01:00:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt_tier2/runs/exp_tier2_ft1k/slurm_eval_ab_%j.out
#SBATCH --error=/global/scratch/users/ghr/zqy/hand_d4rt_tier2/runs/exp_tier2_ft1k/slurm_eval_ab_%j.err

set -eo pipefail
export TORCH_DISABLE_NATIVE_JIT=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID}
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
cd /global/scratch/users/ghr/zqy/hand_d4rt_tier2

/global/scratch/users/ghr/aadi/envs/avwam/bin/python scripts/eval_tier2_ab.py
