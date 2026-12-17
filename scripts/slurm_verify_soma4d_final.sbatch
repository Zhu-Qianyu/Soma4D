#!/bin/bash
#SBATCH -J s4d_fin_ver
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A100:1
#SBATCH --time=00:45:00
#SBATCH --output=/global/scratch/users/ghr/zqy/soma4d_final/slurm_verify_%j.out

set -euo pipefail
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp
export TORCH_DISABLE_NATIVE_JIT=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID}
export CPATH="/global/scratch/users/ghr/aadi/envs/avwam/include/python3.12:${CPATH:-}"
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

export PYTHONPATH="/global/scratch/users/ghr/zqy/soma4d_final/src:/global/scratch/users/ghr/zqy/soma4d_final/scripts:${PYTHONPATH:-}"
/global/scratch/users/ghr/aadi/envs/avwam/bin/python -u /global/scratch/users/ghr/zqy/soma4d_final/scripts/verify_soma4d_final.py
