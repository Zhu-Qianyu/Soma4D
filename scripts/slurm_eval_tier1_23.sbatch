#!/bin/bash
#SBATCH --job-name=tier1_23
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A100:1
#SBATCH --time=00:45:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_tier1_23/slurm_%j.out
#SBATCH --error=/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_tier1_23/slurm_%j.err

set -eo pipefail
export TORCH_DISABLE_NATIVE_JIT=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID}
export CPATH="/global/scratch/users/ghr/aadi/envs/avwam/include/python3.12:${CPATH:-}"
mkdir -p /global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_tier1_23 "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
cd /global/scratch/users/ghr/zqy/hand_d4rt

/global/scratch/users/ghr/aadi/envs/avwam/bin/python scripts/eval_tier1_23.py \
  --fe2-root /global/scratch/users/ghr/zqy/fe2_data \
  --xperience-dir /global/scratch/users/ghr/zqy/dataset/xperience_sample \
  --ckpt /global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt \
  --mano-dir /global/scratch/users/ghr/zqy/third_party_eval/hawor/mano \
  --out-dir /global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_tier1_23 \
  --hot3d-multimin-k 10
