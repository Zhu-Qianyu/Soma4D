#!/bin/bash
#SBATCH --job-name=ultralong_5m
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A100:1
#SBATCH --time=00:55:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_ultralong_minutes/slurm_%j.out
#SBATCH --error=/global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_ultralong_minutes/slurm_%j.err

set -eo pipefail
mkdir -p /global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_ultralong_minutes
cd /global/scratch/users/ghr/zqy/hand_d4rt

/global/scratch/users/ghr/aadi/envs/avwam/bin/python scripts/eval_ultralong_minutes.py \
  --xperience-dir /global/scratch/users/ghr/zqy/dataset/xperience_sample \
  --fe2-root /global/scratch/users/ghr/zqy/fe2_data \
  --ckpt /global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt \
  --mano-dir /global/scratch/users/ghr/zqy/third_party_eval/hawor/mano \
  --out-dir /global/scratch/users/ghr/zqy/hand_d4rt/runs/eval_ultralong_minutes
