#!/bin/bash
#SBATCH --job-name=viz_mp_bai
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A100:1
#SBATCH --time=00:45:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/viz_buildai_multiperson/slurm_%j.out
#SBATCH --error=/global/scratch/users/ghr/zqy/hand_d4rt/runs/viz_buildai_multiperson/slurm_%j.err

set -eo pipefail
mkdir -p /global/scratch/users/ghr/zqy/hand_d4rt/runs/viz_buildai_multiperson
cd /global/scratch/users/ghr/zqy/hand_d4rt

/global/scratch/users/ghr/aadi/envs/avwam/bin/python scripts/viz_buildai_multiperson.py \
  --mp4 /global/scratch/users/ghr/zqy/dataset/buildai_sample/readme_sample.mp4 \
  --ckpt /global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt \
  --mano-dir /global/scratch/users/ghr/zqy/third_party_eval/hawor/mano \
  --out-dir /global/scratch/users/ghr/zqy/hand_d4rt/runs/viz_buildai_multiperson
