#!/bin/bash
#SBATCH -J egx150_s4d
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=n0284.savio3,n0285.savio3,n0286.savio3,n0259.savio3
#SBATCH --output=/global/scratch/users/ghr/zqy/soma4d_final/runs/eval_egox_clip150/slurm_soma4d_%j.out

set -euo pipefail
export PYTHONUNBUFFERED=1
PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/soma4d_final
OUT=/global/scratch/users/ghr/zqy/soma4d_final/runs/eval_egox_clip150
mkdir -p "$OUT"

echo "=== [1/2] Soma4D-Final Stage-2 latest EMA (h2o + arctic + hot3d full paper.json) ==="
"$PY" "$REPO/scripts/eval_egox_clip150_soma4d.py" \
  --ckpt "$REPO/runs/exp_soma4d_final_stage2_5k/ckpt_latest.pt" \
  --tag "soma4d_fin_latest_ema" \
  --datasets "h2o,arctic,hot3d" \
  --out-dir "$OUT"

echo "=== [2/2] Legacy s26k EMA (calib subset first for fast direct comparison, then full) ==="
"$PY" "$REPO/scripts/eval_egox_clip150_soma4d.py" \
  --ckpt "/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_latest.pt" \
  --tag "soma4d_s26k_ema" \
  --datasets "h2o,arctic,hot3d" \
  --out-dir "$OUT"
