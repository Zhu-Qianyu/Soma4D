#!/bin/bash
#SBATCH -J conv_geom_p4
#SBATCH -A ac_vision
#SBATCH -p savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/global/scratch/users/ghr/zqy/dataset/logs/conv_geom_p4_%j.out

set -euo pipefail
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
REPO=/global/scratch/users/ghr/zqy/hand_d4rt

echo "[conv_geom_p4] start $(date) on $(hostname)"
"$PY" "$REPO/scripts/convert_geom_p4_to_fe2.py" \
  --dataset both \
  --vkitti-raw /global/scratch/users/ghr/zqy/dataset/vkitti2/extracted \
  --arkit-raw /global/scratch/users/ghr/zqy/dataset/arkitscenes/raw_250 \
  --fe2-root /global/scratch/users/ghr/zqy/fe2_data
echo "[conv_geom_p4] done $(date)"
