#!/bin/bash
#SBATCH -J arkit80_dl
#SBATCH -A ac_vision
#SBATCH -p savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --array=0-7
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/global/scratch/users/ghr/zqy/dataset/logs/arkit80_%A_%a.out

set -euo pipefail
SHARD=${SLURM_ARRAY_TASK_ID:-0}
NSHARDS=8
MAX_SCANS=80
SRC_CSV=/global/scratch/users/ghr/zqy/dataset/arkitscenes/arkit_250_train.csv
SHARD_CSV=/tmp/arkit_shard_${SLURM_ARRAY_JOB_ID}_${SHARD}.csv

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
"$PY" - "$SRC_CSV" "$SHARD_CSV" "$SHARD" "$NSHARDS" "$MAX_SCANS" << 'PY'
import sys
from pathlib import Path

src, dst, shard, nshards, max_n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
lines = [l for l in src.read_text().splitlines() if l.strip()]
header, rows = lines[0], lines[1 : 1 + max_n]
picked = [rows[i] for i in range(shard, len(rows), nshards)]
dst.write_text("\n".join([header] + picked) + "\n")
print(f"[arkit80 shard {shard}/{nshards}] wrote {len(picked)} scans to {dst}", flush=True)
PY

cd /global/scratch/users/ghr/zqy/dataset/arkitscenes/ARKitScenes
"$PY" download_data.py raw \
  --download_dir /global/scratch/users/ghr/zqy/dataset/arkitscenes/raw_250 \
  --video_id_csv "$SHARD_CSV" \
  --raw_dataset_assets lowres_wide lowres_depth lowres_wide_intrinsics lowres_wide.traj

echo "[arkit80 shard ${SHARD}] finished $(date)"
