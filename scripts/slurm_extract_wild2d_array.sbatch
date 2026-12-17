#!/bin/bash
#SBATCH -J ext_w2d
#SBATCH -A co_rllab
#SBATCH -p savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --array=0-7
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/global/scratch/users/ghr/zqy/dataset/logs/ext_w2d_%x_%A_%a.out

set -euo pipefail
export TMPDIR=/tmp
export HOME=/tmp/home_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export ULTRALYTICS_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export TORCH_DISABLE_NATIVE_JIT=1
export YOLO_CONFIG_DIR=/tmp/yolo_cfg_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export MPLCONFIGDIR=/tmp/mpl_cfg_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export XDG_CACHE_HOME=/global/scratch/users/ghr/zqy/dataset/cache/xdg
mkdir -p "$HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
AV=/global/scratch/users/ghr/aadi/envs/avwam
OV=/global/scratch/users/ghr/zqy/envs/wilor_overlay
export PYTHONPATH="${AV}/lib64/python3.12/site-packages:${AV}/lib/python3.12/site-packages:${OV}/lib64/python3.12/site-packages:${OV}/lib/python3.12/site-packages:${PYTHONPATH:-}"
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
SOURCE=${EXT_SOURCE:-ego4d}
UID_FILE=${EXT_UID_FILE:-/global/scratch/users/ghr/zqy/dataset/ego4d/lists/soma4d_fho_65h_train.txt}
RAW_ROOT=${EXT_RAW_ROOT:-/global/scratch/users/ghr/zqy/dataset/ego4d}
OUT_DIR=${EXT_OUT_DIR:-/global/scratch/users/ghr/zqy/fe2_data/ego4d_wild2d}
TAU_PX=${EXT_TAU_PX:-3.5}
DET_TH=${EXT_DET_TH:-0.35}
RTM_TH=${EXT_RTM_TH:-0.20}
TARGET_FPS=${EXT_FPS:-15.0}
SHARD=${SLURM_ARRAY_TASK_ID:-0}
NSHARDS=${EXT_NSHARDS:-8}

echo "[ext_w2d] source=${SOURCE} shard=${SHARD}/${NSHARDS} tau=${TAU_PX}px det=${DET_TH} rtm=${RTM_TH} fps=${TARGET_FPS} node=$(hostname -s) GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader) start=$(date)"
cd "$REPO"
"$PY" "$REPO/scripts/extract_wild_2d_consensus.py" \
  --source "$SOURCE" \
  --uid-file "$UID_FILE" \
  --raw-root "$RAW_ROOT" \
  --out-dir "$OUT_DIR" \
  --target-fps "$TARGET_FPS" \
  --tau-px "$TAU_PX" \
  --det-th "$DET_TH" \
  --rtm-th "$RTM_TH" \
  --min-hand-joints 8 \
  --shard-idx "$SHARD" \
  --num-shards "$NSHARDS"
echo "[ext_w2d] shard ${SHARD} done $(date)"
