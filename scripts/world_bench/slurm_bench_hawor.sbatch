#!/bin/bash
#SBATCH -J wb_hawor
#SBATCH -A co_rllab
#SBATCH -p savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench/logs/hawor_%j.out

set -euo pipefail
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export TORCH_HOME=/tmp/torch_cache_${SLURM_JOB_ID}
export YOLO_CONFIG_DIR=/tmp/yolo_cfg_${SLURM_JOB_ID}
export MPLCONFIGDIR=/tmp/mpl_cfg_${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/xdg_cache_${SLURM_JOB_ID}
mkdir -p "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

HAWOR_SRC=/global/scratch/users/ghr/zqy/third_party_eval/hawor
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
BENCH=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench

# Safely unpack HaWoR prebuilt runtime once per compute node with flock
(
  flock -x 9
  if [ ! -x /tmp/cmp_hawor_rt/env/bin/python ]; then
    echo "[HaWoR] Extracting runtime to /tmp/cmp_hawor_rt ..."
    tar -xf "$HAWOR_SRC/env/hawor_rt_py310_torch1130cu116.tar" -C /tmp
  fi
) 9>/tmp/cmp_hawor_rt.lock

WORK=/tmp/hawor_work_${SLURM_JOB_ID}
mkdir -p "$WORK"
tar -xf "$HAWOR_SRC/env/hawor_code_66c7d41.tar" -C "$WORK"

cd "$WORK/HaWoR"
ln -sfn "$HAWOR_SRC/hf_weights" weights
mkdir -p thirdparty/Metric3D/weights _DATA/data/mano _DATA/data_left/mano_left
ln -sfn "$HAWOR_SRC/hf_weights/external/metric_depth_vit_large_800k.pth" thirdparty/Metric3D/weights/metric_depth_vit_large_800k.pth
ln -sfn "$HAWOR_SRC/mano/MANO_RIGHT.pkl" _DATA/data/mano/MANO_RIGHT.pkl
ln -sfn "$HAWOR_SRC/mano/MANO_LEFT.pkl" _DATA/data_left/mano_left/MANO_LEFT.pkl
if [ ! -f _DATA/data/mano_mean_params.npz ] && [ -f "$HAWOR_SRC/HaWoR/_DATA/data/mano_mean_params.npz" ]; then
  cp "$HAWOR_SRC/HaWoR/_DATA/data/mano_mean_params.npz" _DATA/data/mano_mean_params.npz
fi

export LD_LIBRARY_PATH="/tmp/cmp_hawor_rt/cuda/lib64:/tmp/cmp_hawor_rt/env/lib:${LD_LIBRARY_PATH:-}"
HPY=/tmp/cmp_hawor_rt/env/bin/python

"$HPY" "$REPO/scripts/world_bench/run_hawor.py" \
  --hawor-repo "$WORK/HaWoR" \
  --bench-root "$BENCH" \
  --mode "${HAWOR_MODE:-both}"

rm -rf "$WORK" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

/global/scratch/users/ghr/aadi/envs/avwam/bin/python "$REPO/scripts/world_bench/prepare_and_score.py" --mode score --bench-root "$BENCH"
