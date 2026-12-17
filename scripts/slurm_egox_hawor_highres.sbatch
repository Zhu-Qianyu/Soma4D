#!/bin/bash
#SBATCH -J egx150_hi_hwr
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_dev
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=n0284.savio3,n0285.savio3,n0286.savio3,n0259.savio3
#SBATCH --output=/global/scratch/users/ghr/zqy/soma4d_final/runs/eval_egox_clip150/slurm_hawor_hi_%j.out

set -euo pipefail
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export TORCH_HOME=/tmp/torch_cache_${SLURM_JOB_ID}
export YOLO_CONFIG_DIR=/tmp/yolo_cfg_${SLURM_JOB_ID}
export MPLCONFIGDIR=/tmp/mpl_cfg_${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/xdg_cache_${SLURM_JOB_ID}
mkdir -p "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

HAWOR_SRC=/global/scratch/users/ghr/zqy/third_party_eval/hawor
REPO=/global/scratch/users/ghr/zqy/soma4d_final
OUT=/global/scratch/users/ghr/zqy/soma4d_final/runs/eval_egox_clip150
WORK=/tmp/hawor_hi_${SLURM_JOB_ID}
mkdir -p "$WORK" "$OUT"

echo "=== Stage 1: Preparing Native 1280x720 H2O + 960x960 Rectified HOT3D frames ==="
/global/scratch/users/ghr/aadi/envs/avwam/bin/python "$REPO/scripts/eval_egox_hawor_highres.py" \
  --stage prep \
  --tmp-dir "$WORK/frames" \
  --out-dir "$OUT"

(
  flock -x 9
  if [ ! -x /tmp/cmp_hawor_rt/env/bin/python ]; then
    echo "[HaWoR] Extracting runtime to /tmp/cmp_hawor_rt ..."
    tar -xf "$HAWOR_SRC/env/hawor_rt_py310_torch1130cu116.tar" -C /tmp
  fi
) 9>/tmp/cmp_hawor_rt.lock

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

echo "=== Stage 2: Running HaWoR Official Weights on Native High-Res H2O (1280x720) & HOT3D (960x960) ==="
"$HPY" "$REPO/scripts/eval_egox_hawor_highres.py" \
  --stage run \
  --tmp-dir "$WORK/frames" \
  --hawor-repo "$WORK/HaWoR" \
  --datasets "h2o,hot3d" \
  --out-dir "$OUT"

rm -rf "$WORK" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
