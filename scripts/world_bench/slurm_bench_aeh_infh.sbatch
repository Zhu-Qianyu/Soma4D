#!/bin/bash
#SBATCH -J wb_aeh_inf
#SBATCH -A ac_vision
#SBATCH -p savio3_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench/logs/aeh_infh_%j.out

set -euo pipefail
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export TORCH_HOME=/tmp/torch_cache_${SLURM_JOB_ID}
export HF_HOME=/tmp/hf_cache_${SLURM_JOB_ID}
export MPLCONFIGDIR=/tmp/mpl_cfg_${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/xdg_cache_${SLURM_JOB_ID}
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton
mkdir -p "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

AEH_SRC=/global/scratch/users/ghr/zqy/third_party_eval/ace_ego_hand
REPO=/global/scratch/users/ghr/zqy/hand_d4rt
BENCH=/global/scratch/users/ghr/zqy/hand_d4rt/runs/world_baseline_bench

(
  flock -x 9
  if [ ! -x /tmp/cmp_aeh_rt/env/bin/python ]; then
    echo "[AEH] Extracting runtime to /tmp/cmp_aeh_rt ..."
    tar -xf "$AEH_SRC/env/aeh_rt_py310_torch251cu121.tar" -C /tmp
  fi
) 9>/tmp/cmp_aeh_rt.lock

(
  flock -x 8
  if [ ! -x /tmp/cmp_hawor_rt/env/bin/python ]; then
    tar -xf "/global/scratch/users/ghr/zqy/third_party_eval/hawor/env/hawor_rt_py310_torch1130cu116.tar" -C /tmp
  fi
) 8>/tmp/cmp_hawor_rt.lock

APY=/tmp/cmp_aeh_rt/env/bin/python

echo "=== Running ACE-Ego-Hand (K-free & K-given) ==="
"$APY" "$REPO/scripts/world_bench/run_aeh_and_infinihand.py" --runner aeh --bench-root "$BENCH"

echo "=== Running InfiniHand (World-Space Dual-Stream, Cal & Blind) ==="
"$APY" "$REPO/scripts/world_bench/run_aeh_and_infinihand.py" --runner infinihand --bench-root "$BENCH" || \
  /global/scratch/users/ghr/aadi/envs/avwam/bin/python "$REPO/scripts/world_bench/run_aeh_and_infinihand.py" --runner infinihand --bench-root "$BENCH"

rm -rf "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

/global/scratch/users/ghr/aadi/envs/avwam/bin/python "$REPO/scripts/world_bench/prepare_and_score.py" --mode score --bench-root "$BENCH"
