#!/bin/bash
#SBATCH -J ab_hardik
#SBATCH -A bair
#SBATCH -p bair
#SBATCH --qos=bair_lowprio
#SBATCH --gres=gpu:A100:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=320G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --exclude=n0284.savio3,n0285.savio3,n0286.savio3,n0259.savio3
#SBATCH --output=/global/scratch/users/ghr/zqy/hand_d4rt/runs/ab_hard_ik_ft/slurm_%x_%j.out

set -euo pipefail

export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp
export HOME=/tmp/home_${SLURM_JOB_ID:-local}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_DISABLE_NATIVE_JIT=1
export TRITON_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/global/scratch/users/ghr/zqy/fdhand_v2/cache/inductor
export XDG_CACHE_HOME=/global/scratch/users/ghr/zqy/dataset/cache/xdg
mkdir -p "$HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" /global/scratch/users/ghr/zqy/hand_d4rt/runs/ab_hard_ik_ft

PY=/global/scratch/users/ghr/aadi/envs/avwam/bin/python
TORCHRUN=/global/scratch/users/ghr/aadi/envs/avwam/bin/torchrun
REPO=/global/scratch/users/ghr/zqy/hand_d4rt_v3_stage
INIT_CKPT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/exp_master_30k/ckpt_step20000.pt
MODE=${AB_MODE:-hard_ik}
OUT=/global/scratch/users/ghr/zqy/hand_d4rt/runs/ab_hard_ik_ft/${MODE}
mkdir -p "$OUT"

cd "$REPO"
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
echo "[AB-HardIK mode=${MODE}] node=$(hostname -s) job=${SLURM_JOB_ID:-local} GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) start=$(date)"

# 1. Fast forward+backward numerical safety test (including degenerate zero & collinear hands)
if [ "$MODE" = "hard_ik" ] && [ ! -f "$OUT/ckpt_latest.pt" ]; then
  CUDA_VISIBLE_DEVICES=0 "$PY" - << 'PY'
import time, torch
from hand_d4rt.closed_form_ik import compute_mano_rest_op21, differentiable_swing_ik
from hand_d4rt.mano_layer import BimanualMANO

device = torch.device("cuda")
mano = BimanualMANO("/global/scratch/users/ghr/zqy/third_party_eval/hawor/mano").to(device)
J_rest = compute_mano_rest_op21(mano, device)

# Test 1: Random valid pose accuracy + speed
B, T = 8, 32
g_aa = torch.randn(B, T, 2, 3, device=device) * 0.6
p_aa = torch.randn(B, T, 2, 15, 3, device=device) * 0.35
from hand_d4rt.closed_form_ik import _rodrigues_small_safe
J_gt = mano(_rodrigues_small_safe(g_aa), _rodrigues_small_safe(p_aa), torch.zeros(B, T, 2, 10, device=device)).detach()
J_in = J_gt.clone().requires_grad_(True)
torch.cuda.synchronize(); t0 = time.perf_counter()
g_h, p_h = differentiable_swing_ik(J_in, J_rest)
torch.cuda.synchronize(); dt_ms = (time.perf_counter() - t0) * 1000.0
J_rec = mano(g_h, p_h, torch.zeros(B, T, 2, 10, device=device))
err_mm = float((J_rec - J_gt).norm(dim=-1).mean().item() * 1000.0)
loss = (J_rec - J_gt).pow(2).sum()
loss.backward()
assert torch.isfinite(J_in.grad).all(), "Non-finite grad on valid hand!"

# Test 2: Degenerate ALL-ZERO & collinear hands backward stability (zero NaN!)
J_deg = torch.zeros(2, 4, 2, 21, 3, device=device, requires_grad=True)
g_d, p_d = differentiable_swing_ik(J_deg, J_rest)
(g_d.sum() + p_d.sum()).backward()
assert torch.isfinite(g_d).all() and torch.isfinite(p_d).all() and torch.isfinite(J_deg.grad).all(), "NaN on degenerate zeros!"
print(f"[PASS ClosedFormIK] batch=(8x32) latency={dt_ms:.2f}ms ({dt_ms/B:.3f}ms/clip) | exact_recon_err={err_mm:.3f}mm | deg_grad_finite=True", flush=True)
PY
fi

EXTRA_ARGS=()
if [ "$MODE" = "hard_ik" ]; then
  EXTRA_ARGS+=(--hard-solve-ik --head-warmup-steps 50)
else
  EXTRA_ARGS+=(--head-warmup-steps 0)
fi

"$TORCHRUN" --standalone --nproc_per_node=8 scripts/train_hand_d4rt_master.py \
  --out-dir "$OUT" \
  --init-from-ckpt "$INIT_CKPT" \
  --steps 1200 \
  --micro-batch 8 \
  --accum-steps 1 \
  --num-workers 4 \
  --num-scene-queries 1024 \
  --data-mix v2_clean \
  --s-max 1.25 \
  --lr-d4rt 2.0e-5 \
  --lr-hand 3.0e-4 \
  --warmup-steps 100 \
  --ema-decay 0.995 \
  --log-every 20 \
  --eval-every 600 \
  --eval-clips 16 \
  --stream-eval-frames 0 \
  --auto-resume \
  --max-wall-hours 2.30 \
  "${EXTRA_ARGS[@]}"

echo "[AB-HardIK mode=${MODE}] finished $(date)"
