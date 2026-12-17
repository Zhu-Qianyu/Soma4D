#!/bin/bash
#SBATCH -J egx_calib
#SBATCH -A ac_vision
#SBATCH -p savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --array=0-7
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/global/scratch/users/ghr/zqy/dataset/logs/egx_calib_%A_%a.out

set -euo pipefail
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export PYTHONPATH=/global/scratch/users/ghr/zqy/fdw9/src:${PYTHONPATH:-}

PY=/global/scratch/users/ghr/zqy/envs/datatools/bin/python
UID_FILE=/global/scratch/users/ghr/zqy/dataset/egoexo4d/lists/soma4d_handrich_train.txt
TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASK=8

echo "[egx_calib] shard ${TASK}/${NTASK} on $(hostname) start $(date)"
"$PY" - "$UID_FILE" "$TASK" "$NTASK" << "PYEOF"
import json, sys
from pathlib import Path
from omegahand.fe2_prep import egoexo as E

uid_file = Path(sys.argv[1])
task, ntask = int(sys.argv[2]), int(sys.argv[3])
uids = [l.strip() for l in uid_file.read_text().splitlines() if l.strip()]
mine = uids[task::ntask]

# Allow camera_pose lookup across train & val (not only manual hand annotation list)
def _write_calib_any(uid: str) -> str:
    dst = E.CALIB / f"{uid}.json"
    if dst.exists():
        return "skip"
    cam_p = None
    for sp in ("train", "val"):
        cand = E.ANNO / sp / "camera_pose" / f"{uid}.json"
        if cand.exists():
            cam_p = cand
            break
    if cam_p is None:
        return "no_cam"
    cam = json.loads(cam_p.read_text())
    aria = E.aria_of(cam)
    vrs = E.vrs_path(uid, aria)
    if not vrs.exists():
        return "no_vrs"

    import numpy as np
    from projectaria_tools.core import data_provider
    from omegahand import hot3d_quest as Q

    dp = data_provider.create_vrs_data_provider(str(vrs))
    cal = dp.get_device_calibration().get_camera_calib("camera-rgb")
    pp = [float(v) for v in cal.get_projection_params()]
    size = [int(v) for v in cal.get_image_size()]
    if "FISHEYE624" not in str(cal.get_model_name()) or len(pp) != 15 or size[0] != size[1]:
        return f"bad_model:{cal.get_model_name()}"
    entry = {"projectionParams": [pp[0]] + pp}
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.uniform(-0.9, 0.9, (64, 2)), np.ones((64, 1))], 1)
    err = float(np.abs(Q.fisheye624_project(X, entry["projectionParams"]) - np.array([cal.project_no_checks(x) for x in X])).max())
    if err > 1e-3:
        return f"bad_err:{err:.4f}"
    out = {"take_uid": uid, "aria": aria, "image": size, "projectionParams": entry["projectionParams"], "model_check_px": err}
    E.CALIB.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dst)
    return "ok"

stats = {}
for i, u in enumerate(mine):
    st = _write_calib_any(u)
    stats[st] = stats.get(st, 0) + 1
    if (i + 1) % 25 == 0 or (i + 1) == len(mine):
        print(f"  [{i+1}/{len(mine)}] stats={stats}", flush=True)
PYEOF
echo "[egx_calib] shard ${TASK} done $(date)"
