# Working with Soma4D-0

[Overview](../README.md) · [Evaluation protocol](results/README.md) · [Example predictions](../demo/h2o_600.npz)

## Python inference

Install the repository with `python -m pip install -e .`. The following example assumes a CUDA PyTorch build, two licensed hand model files in `data/mano`, a trusted local checkpoint and a raw video. It uses the same resize and aspect ratio as the command-line tool.

```python
from pathlib import Path
import torch

from soma4d import Soma4DConfig, Soma4DModel, Soma4DStreamer, load_soma4d_checkpoint
from soma4d.cli.infer_video import load_video_rgb_256

video, fps, aspect, shape = load_video_rgb_256(Path("input.mp4"), max_frames=600)
cfg = Soma4DConfig.final(mano_dir="data/mano", use_grad_ckpt=False)
model = Soma4DModel(cfg).to("cuda").eval()
load_soma4d_checkpoint(model, "checkpoints/ckpt_step05000.pt", use_ema=True, strict=True)
streamer = Soma4DStreamer.from_model(model, device="cuda")
with torch.inference_mode():
    out = streamer.run_sequence(video, aspect_ratio=aspect, return_extra=True)
print(model.model_name, out["mano_xyz_world"].shape)
```

The input is RGB float32 in [0, 1] with shape `[N, 3, 256, 256]`. Pass the original width divided by height separately. To use a known camera, supply `known_cam_params` to `run_sequence` as a six-element tensor in the [camera model](../soma4d/camera.py) below. Adjust the intrinsics for any crop and resize first.

## Reading an NPZ

The [inference CLI](../tools/infer_video.py) saves the following arrays. N counts processed frames. Axis 1 of the hand arrays is left then right. Joints follow [OpenPose-21 order](../soma4d/ik.py), with wrist 0 and index tip 8.

| Key | Shape | Meaning |
|---|---|---|
| `T_w_cam` | N × 4 × 4 | Camera-to-world transform, translation in meters |
| `mano_xyz_cam` | N × 2 × 21 × 3 | Joints in the current camera, meters |
| `mano_xyz_world` | N × 2 × 21 × 3 | Joints in the initial camera frame, meters |
| `mano_uv` | N × 2 × 21 × 2 | Normalized reprojection, multiply by 255 on the input grid |
| `hand_prob` | N × 2 | Hand presence score per side |
| `cam_hist`, `cam_params` | N × 6, 6 | Per-frame and final lens parameters (fx, fy, cx, cy, α, β). The first four use pixels on the input grid. |
| `s_metric` | scalar | Final scale estimate. The saved joints already use meters. |
| `fps_video`, `aspect` | scalars | Source frame rate and width/height |
| `model_name` | scalar | Model identifier in new exports |

For a column vector, `p_world = R @ p_camera + t`, with R and t from the same frame of `T_w_cam`. Mask absent hands before computing distances. The HTML exporter shows skeletons and the camera path. By default it uses every second frame and preserves the estimated poses. Use `--stride 1` to include every frame. Use `--cam-smooth-lam 6` to apply the older extra smoothing pass.

## Checking an installation

After installing with `python -m pip install -e ".[dev]"`, run `python -m pytest -q tests/test_release.py` from the repository root. These CPU checks verify coordinate transforms, reprojection, the exported skeleton, input validation and the pooled speed calculation.

## Practical limits

- Video inference preloads the selected RGB frames. Use `--max-frames` to bound host memory. A fresh `run_sequence` starts a new coordinate frame.
- The streamer operates on frame pairs. A last unpaired frame is dropped. The default filter looks ahead two frames. Set `--lookahead 0` to remove filter lookahead or `--lookahead -1` for offline smoothing.
- Use `--no-cuda-graph` to diagnose graph capture failures. The timing results use an A100. Playback, video I/O and HTML creation have separate costs.
- Use only trusted checkpoint and MANO files. Checkpoint keys are loaded strictly, with EMA preferred. Training a new model or reusing an incompatible backbone requires a separate setup.

## Training and evaluation

[Training](../tools/train.py) uses the [prepared dataset layout](../soma4d/data/dataset.py). The repository does not include raw datasets, conversion pipelines, backbone weights or the training checkpoint. These are entry points for prepared data.

```bash
torchrun --standalone --nproc_per_node=8 tools/train.py \
  --data-root /path/to/prepared --mano-dir data/mano \
  --opend4rt-ckpt /path/to/opend4rt.pt --out-dir runs/soma4d_0 \
  --steps 5000 --batch-size 4 --grad-accum 2 --lr 1.5e-5

python tools/eval_benchmark.py --data-root /path/to/prepared \
  --checkpoint checkpoints/ckpt_step05000.pt --mano-dir data/mano \
  --datasets hot3d arctic h2o --max-frames 600 --out-json outputs/eval.json
```

The [evaluator](../tools/eval_benchmark.py) selects validation/test units from `<dataset>/index.json` and reads `units/<id>.npz`. It expects `n`, `cam_T`, `cam_valid`, `J_cam` and `hand_valid`, plus packed JPEG bytes and offsets or `frames/<id>/00000.jpg` onward. Supply `aspect` for non-square inputs. The default evaluates up to four eligible units per dataset. Reproducing the [comparison tables](results/README.md) also requires the same clips and valid-observation masks across methods.
