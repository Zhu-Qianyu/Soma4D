<div align="center">

# Soma4D-0

**Streaming World-Space Hand Reconstruction via Point Queries**

[Watch the 72-second demo](demo/Soma4D-0.mp4) · [Try the sample](#try-the-sample) · [Run inference](#run-inference) · [Results](#results) · [中文](README.zh-CN.md)

<a href="demo/Soma4D-0.mp4"><img src="assets/soma4d-0.jpg" width="100%" alt="Soma4D-0 reconstructs the hands and scene as the wearer pours milk into a cup. Click to open the video."></a>

</div>

**How far did the fingertip move relative to the table?** In the [sample recording](demo/h2o_600.npz), the right index fingertip shifts by just **0.77 pixels** between two frames. The camera moves with the hand. In a fixed world frame, the model estimates **16.85 cm** of displacement.

Soma4D-0 takes monocular RGB video and estimates both hands and the camera trajectory in meters, relative to the first camera. It can estimate the lens from the video. On one NVIDIA A100, it reconstructs world-space hands at **85.01 FPS** across [six 600-frame clips](docs/results/soma_speed_six.csv), excluding video decoding and rendering.

## Try the sample

**Without installing anything**, download the [interactive 3D demo](demo/xperience_5min_barehand_3d.html) and open it locally in a WebGL browser. Orbit the camera path and toggle the historical views to see how they affect drift over 4 minutes 51 seconds.

**With Python and NumPy**, run this from the repository root. The included [H2O predictions](demo/h2o_600.npz) contain 600 frames of joints and camera poses. No weights, GPU or MANO files are required for this example.

```python
import numpy as np

with np.load("demo/h2o_600.npz") as pred:
    # Zero-based frames, right hand (1), index fingertip (8).
    a, b = 360, 473
    uv = pred["mano_uv"][:, 1, 8] * 255  # normalized UV to the 256 × 256 grid
    xyz = pred["mano_xyz_world"][:, 1, 8]
    print(f"Image displacement: {np.linalg.norm(uv[b] - uv[a]):.2f} px")
    print(f"World displacement: {100 * np.linalg.norm(xyz[b] - xyz[a]):.2f} cm")
```

This pair illustrates camera motion. Both values come from predictions. For errors against annotations, see [Results](#results).

## Run inference

Use Python 3.10+ and a PyTorch build appropriate for your hardware. The reported throughput uses CUDA. The package and command names remain `soma4d` for compatibility.

```bash
git clone https://github.com/Zhu-Qianyu/Soma4D.git
cd Soma4D
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
soma4d-export-html --npz demo/h2o_600.npz --stride 1 --out-html outputs/sample.html
```

Open `outputs/sample.html` in a browser. This exporter loads Three.js from jsDelivr. The prebuilt [Xperience-10M viewer](demo/xperience_5min_barehand_3d.html) also works offline.

**For a new video**, supply a compatible checkpoint and the two hand model files from [MANO](https://mano.is.tue.mpg.de/). The repository does not distribute these files. The command below assumes the V3 step-17,000 EMA checkpoint and `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` in `data/mano/`. Use trusted files and an original RGB video without overlays.

```bash
soma4d-infer --video input.mp4 \
  --checkpoint checkpoints/ckpt_step17000.pt --mano-dir data/mano \
  --max-frames 600 --out-npz outputs/pred.npz --out-mp4 outputs/overlay.mp4

soma4d-export-html --npz outputs/pred.npz --out-html outputs/scene.html
```

The CLI decodes the selected frames into memory before streaming inference. It processes pairs, dropping a final unpaired frame. See the [Python API, output arrays and training guide](docs/usage.md) for longer runs and calibrated input.

## How it works

<img src="assets/point-queries.png" width="100%" alt="Hand IDs and image pixels query one video decoder. A second hand query adds a local patch and ray. Shared bone-length scale and rigid alignment place both hands in the first camera frame.">

1. **Find the joint.** Each of the 42 joint IDs asks where its landmark lies in the image. The second query keeps that ID and adds the predicted pixel, a 9 × 9 RGB patch and the viewing ray. The shared decoder predicts a 3D joint and a refined pixel. During streaming, confident tracks can reuse the previous pixel between localization passes.
2. **Set one metric scale.** The decoder also locates scene points. Bone lengths from a fitted MANO hand convert both sets of 3D points to meters.
3. **Track the moving camera.** Query the same static point at the same instant in two camera frames. Rigid alignment of these 3D pairs gives their relative pose. The streamer retains six earlier frame pairs alongside ten recent pairs to limit drift when a view returns.

[Hand queries](soma4d/model.py) · [Lens model](soma4d/camera.py) · [Rigid alignment](soma4d/ik.py) · [Streaming](soma4d/streaming.py)

## Results

### World-space hand error on three datasets

Mean joint error in the first valid camera frame, in millimeters (W₀, lower is better). All methods estimate intrinsics. Each run starts fresh on every 150-frame window. No fitted scale or rotation is applied.

| Method | H2O ↓ | HOT3D ↓ | ARCTIC ↓ |
|:--|--:|--:|--:|
| MINT | 264.71 | 109.63 | 140.84 |
| MINT + UKF | 264.74 | 109.60 | 140.80 |
| EgoFound3R | 115.17 | 109.24 | 92.91 |
| **Soma4D-0** | **33.74** | **36.64** | **38.91** |

The comparison covers 955 windows. Hand scoring uses shared valid observations, including 605 of 620 HOT3D windows. The evaluation overlaps development data and includes some HOT3D wearers seen in training. [Full table and 40-window comparison](docs/results/world150_table.csv)

### Six continuous 600-frame clips

Each dataset contributes two clips selected for camera travel and revisits. We average the six clip means on 5,721 matched hand-frames. Both errors are in millimeters and use the initial camera frame without alignment. Camera ATE covers all 3,600 camera poses.

| Method | Intrinsics | World joint error ↓ | Camera ATE ↓ |
|:--|:--|--:|--:|
| HaWoR | Nominal | 493.15 | 416.14 |
| InfiniHand | Nominal | 215.61 | 107.61 |
| Dyn-HaMR | Supplied | 160.45 | 140.42 |
| MINT + UKF | Estimated | 194.40 | 143.58 |
| EgoFound3R | Estimated | 135.79 | 130.47 |
| **Soma4D-0** | **Estimated** | **39.52** | **29.96** |

Retaining earlier views reduced mean camera error from **104.06 to 29.96 mm** (and world joint error from **117.59 to 39.52 mm**). Long one-way walks with few revisits remain a harder case. Across unseen lenses, a convincing 2D overlay alone cannot verify metric depth.

[Evaluation and timing protocol](docs/results/README.md) · [Full metrics including camera-only methods](docs/results/long600.csv) · [More demos](demo/README.md)

## Release status

Soma4D-0 benchmark tables reflect the V3 Stage-1 step-17,000 EMA checkpoint (`opend4rt_v3_t1_20261221/mix`, pre-annealing). The research project and Python package retain the Soma4D name. The [earlier manuscript](paper/) describes a prior iteration. Publication details and a final citation are pending. MANO, Open-D4RT and individual datasets have their own terms.
