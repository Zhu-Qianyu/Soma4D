<div align="center">

# Soma4D: Self-Gauging 4D Egocentric Hand and World Reconstruction

<p>
  <a href="#overview"><img src="https://img.shields.io/badge/Task-4D%20Egocentric%20Hand%20%26%20World-0f2540?style=flat-square" alt="Task"></a>
  <a href="#benchmark-highlights"><img src="https://img.shields.io/badge/Speed-114.8%20FPS%20(A100)-0d9488?style=flat-square" alt="Speed"></a>
  <a href="#benchmark-highlights"><img src="https://img.shields.io/badge/KV--Cache-600.1%20MB%20Constant-0284c7?style=flat-square" alt="Memory"></a>
  <a href="#method-embodied-gauge-closure"><img src="https://img.shields.io/badge/MANO%20Rot%20MLP-0%20Params%20(Closed--Form%20Swing--IK)-d97706?style=flat-square" alt="Zero-MLP"></a>
  <a href="#long-horizon-and-multi-lens-demos"><img src="https://img.shields.io/badge/Optics-100%25%20Blind%20Pinhole%20%26%20Fisheye-e11d48?style=flat-square" alt="Blind Optics"></a>
</p>

<p>
  <strong>One unified 4D point-query space closes the optical, metric, and multi-minute world gauges online —<br/>
  with zero camera intrinsics, zero hand detectors, zero external SLAM, and zero MANO rotation MLPs.</strong>
</p>

<br/>

<img src="assets/hero_teaser.png" alt="Soma4D Real 4D Egocentric Hand and World Reconstruction" width="98%" />

</div>

---

## Overview

Reconstructing metric 4D bimanual hands, camera trajectories, and dense 3D scenes from raw uncalibrated egocentric video faces a fundamental structural bottleneck in prior art:

- **Cascaded SLAM + hand-crop pipelines** (`HaWoR`, `Dyn-HaMR`) couple slow external SLAM (`2–5 FPS`) with separate per-frame hand regressors, breaking down under unknown or distorted optics and heavy hand occlusion.
- **Feed-forward world-space models** (`InfiniHand`, `EgoHSI3R`, `EgoXperience`) still rely on **decoupled output domains** — a dedicated parametric MANO head for hands and separate camera/scale/depth heads for the scene, joined only through soft training losses.
- **Camera-space hand models** (`ViDiHand2`, `ACE-Ego-Hand`, `WiLoR`) output no camera trajectory or world frame and collapse in absolute 3D depth when camera intrinsics $\mathbf{K}$ are unknown or radial distortion is present.

**Soma4D** resolves this by unifying **occluded interior 3D hand joints** and **static background points** inside a single shared `256×256` 4D point-query output domain (built on Open-D4RT). From this single shared coordinate readout, every geometric gauge is closed **analytically in closed form**:

1. **Optical Gauge Closure (Universal Camera Estimation):** Blindly recovers focal lengths, principal point, and radial-angular distortion $\boldsymbol{\kappa} = (f_x, f_y, c_x, c_y, \alpha, \beta)$ directly from shared 2D–3D query correspondences via a unified slow-gauge MAP normal-equation solver — handling narrow pinhole, ultra-wide Meta Aria, and extreme equidistant fisheye ($\alpha = 0.00$) lenses seamlessly.
2. **Articulated Pose & Metric Gauge Closure (Zero-MLP Swing-IK + Anatomical Ruler):** Eliminates learned MANO rotation MLPs entirely (`0` rotation params), solving 16 joint rotations analytically via differentiable **Swing-IK + Algebraic Rodrigues** directly from queried 3D hand joints, while locking the scene's unknown raw depth scale $s$ to metric meters using anatomical bone lengths.
3. **Multi-Minute World Gauge Closure (Cross-Camera Persistent Static Anchors):** Maintains $K_a = 6$ promoted static anchor tubelets with **Max-Min $\mathrm{SE}(3)$ $k$-Center eviction** inside a constant **`600.1 MB`** KV-cache, fusing cross-camera static point queries through a zero-cuSOLVER GPU **Shifted Matrix-Squaring Horn Kabsch** solver for bounded multi-minute world trajectories.
4. **Online Streaming Engine (`114.8 FPS` + Built-in $\mathrm{SE}(3)$ & Hand 2nd-Order Smoothing):** Pure FlashAttention-2 CUDA Graphs + fixed-lag (`2`-frame / `66 ms`) 2nd-order acceleration regularization $(\mathbf{I} + \lambda \mathbf{D}_2^\top \mathbf{D}_2)^{-1}$ on both camera-frame hands and $\mathrm{SE}(3)$ camera poses (`< 0.03 ms/frame`), suppressing jitter by `64–83%` while preserving real-time streaming throughput.

---

## Long-Horizon and Multi-Lens Demos

All curated demos are included directly in [`demo/`](demo/) (`23.9 MB` total, zero external downloads required):

| Demo | Duration / Scope | Highlights | File |
|---|---|---|---|
| **4.85-Min Bare-Hand Pour-Over Coffee (Timelapse Showdown)** | `5,820` frames (`4.85 min`), zero-shot `Xperience-10M` | `100%` blind unseen camera, `16.4 m` path: Full ATE **`28.9 mm`**, Final-Min ATE **`37.1 mm`** vs `1,491.0 mm` without anchors (**`40.2×`** drift reduction), flat `600.1 MB` KV-cache | [`demo/xperience_5min_barehand_timelapse.mp4`](demo/xperience_5min_barehand_timelapse.mp4) |
| **4.85-Min Bare-Hand Interactive 3D Viewer (Offline HTML)** | `5,820` frames (`4.85 min`), full Three.js White-Studio 3D | Open locally in any browser: orbitable 3D world trajectory (SE(3)-smoothed: pos accel jitter `8.74 → 2.96 mm`), live camera frustum, and articulated bimanual MANO meshes | [`demo/xperience_5min_barehand_3d.html`](demo/xperience_5min_barehand_3d.html) |
| **6-Camera Diverse-Optics Blind Reprojection** | `6` lenses simultaneously (Pinhole, Aria, Telephoto, ACE, Fisheye `α=0.00`, Wild BuildAI) | One single blind checkpoint (`0` GT intrinsics, `0` distortion params) with smooth 2nd-order regularized 3D MANO reprojection | [`demo/multicam_6lens_reproj_smooth.mp4`](demo/multicam_6lens_reproj_smooth.mp4) |
| **In-the-Wild Uncut Factory Stream (`BuildAI`)** | `600` frames (`20 s`), unrectified wild fisheye | Zero-shot 4D bimanual manipulation & metric trajectory in an unseen industrial workshop | [`demo/buildai_600f_wild_factory.mp4`](demo/buildai_600f_wild_factory.mp4) |
| **Egocentric 4D Streaming (`H2O` + `ARCTIC`)** | Multi-sequence online world reconstruction | Joint camera-space reprojection + world-space metric trajectory | [`demo/h2o_arctic_4d_streaming.mp4`](demo/h2o_arctic_4d_streaming.mp4) |

---

## Method: Embodied Gauge Closure

<div align="center">
  <img src="assets/arch_paradigm.png" alt="Soma4D Embodied Gauge Closure Architecture" width="98%" />
</div>

> **Symmetry of Embodied Gauge Closure:** *Hands gauge the up-to-scale 3D world into metric meters; recurring static world points anchor moving hands across minutes inside a constant `600.1 MB` KV-cache.*

- **All-32-Frame Block-Causal Decoder & Simulated Rollover Training:** Eliminates train-test causal attention mismatch (`future leak 1.2e-1 → 2.4e-6`), injects `50%` simulated KV-rollover masking + temporal velocity/acceleration consistency (`L_temp`) during training, and shares the exact final `xyz_head / uv_head / visibility_head` across hand joints and hand-free 3D depth/SLAM corpora (`93.7M` total frames seen across Stage-1 + `131.9h` 14-dataset pure-egocentric Stage-2).

---

## Benchmark Highlights

### 1. Same-Protocol 600-Frame Online Streaming & 32-Frame Synthetic Fisheye (`H2O / HOT3D / ARCTIC` Mean)

All methods below are evaluated on identical `600`-frame uncut holdout streams (strict first-frame metric world $W_0$, zero post-hoc $\mathrm{Sim}(3)$ rescaling) and `32`-frame synthetic equidistant fisheye clips (`mm` / `deg`).

| Method | Optics | Cam $\downarrow$ | RR $\downarrow$ | PA $\downarrow$ | W-All $\downarrow$ | W-Late $\downarrow$ | WA-600 $\downarrow$ | ATE $\downarrow$ | ATE$_{\mathrm{Sim}(3)}$ $\downarrow$ | Rot-L ($^\circ$) $\downarrow$ | HOT3D-F $\downarrow$ | ARCTIC-F $\downarrow$ | FPS $\uparrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ACE-Ego-Hand | Blind | 168.1 | 35.8 | 12.0 | — | — | — | — | — | — | 164.0$^\dagger$ | 95.5$^\dagger$ | 111.5 |
| ACE-Ego-Hand | Cal. | 174.3 | 37.3 | 11.2 | — | — | — | — | — | — | 157.5$^\dagger$ | 116.0$^\dagger$ | 111.7 |
| ViDiHand2 (480p) | Blind | 230.6 | 16.5 | 6.9 | — | — | — | — | — | — | 218.7$^\dagger$ | 116.3$^\dagger$ | 30.7$^\star$ |
| ViDiHand2 (480p) | Cal. | **34.8** | **15.3** | **6.6** | — | — | — | — | — | — | 101.9$^\dagger$ | 66.9$^\dagger$ | 31.1$^\star$ |
| HaWoR | Blind | 256.1 | 31.3 | 10.2 | 516.8 | 523.9 | 121.5 | 416.1 | 69.0 | 11.3 | 205.5 | 127.4 | 2.55 |
| HaWoR | Cal. | 100.9 | 31.8 | 10.0 | 236.8 | 209.9 | 106.2 | 205.4 | **8.54** | 4.0 | 107.4 | 106.0 | 2.24 |
| InfiniHand | Blind | 178.0 | 29.4 | 10.0 | 223.5 | 218.2 | 74.4 | 107.6 | 43.0 | 4.6 | 203.3 | 147.4 | 5.19 |
| InfiniHand | Cal. | 66.9 | 30.2 | 9.5 | 151.1 | 158.4 | 67.0 | 107.6 | 43.0 | 4.6 | 111.4 | 68.5 | 5.19 |
| Soma4D (`s12k`, No Anc) | Blind | 43.7 | 18.3 | 8.3 | 169.7 | 263.3 | 90.9 | 135.7 | 66.8 | 13.8 | — | — | 40.0 |
| Soma4D (`s12k`, Paper) | Blind | 43.3 | 18.3 | 8.3 | 53.2 | 53.5 | **36.3** | 32.6 | 22.3 | 2.5 | 54.9 | **42.2** | 35.0 / **114.8**$^\ddagger$ |
| **Soma4D-Final (`S2-4k/5k`)** | **Blind** | **39.0** | 17.3 | 8.1 | **44.9** | **40.1** | — | **23.3** | — | **2.1** | **48.1** | 44.6 | **91.5 / 114.8**$^\ddagger$ |

<sub>$^\dagger$ Camera-space-only baselines predict no world pose or camera trajectory. $^\star$ ViDiHand2 measured with official default `resize=480, fit_mano=False` on RTX A5000 (`57.2 FPS` on A100); at matched `256×256` input, calibrated ViDiHand2 degrades to `53.6 / 29.5 / 9.0 mm` (`Cam / RR / PA`). $^\ddagger$ Zero-retrain FlashAttention-2 CUDA-Graph engine (`8.71 ms/f`, `3.05 GB` peak VRAM). Note: when post-hoc global $\mathrm{Sim}(3)$ rescaling and ground-truth pinhole $\mathbf{K}$ are granted, calibrated offline HaWoR attains lower $\mathrm{ATE}_{\mathrm{Sim}(3)}$ (`8.54 mm`), while its raw metric ATE jumps to `205.4 mm`.</sub>

### 2. Zero-Shot Multi-Minute Stability (`Xperience-10M` 4.85 min = `5,820` Bare-Hand Frames, `step 5,000` EMA)

| Mode (100% Blind, Unseen Camera, `16.4 m` Path) | Full ATE $\downarrow$ | Final-Min ATE $\downarrow$ | Final-Min Rot $\downarrow$ | World Hand $\downarrow$ | PA-MPJPE $\downarrow$ | KV-Cache |
|---|---:|---:|---:|---:|---:|---:|
| Soma4D-Final (`No Anchors` OFF) | 887.9 mm | 1,491.0 mm | 84.0° | 685.6 mm | 10.77 mm | 600.1 MB |
| **Soma4D-Final (`Persistent Anchors` ON)** | **28.9 mm** | **37.1 mm** | **2.12°** | **101.6 mm** | **10.77 mm** | **600.1 MB (Flat)** |
| **Reduction Factor** | **30.7×** | **40.2×** | **39.6×** | **6.7×** | — | **0 Growth** |

Across all $N = 131$ unbiased holdout sequences (`H2O`, `HOT3D`, `ARCTIC`, `OakInk2`), persistent static anchoring wins **`131/131` (100%)** in full-length online ATE and cuts multi-minute `2400+`-frame HOT3D/OakInk2 world drift by **`10.1–20.8×`**.

---

## Multi-Camera Blind Generalization & Convergence

<div align="center">
  <img src="assets/multicam_reproj.png" alt="Single Blind Soma4D Model Across 6 Diverse Cameras and Fisheye Lenses" width="98%" />
  <br/>
  <sub><strong>One single blind Soma4D-Final model across 6 distinct cameras (0 GT intrinsics, 0 distortion params):</strong> H2O Kinect (<code>f err 0.4%</code>), Meta Aria wide-FOV (<code>0.7%</code>), telephoto ARCTIC (<code>1.7%</code>), strictly unseen zero-shot ACE, extreme equidistant fisheye <code>α=0.00</code> (blindly recovered <code>α=0.00</code>, <code>3D 19.3 mm</code>), and unrectified in-the-wild BuildAI factory fisheye (blindly recovered <code>α=0.83</code>).</sub>
</div>

<br/>

<div align="center">
  <img src="assets/stage2_curves.png" alt="Soma4D-Final Stage-2 Training and Evaluation Curves" width="90%" />
</div>

---

## Repository Structure

```text
Soma4D/
├── pyproject.toml                   # Installable package metadata (`pip install -e .`)
├── requirements.txt                 # Minimal runtime dependencies
├── soma4d/                          # Clean, modular core Python package (`strict=True` ckpt parity)
│   ├── __init__.py                  # Public API exports
│   ├── backbone.py                  # 627-tensor Open-D4RT ViT-g encoder & query decoder (SDPA)
│   ├── camera.py                    # Universal camera MAP normal eqs, proj/unproj, unit-ray wrist, UCPE
│   ├── ik.py                        # Zero-MLP closed-form Swing-IK + Horn-Power/SVD Kabsch SE(3)
│   ├── mano.py                      # Chumpy-free BimanualMANO, FastBimanualMANO & mesh skinning
│   ├── smoother.py                  # Online 2nd-order acceleration smoother (hands + SE(3) camera)
│   ├── model.py                     # Soma4DConfig, Soma4DModel, checkpoint loader & unified loss
│   ├── streaming.py                 # 114.8 FPS FlashAttention-2 CUDA-Graph KV engine & Soma4DStreamer
│   └── data/
│       ├── optics_aug.py            # Artifact-free inward pinhole-to-fisheye warp & color jitter
│       └── dataset.py               # 14-dataset pure-egocentric two-tier streaming dataloader
├── tools/                           # Clean standalone CLI entrypoints
│   ├── infer_video.py               # Blind 4D streaming on any .mp4 -> .npz + smooth overlay .mp4
│   ├── train.py                     # Multi-GPU DDP + EMA trainer
│   ├── eval_benchmark.py            # Online W_0 / Sim(3) long-horizon benchmark evaluator
│   └── export_3d_html.py            # White-Studio Three.js interactive 3D HTML exporter
├── demo/                            # Curated long-horizon videos & offline interactive 3D HTML
│   ├── xperience_5min_barehand_timelapse.mp4
│   ├── xperience_5min_barehand_3d.html
│   ├── multicam_6lens_reproj_smooth.mp4
│   ├── buildai_600f_wild_factory.mp4
│   └── h2o_arctic_4d_streaming.mp4
├── assets/                          # Publication figures for README
├── paper/                           # LaTeX manuscript sources (`main.tex`, `sections/`, `refs.bib`)
└── README.md
```

---

## Quickstart

### 1. Installation

```bash
conda create -n soma4d python=3.12 -y
conda activate soma4d
pip install -e .
```

Place `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` (from the [official MANO website](https://mano.is.tue.mpg.de/)) in `data/mano/`. `soma4d/mano.py` includes a built-in pure-PyTorch chumpy-safe unpickler — **no `chumpy` installation is required**.

### 2. Command-Line Inference & 3D HTML Export

```bash
# Run blind real-time 4D streaming on any monocular egocentric video
python tools/infer_video.py \
  --video demo/buildai_600f_wild_factory.mp4 \
  --checkpoint checkpoints/ckpt_step05000.pt \
  --mano-dir data/mano \
  --out-npz outputs/pred.npz \
  --out-mp4 outputs/overlay.mp4

# Export predictions into an interactive browser 3D viewer
python tools/export_3d_html.py \
  --npz outputs/pred.npz \
  --out-html outputs/scene_3d.html \
  --title "BuildAI 4D Reconstruction"
```

### 3. Python API

```python
import torch
from soma4d import Soma4DConfig, Soma4DModel, Soma4DStreamer, load_soma4d_checkpoint

device = torch.device("cuda")
cfg = Soma4DConfig.final(mano_dir="data/mano", use_grad_ckpt=False)
model = Soma4DModel(cfg).to(device).eval()
load_soma4d_checkpoint(model, "checkpoints/ckpt_step05000.pt", use_ema=True, strict=True)

# 114.8 FPS FlashAttention-2 CUDA-Graph engine with built-in 2-frame (66 ms)
# 2nd-order acceleration smoothing on BOTH camera-frame hands and SE(3) camera poses
streamer = Soma4DStreamer.from_model(
    model,
    device=device,
    accel2_lam=6.0,       # Hand 2nd-order accel smoothing (0.0 to disable)
    cam_accel2_lam=6.0,   # SE(3) camera pose smoothing (0.0 to disable)
    accel2_lookahead=2,   # 2-frame online streaming lookahead (-1 for zero-phase)
)

# video: FloatTensor [N, 3, 256, 256] in [0, 1] (arbitrary length, 0 GT intrinsics)
out = streamer.run_sequence(video, aspect_ratio=16.0 / 9.0, return_extra=True)

T_w_cam        = out["T_w_cam"]         # [N, 4, 4] metric camera-to-world SE(3)
mano_xyz_world = out["mano_xyz_world"]  # [N, 2, 21, 3] metric world-space hands (L/R)
mano_xyz_cam   = out["mano_xyz_cam"]    # [N, 2, 21, 3] camera-space hands (L/R)
cam_params     = out["cam_params"]      # [6]: blind (fx, fy, cx, cy, alpha, beta)
print(f"Streamed {out['num_frames']} frames @ {out['fps']:.1f} FPS | KV={out['kv_cache_mb']:.1f} MB")
```

### 4. Distributed Training & Benchmark Evaluation

```bash
# Multi-GPU DDP training with EMA
torchrun --standalone --nproc_per_node=8 tools/train.py \
  --data-root /path/to/soma4d_data \
  --mano-dir data/mano \
  --opend4rt-ckpt /path/to/opend4rt_pretrained.pt \
  --out-dir runs/soma4d_final \
  --steps 5000 --batch-size 4 --grad-accum 2 --lr 1.5e-5

# Online 600-frame benchmark evaluation (W_0 + Sim(3) ATE + Hand MPJPE)
python tools/eval_benchmark.py \
  --data-root /path/to/soma4d_data \
  --checkpoint checkpoints/ckpt_step05000.pt \
  --mano-dir data/mano \
  --datasets hot3d arctic h2o
```

---

## Citation

If you find **Soma4D** useful in your research, please cite:

```bibtex
@inproceedings{soma4d2027,
  title     = {Soma4D: Self-Gauging 4D Egocentric Hand and World Reconstruction},
  author    = {Anonymous Authors},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2027}
}
```

## License

This repository is currently **private** for active research and peer review. Code release license will be finalized upon publication. Third-party assets (`MANO`, `Open-D4RT` weights, and evaluation benchmarks) remain subject to their respective original licenses.
