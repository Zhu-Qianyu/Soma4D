# Soma4D-0 demos

Start with the [72-second release video](Soma4D-0.mp4). If GitHub shows a file page, download the raw file and play it locally.

| Start | What to watch |
|---|---|
| 0:00 | RGB input, hand joints, scene depth and fitted hand meshes |
| 0:12 | World-space hand reconstruction at the measured aggregate processing rate |
| 0:24 | Relative throughput on one shared recording |
| 0:30 | Cross-camera comparisons on Build AI, Xperience-10M and Gen-EgoData |
| 0:42 | Estimated camera paths against the reference |
| 0:50 | A two-minute HOT3D trajectory with and without historical views |

The [600-frame sample](h2o_600.npz) contains model predictions for H2O h2-1, with no RGB frames or annotations. [Inspect the fingertip motion](../README.md#try-the-sample) or export the sequence with `soma4d-export-html`.

## Additional recordings

| File | What to try |
|---|---|
| [Xperience-10M interactive viewer](xperience_5min_barehand_3d.html) | Open locally to orbit the 5,820-frame scene and toggle persistent views or per-camera keyframe point clouds (`Cam 1`–`Cam 3`, offline visualization only). |
| [Six lenses](multicam_6lens_reproj_smooth.mp4) | Inspect online accel2-smoothed finger projections across six uncalibrated cameras and lenses. |
| [Coffee sequence](xperience_5min_barehand_timelapse.mp4) | Follow the 4.85-minute bare-hand recording in 12× time-lapse (86.2 FPS tracking on A100; `Cam 1` spatial cloud queried offline for visualization). |
| [TACO and HOT3D](taco_hot3d_4d_streaming.mp4) | World-space bimanual reconstruction on held-out TACO and Meta Aria HOT3D (3D edge clouds queried offline for visualization). |
| [H2O and ARCTIC](h2o_arctic_4d_streaming.mp4) | Tabletop manipulation and camera trajectories on H2O and ARCTIC (3D edge clouds queried offline for visualization). |
| [Build AI](buildai_600f_wild_factory.mp4) | Uncut 600-frame in-the-wild factory workshop stream (3D workbench edge cloud queried offline for visualization). |

All demos use the unified final Stage 2 EMA checkpoint (5,000 updates) with online accel2 smoothing. Use original footage for inference.

The release video includes adapted [GenRobot Gen-EgoData](https://huggingface.co/datasets/jdopensource/Gen-EgoData) frames with synchronized crops and predicted joint overlays under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
