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
| [Xperience-10M interactive viewer](xperience_5min_barehand_3d.html) | Download the HTML, open locally and toggle the two paths while orbiting the scene. |
| [Coffee sequence](xperience_5min_barehand_timelapse.mp4) | Follow the 5,820-frame recording in time-lapse. |
| [Six lenses](multicam_6lens_reproj_smooth.mp4) | Inspect finger placement near the image boundary. |
| [Build AI](buildai_600f_wild_factory.mp4) | Inspect a 600-frame workshop sequence. |
| [H2O and ARCTIC](h2o_arctic_4d_streaming.mp4) | Compare image projections and world-space motion. |

These earlier visualizations include overlays and may show historical model labels. Use original footage for inference.

The release video includes adapted [GenRobot Gen-EgoData](https://huggingface.co/datasets/jdopensource/Gen-EgoData) frames with synchronized crops and predicted joint overlays under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [NTU](https://www.ntu.edu.sg/) and [MARS Lab](https://marslab.tech/) marks appear in the opening.
