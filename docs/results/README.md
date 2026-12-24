# Soma4D-0 evaluation

All current tables use the V3 Stage-1 step-17,000 exponential moving average (`opend4rt_v3_t1_20261221/mix`, pre-annealing). Internal prediction IDs retain their original spelling to match experiment logs.

## Hand and camera errors

- [150-frame windows](world150_table.csv) contains two separate comparisons. The full panel resets four methods at each of 955 windows. The subset panel compares eight settings on 40 windows. Each panel intersects valid observations within its own group. Each eligible window has equal weight within its dataset.
- [600-frame clips](long600.csv) uses six uninterrupted recordings and a shared hand mask. We pool valid hand-frames within a clip, then average the clips equally. The common mask contains 5,721 of 7,200 possible hand-frames. Blank world or trajectory entries indicate unavailable outputs. Dyn-HaMR produced three negative scale estimates in this run. Its errors include those failures.
- W₀ and W measure joint positions in the first valid camera frame. W₂ and WA fit one similarity transform per hand using the first two valid frames and the full track, respectively. ATE measures camera-center error. The `_S` columns allow a global similarity fit.
- C uses the current camera, RR subtracts the wrist and PA aligns each hand per frame by a similarity transform. D₂ measures the second difference of wrist-relative joint error in mm/frame².

The 150-frame evaluation overlaps development data. Some HOT3D wearers also appear in training. The six longer clips were selected for camera motion and revisits. They provide limited evidence about uninterrupted travel in a new environment.

## Throughput

**85.01 FPS** is the pooled rate for world-space hand reconstruction on one A100. It includes joint and camera smoothing and GPU synchronization. It excludes video decoding, rendering and additional depth queries used to make the video. The two-frame processing unit and two frames of filter lookahead introduce delay. Throughput does not measure end-to-end latency.

Recompute the headline rate from the [original elapsed times](soma_speed_six.csv) at the repository root.

```python
import csv

with open("docs/results/soma_speed_six.csv", newline="") as f:
    runs = list(csv.DictReader(f))
frames = sum(int(r["frames"]) for r in runs)
seconds = sum(float(r["seconds"]) for r in runs)
print(f"{frames} frames in {seconds:.2f} s = {frames / seconds:.2f} FPS")
```

The video replays a 600-frame example at this pooled rate, equivalent to **7.06 seconds** per clip. The comparison chart uses a separate [matched recording](relative_speed.csv) because other methods do not have six comparable timing runs. Its bars show each method's throughput divided by Soma4D-0 throughput **on that same clip**. Timer boundaries vary by method. Camera-only methods appear separately.
