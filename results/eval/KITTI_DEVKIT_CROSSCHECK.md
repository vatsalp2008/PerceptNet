# Detection metric cross-checked against KITTI's official devkit

PerceptNet scores detection with a port of the KITTI devkit logic
(`perceptnet/evaluation/kitti_eval.py`). To check the port, KITTI's own C++ evaluator was run on
the KITTI-format result files that `scripts/evaluate.py --save-dir` wrote for the reported
models: `evaluate_object.cpp` from `devkit_object.zip` (SHA-256
`ce0b76b69c0c5f89690a0d65b7302bbbdb962a0c7e8aba6efc7050d1b04b4cf1`), unmodified except for its image
count (7,518 test frames → the 3,769 val frames, renumbered in split order), compiled with g++ 11.5
and Boost 1.84 headers. The devkit writes precision at 41 recall points per class and difficulty;
AP R40 is the mean of points 1–40 (the leaderboard's definition) and R11 the mean of points
0, 4, …, 40. `cluster/explorer/kitti_devkit.sh` does all of this in one command.

## Final model

The final LiDAR model and fusion head (`val.json` in this folder), scored by the devkit, AP R40
/ R11 for Easy, Moderate and Hard:

| Detections | Metric | Class | Easy | Moderate | Hard |
|---|---|---|---|---|---|
| LiDAR only | 3D | Car | 84.68 / 81.93 | 75.33 / 75.60 | 72.63 / 71.71 |
| | | Pedestrian | 51.41 / 52.87 | 44.91 / 46.55 | 41.05 / 43.52 |
| | | Cyclist | 76.73 / 75.87 | 59.23 / 60.04 | 55.39 / 55.92 |
| | BEV | Car | 91.27 / 89.25 | 87.38 / 86.40 | 84.88 / 82.93 |
| | | Pedestrian | 56.15 / 56.76 | 49.93 / 51.59 | 46.19 / 47.74 |
| | | Cyclist | 80.68 / 78.83 | 64.29 / 63.94 | 60.17 / 60.80 |
| Fusion | 3D | Car | 87.74 / 86.83 | 81.25 / 77.84 | 76.06 / 75.64 |
| | | Pedestrian | 59.14 / 60.13 | 51.24 / 52.72 | 45.98 / 47.18 |
| | | Cyclist | 78.53 / 76.99 | 55.91 / 56.90 | 52.02 / 52.88 |
| | BEV | Car | 91.68 / 89.11 | 88.00 / 87.43 | 85.00 / 83.12 |
| | | Pedestrian | 65.19 / 65.09 | 57.59 / 57.61 | 52.76 / 53.71 |
| | | Cyclist | 81.13 / 79.06 | 58.40 / 58.67 | 54.32 / 55.17 |

The port agrees with the devkit within 0.009 R40 and 0.017 R11 in all 18 cells for LiDAR-only
detections, and within 0.015 R40 and 0.033 R11 for fused ones (the devkit's output has two
decimals).

## First model: where the port and the devkit differed

On the first trained model the port agreed with the devkit within 0.07 AP for LiDAR-only
detections, and within 0.18 R40 and 0.38 R11 for fused detections (Pedestrian 3D: 50.87 vs
50.73 R40, 52.72 vs 52.34 R11), the port always slightly higher. Two candidate causes:

- **Rounding in the result files** (positions and sizes have 4 decimals, image boxes 2). Ruled
  out: the port run on the result files themselves gives the same AP as on the in-memory
  predictions, to 0.01.
- **The frame the boxes are intersected in.** The port intersected boxes in the LiDAR frame,
  after converting the labels with the usual approximation that a box upright in the camera
  frame is upright in the LiDAR frame; the devkit intersects them in the camera frame, which
  KITTI's calibration tilts from the LiDAR by a fraction of a degree. Confirmed: intersecting
  the same files' camera-frame boxes (through a rigid permutation of the camera axes) gives
  the devkit's AP to 0.01 in every class, difficulty and metric.

The port now intersects camera-frame boxes, as the devkit does
([ADR-008](../../docs/ADR-008-evaluation-protocol.md)); reported AP drops by up to ~0.2.

## The whole pipeline, checked with a reference model

OpenPCDet's released KITTI PointPillars weights (`pointpillar_7728.pth`, read with
`weights_only=True`), converted to PerceptNet's module names and run through PerceptNet's data
loading, pillarization, decoding and NMS, then scored by the devkit:

| Moderate 3D AP | Car | Pedestrian | Cyclist |
|---|---|---|---|
| OpenPCDet's published numbers (R11) | 77.28 | 52.29 | 62.68 |
| Its weights through PerceptNet, devkit (R11) | 77.31 | 52.29 | 62.64 |
| Its weights through PerceptNet, devkit (R40) | 78.41 | 51.42 | 62.90 |

Everything but the trained weights is therefore shared with a reference result
([ADR-002](../../docs/ADR-002-pointpillars.md) has what this check found in the first model).
