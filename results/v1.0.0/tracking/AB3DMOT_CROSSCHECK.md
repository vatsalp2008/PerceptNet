# Tracking metrics cross-checked against AB3DMOT's own evaluation

PerceptNet scores tracking with a port of AB3DMOT's KITTI 3D MOT evaluation
(`perceptnet/evaluation/kitti_mot.py`). To check the port, AB3DMOT's own
`scripts/KITTI/evaluate.py` was run, unmodified, on the KITTI tracking-format files that
`scripts/track.py --save-dir` wrote for each run: the 11 validation sequences, 3D IoU ≥ 0.25.
Source: [xinshuoweng/AB3DMOT](https://github.com/xinshuoweng/AB3DMOT) at commit `61f3bd7`
(2023-05-24); `evaluate.py` SHA-256 `847bb49408131b7cbdb1c01139f118b3240ae37cd557a12c944ba0f5d6fedd56`.

**Result.** On Python 3.13, AB3DMOT's script and the port agree within 0.03 points on sAMOTA,
AMOTA and AMOTP, and within 0.15 points on MOTA, MOTP, recall, precision, MT and ML. ID switches
are identical and fragmentations differ by at most 1. Those small differences are the same under
both Python versions. The result files round box parameters to 4 decimals and scores to 6, which
can shift a match or the best threshold slightly.

**On Python 3.11 the script reports lower recall-averaged metrics**, by up to 6.4 sAMOTA points
(Cyclist). In every pass it overwrites each detection's score with its track's average, then
averages those copies again. Before Python 3.12, `sum()` adds floats without compensation, so the
re-average can come out a few units in the last place below the original. Every sampled score
threshold is exactly one track's average, so that track is filtered out at its own threshold. With
fused detections, for example, the first Cyclist threshold is 0.9505703684210526, the average of one
38-frame track. Re-averaged, the track scores 0.950570368421052, so it is dropped and that recall
level scores 0 instead of 1. Python 3.12 made `sum()` use compensated summation, which removes
the drift; the port computes each average once. Results produced with AB3DMOT's script on older
Python, published ones included, can therefore be lower than PerceptNet's for the same tracker
output; the Python 3.11 column gives that comparison.

Each cell: PerceptNet / AB3DMOT on Python 3.13 / AB3DMOT on Python 3.11.

**Fused detections** (`fusion`)

| Class | sAMOTA | AMOTA | MOTA | ID switches | Fragmentations |
|---|---|---|---|---|---|
| Car | 93.79 / 93.79 / 90.60 | 46.17 / 46.17 / 45.49 | 87.22 / 87.22 / 87.22 | 0 / 0 / 0 | 86 / 86 / 86 |
| Pedestrian | 80.83 / 80.83 / 78.20 | 34.07 / 34.07 / 33.62 | 74.47 / 74.47 / 74.47 | 3 / 3 / 3 | 326 / 326 / 326 |
| Cyclist | 68.67 / 68.67 / 62.24 | 25.23 / 25.23 / 23.52 | 61.80 / 61.80 / 61.80 | 0 / 0 / 0 | 14 / 14 / 14 |

**LiDAR-only detections** (`lidar`)

| Class | sAMOTA | AMOTA | MOTA | ID switches | Fragmentations |
|---|---|---|---|---|---|
| Car | 93.32 / 93.32 / 92.97 | 45.28 / 45.29 / 44.93 | 86.26 / 86.28 / 86.28 | 3 / 3 / 3 | 42 / 42 / 42 |
| Pedestrian | 78.60 / 78.60 / 77.83 | 30.47 / 30.47 / 30.25 | 64.43 / 64.42 / 64.42 | 4 / 4 / 4 | 242 / 242 / 242 |
| Cyclist | 85.91 / 85.88 / 79.79 | 39.14 / 39.11 / 37.36 | 75.52 / 75.37 / 75.37 | 0 / 0 / 0 | 24 / 24 / 24 |

**LiDAR-only detections, no ego-motion compensation** (`lidar_no_ego`)

| Class | sAMOTA | AMOTA | MOTA | ID switches | Fragmentations |
|---|---|---|---|---|---|
| Car | 92.64 / 92.64 / 92.18 | 44.38 / 44.38 / 43.94 | 84.52 / 84.51 / 84.51 | 103 / 103 / 103 | 141 / 140 / 140 |
| Pedestrian | 78.17 / 78.17 / 76.81 | 25.44 / 25.44 / 25.06 | 61.45 / 61.46 / 61.46 | 167 / 167 / 167 | 358 / 358 / 358 |
| Cyclist | 81.01 / 81.01 / 75.57 | 13.21 / 13.21 / 11.64 | 63.58 / 63.58 / 63.58 | 86 / 86 / 86 | 105 / 105 / 105 |

**Ground-truth boxes** (`oracle`)

| Class | sAMOTA | AMOTA | MOTA | ID switches | Fragmentations |
|---|---|---|---|---|---|
| Car | 100.00 / 100.00 / 100.00 | 99.95 / 99.95 / 99.95 | 99.95 / 99.95 / 99.95 | 0 / 0 / 0 | 1 / 1 / 1 |
| Pedestrian | 100.00 / 100.00 / 100.00 | 99.93 / 99.93 / 99.93 | 99.93 / 99.93 / 99.93 | 7 / 7 / 7 | 7 / 7 / 7 |
| Cyclist | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 0 / 0 / 0 | 0 / 0 / 0 |

## How it was run

Files from the commit above: `AB3DMOT_libs/{__init__,box,dist_metrics,kitti_oxts}.py` and
`scripts/KITTI/{evaluate.py,mailpy.py,evaluate_tracking.seqmap.val}`. Ground truth:
`scripts/KITTI/label/<seq>.txt`, copied from KITTI tracking `training/label_02`. Tracker output:
`results/KITTI/<name>/data_0/<seq>.txt` from `scripts/track.py --save-dir`. Packages: numpy, scipy,
matplotlib, munkres, numba.

```bash
NUMBA_DISABLE_JIT=1 python scripts/KITTI/evaluate.py <name> 1 3D 0.25
```

Two adjustments, neither touching the evaluation:
- `NUMBA_DISABLE_JIT=1`, because numba 0.68 cannot compile `kitti_oxts.roty` (a matrix built from
  mixed int and float list literals). The same functions then run as plain NumPy.
- A stand-in module for `xinshuo_io.fileparts`, which `kitti_oxts` imports from the author's
  toolbox. The evaluation never calls it.
