# Detection metric cross-checked against KITTI's official devkit (v1.2.0)

`scripts/evaluate.py --save-dir` wrote KITTI-format result files for v1.2.0's shipped models on
the 3,769 val frames, and `cluster/explorer/kitti_devkit.sh` scored them with KITTI's own C++
evaluator, unmodified except for its image count (the method, devkit version and compiler are as in
[v1.0.0's cross-check](../v1.0.0/eval/KITTI_DEVKIT_CROSSCHECK.md)).

The devkit agrees with `perceptnet/evaluation/kitti_eval.py` (`val.json` in this folder) within
0.01 AP (largest difference 0.009) in every class, difficulty and metric, R40 and R11. The fusion
model passes every class through, so its result files score exactly like LiDAR-only's.

AP R40 / R11 for Easy, Moderate and Hard, as the devkit reports them:

| Detections | Metric | Class | Easy | Moderate | Hard |
|---|---|---|---|---|---|
| LiDAR only = fusion | 3D | Car | 88.95 / 87.17 | 78.76 / 77.57 | 75.89 / 76.07 |
| | | Pedestrian | 54.58 / 55.08 | 48.34 / 49.36 | 44.70 / 46.37 |
| | | Cyclist | 79.83 / 78.95 | 62.82 / 62.70 | 58.99 / 59.19 |
| | BEV | Car | 92.01 / 89.54 | 87.98 / 87.36 | 86.95 / 85.45 |
| | | Pedestrian | 59.57 / 59.52 | 53.77 / 54.89 | 50.01 / 51.24 |
| | | Cyclist | 84.16 / 82.55 | 66.65 / 66.46 | 62.57 / 62.55 |
