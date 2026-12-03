# ADR-008: Evaluation protocol — standard splits, camera FOV, official KITTI AP

**Status:** Accepted

## Context
Every number PerceptNet reports (README tables, the fusion-vs-LiDAR delta, the robustness
study) is only as trustworthy as the evaluation behind it. The first version had three
problems that each inflate or distort results:
- training and "validation" both used all 7,481 labeled frames, so validation AP measured memorization;
- KITTI labels only cover objects visible in the front camera, but the LiDAR sees 360°, so
  unlabeled side objects became training negatives and evaluation false positives;
- a simplified AP ignored KITTI's difficulty levels, neighbor classes (Van for Car,
  Person_sitting for Pedestrian) and the minimum-height rule, so numbers were not comparable
  to any published result.

## Decision
- **Splits:** the standard 3,712 `train` / 3,769 `val` partition (3DOP), versioned in
  `perceptnet/data/splits/`. Everything learned from data (LiDAR branch, GT-sampling database,
  YOLO fine-tune, fusion head) uses `train` only.
- **Field of view:** points and detections that do not project into the image are dropped,
  in training and evaluation alike.
- **Metric:** a NumPy port of the official devkit logic (`kitti_eval.kitti_eval`) for 2D, BEV
  and 3D, reporting R40 (headline) and R11. `--save-dir` writes KITTI-format result files so
  the official C++ devkit can confirm the port on real predictions.
- **Small sets:** the devkit picks 41 score thresholds as recall advances in steps of 1/40,
  which assumes many GT boxes; on a handful it badly under-reports (3 perfect cars score 5 AP).
  `interpolation="exact"` evaluates the R11/R40 definitions on the true PR curve and is used
  automatically below 100 frames (fixture, overfit checks). Reported numbers use the official
  sampling.

## Consequences
- **+** Val AP is comparable with published PointPillars numbers and free of train/val leakage.
- **+** The overfit check (`make overfit`) is a meaningful end-to-end test: ~100 AP is only
  reachable if assignment, loss, decoding, NMS, FOV filtering and the metric all agree.
- **−** Pure-Python matching is slower than the numba original (seconds to a minute on the
  full val split), acceptable for offline evaluation.
- **−** Tracking numbers on KITTI tracking sequences remain optimistic: those drives overlap
  object-benchmark training frames (noted in `perceptnet/data/kitti_tracking.py`).

## Addendum: tracking protocol (December 2026)
The first tracking evaluator counted every labeled object, matched by BEV IoU, and counted an
ID switch whenever an object's track changed, gap or no gap. That is stricter than published
KITTI numbers in some places and looser in others, so its MOTA could not be compared with
anything.

- **Decision:** `perceptnet/evaluation/kitti_mot.py` ports AB3DMOT's KITTI 3D MOT evaluation
  (the de facto 3D extension of the KITTI tracking devkit), rule for rule: 3D IoU >= 0.25,
  KITTI's ignore rules (truncated or unknown-occlusion objects, Van for Car, DontCare regions,
  outputs under 25 px), trajectory-based ID switches and fragmentations, track scores averaged
  over the track, and sAMOTA / AMOTA / AMOTP over 40 recall levels with MOTA etc. at the best
  threshold. Quirks are kept on purpose (e.g. the labels' `Person` rows are not loaded for
  Pedestrian, as in the reference), so numbers stay comparable.
- **Sequences:** AB3DMOT's 11 validation sequences, every image frame (frames without a scan
  get no detections, like the devkit's sequence map).
- **Check:** `scripts/track.py --save-dir` writes KITTI tracking-format results that AB3DMOT's
  own `evaluate.py` reads unchanged; the oracle run (ground-truth boxes) is the upper bound.
