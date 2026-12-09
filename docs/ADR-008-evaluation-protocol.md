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

## Addendum: confirmed against the official devkit (December 2026)
`cluster/explorer/kitti_devkit.sh` scores KITTI-format val predictions with KITTI's own C++
devkit (`evaluate_object.cpp` from `devkit_object.zip`, unmodified except for its image count).
On the first model's predictions the port agreed within 0.07 AP for LiDAR-only and within
0.18 R40 / 0.38 R11 for fusion, always slightly above the devkit.

- **Cause.** The port intersected boxes in the LiDAR frame, after converting the labels with
  the usual approximation that a box upright in the camera frame is upright in the LiDAR
  frame. KITTI's camera frame is tilted from the LiDAR by a fraction of a degree, so that
  conversion nudges boxes by millimetres to centimetres, enough to move a few small boxes
  across the 0.5 IoU threshold. Rounding in the result files is not the cause: the port run
  on the files themselves gives the same numbers as on the in-memory predictions.
- **Decision.** Annotations carry the camera-frame boxes too (`boxes_camera`: the label
  rows themselves for ground truth, detections converted once with the frame's
  calibration), and the 3D and BEV IoUs are computed on those through a rigid axis
  permutation (`kitti_eval.camera_boxes_upright`), as the devkit does. The port then matches
  the devkit to 0.01 AP in every class, difficulty and metric.
- **Consequence.** Reported AP drops by up to ~0.2 against the LiDAR-frame numbers: it now
  is the number KITTI's own code gives. On the final models' predictions the port matches the
  devkit within 0.015 R40 and 0.033 R11 in all 36 cells (two models, three classes, three
  difficulties, 3D and BEV; `results/v1.0.0/eval/KITTI_DEVKIT_CROSSCHECK.md`).

## Addendum: zero-shot test on nuScenes (December 2026)
The spec's generalization test runs the KITTI-trained models on nuScenes *without retraining*
and measures the drop. `perceptnet/data/nuscenes_dataset.py` reads the nuScenes tables directly
and turns each keyframe into a KITTI-style frame, so prediction and metric are the ones used on
KITTI val; `scripts/evaluate_nuscenes.py` (`cluster/explorer/nuscenes.sbatch`) runs it.

- **Data: nuScenes-mini** (10 scenes, 404 keyframes, Boston and Singapore). It is a public
  sample, used under nuScenes' non-commercial terms. Nothing is fitted on it, so every scene is
  scored.
- **Same frame as KITTI.** LiDAR points in the vehicle's axes with the origin at the sensor,
  intensity rescaled from 0-255 to 0-1; the front camera's field of view only; the camera image
  resized so its focal length is KITTI's (721.5 px), which makes KITTI's 2D-height difficulty
  rules mean the same distances.
- **Same classes and rules.** Car, Pedestrian, and Cyclist (a bicycle *with a rider*); every
  other category is left out, as KITTI's labels leave it out, so detections on trucks or parked
  bicycles are false positives. Visibility maps onto KITTI's occlusion levels; objects without
  a single LiDAR point are ignored, as nuScenes' own evaluation drops them. Boxes are intersected
  in the LiDAR frame, where ground truth and detections are both exact.
- **Settings.** As trained; with adaptations that need no training (the cloud moved to KITTI's
  sensor height, three 20 Hz sweeps merged with ego-motion compensation); additionally with the
  predicted boxes scaled to nuScenes' mean object size per class (the output transformation of
  Wang et al., CVPR 2020, which uses one statistic of the target data, not its labels); and as
  trained with loose matching, which separates "not found" from "found but not tight".
- **nuScenes' own metrics too.** The same detections are scored the way the nuScenes benchmark
  scores them (`perceptnet/evaluation/nuscenes_metrics.py`, following the nuScenes devkit): AP
  from matching by center distance on the ground plane, averaged over 0.5, 1, 2 and 4 m, and the
  errors of the matches at 2 m, ATE (position, m), ASE (1 − IoU of the sizes alone) and AOE
  (heading, rad). This separates what IoU-based AP folds together: whether an object is found,
  and how well its box fits. Objects no LiDAR or radar point hit, and objects beyond 50 m (cars)
  or 40 m (pedestrians, cyclists), are not counted, as in the benchmark. It is not the official
  score: three classes and the front camera only, and no NDS, which needs velocity and attribute
  predictions this detector does not make.
- **Caveat.** nuScenes-mini has only 23 Moderate cyclists, so Cyclist AP is not reliable there;
  Car (923) and Pedestrian (601) are.
