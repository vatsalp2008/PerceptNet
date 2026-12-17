# ADR-013: a nuScenes model (roadmap Phase 4)

**Status:** Accepted as the plan (December 2026). Being built. Its pass rule is written in
`experiments/hypotheses.md` before the first full training run.

## Context

Every PerceptNet model so far is trained and scored on KITTI:
- one city (Karlsruhe), daylight;
- a front camera's 90° view;
- three object types;
- no ground-truth speed.

The existing nuScenes loader (`perceptnet/data/nuscenes_dataset.py`) serves one purpose: to run the
KITTI model on nuScenes frames recast as KITTI frames, to measure how badly it transfers.

A system meant for a car needs more:
- other cities and sensors;
- night and rain;
- all the way around the vehicle;
- the object types a car meets (trucks, buses, cones, barriers);
- each object's speed.

nuScenes (Motional; Boston and Singapore; CC BY-NC-SA 4.0) has all of these:
- 850 annotated scenes of 20 s in v1.0-trainval, 34,149 keyframes at 2 Hz;
- a 32-beam LiDAR at 20 Hz;
- six cameras;
- 10 detection classes, with each object's velocity and attributes.

v1.0-trainval is on the cluster (392 GB, `cluster/explorer/nuscenes_fetch.sh`).

## Decision

A second model family, trained on nuScenes and scored with nuScenes' own metrics. The KITTI model
stays the benchmark model. The new family is built in steps, each tested before the next.

**1. Data, read from the tables directly** (no devkit dependency, like the existing loader):
- `scripts/create_nuscenes_infos.py` writes one record per keyframe:
  - the LiDAR file and up to nine earlier sweeps, each with its 4 × 4 transform into the
    keyframe's frame (through the ego poses) and its time lag;
  - each box in the keyframe's frame as (x, y, z center, l, w, h, yaw), the format the rest of
    the code uses;
  - each box's velocity (vx, vy) in that frame. It is computed as the devkit's `box_velocity`
    does: the center difference of the previous and next annotations of the same object, NaN
    when they are more than 1.5 s apart;
  - each box's detection class (the devkit's 10, from its category map; other categories are
    dropped), LiDAR and radar point counts, attributes and visibility;
  - the scene's name, location and description (for night and rain).
- **Splits.** The official train (700 scenes) and val (150), copied with their provenance into
  `perceptnet/data/splits/nuscenes_{train,val}.txt`. As on KITTI (ADR-009), choices are made on a
  held-out **dev** split of whole train scenes, and val is scored once per final model and
  logged. Dev is 70 train scenes (10%), drawn by a script with a fixed seed and balanced on
  location, night and rain, and each class's object count. train_core is the other 630.

**2. Input.** The frame is the keyframe's vehicle frame: x forward, y left, z up, origin on the
ground under the rear axle. nuScenes' evaluation measures each object's range from that origin,
so the class ranges below apply exactly. The keyframe plus nine earlier sweeps (0.5 s) are moved
into it. Each point is x, y, z, intensity (0–255 rescaled to 0–1, as KITTI's) and its time lag in
seconds: five features. Training uses the full 360°:
- range [−51.2, 51.2] m in x and y and [−3, 5] m in z (OpenPCDet's [−5, 3] in the LiDAR frame,
  whose origin is 1.84 m up);
- 0.2 m pillars (a 512 × 512 grid);
- at most 30,000 pillars and 20 points per pillar (OpenPCDet's nuScenes PointPillars).

**3. Model.** The same PointPillars: pillar feature net, backbone and one anchor head, with these
changes:
- **10 classes**, with per-class anchor sizes and heights from nuScenes' class statistics, and
  two rotations each;
- **a velocity output.** The box code grows from 7 to 9 numbers: (vx, vy) is regressed directly,
  not relative to the anchor. With 0.5 s of sweeps in the input, motion is visible as the
  streak an object leaves behind it;
- **one head for all classes**, like the single-head reference below. OpenPCDet's multi-head
  version (one head per group of similar classes) is a later experiment, not the first model.

**4. Training** (`configs/nuscenes_pointpillars.yaml`).
- One-cycle AdamW at a peak of 0.001, batch 4 (OpenPCDet's nuScenes values).
- Flips across both axes, rotation within ±0.3925 rad and scaling by 0.95–1.05 (OpenPCDet's
  nuScenes augmentations). Velocities are flipped, rotated and scaled with their boxes.
- 24 epochs, the "2x" schedule of the reference below.
- mmdetection3d's single-head loss weights: classification 1, box 1, direction 0.2, with the
  velocity numbers weighted 0.2.
- **No GT sampling and no class-balanced resampling (CBGS) in the first model.** The reference has
  neither. Both are later experiments.
- Anchors: each class's mean box size and center height over train_core's boxes with a LiDAR
  point (within 0.7 m of OpenPCDet's), with OpenPCDet's per-class matching thresholds.
- Output: per-class rotated NMS at IoU 0.2, at most 500 boxes per keyframe (the benchmark's
  limit).

**5. Evaluation.** `perceptnet/evaluation/nuscenes_metrics.py` grows from KITTI's three classes to
nuScenes' official detection benchmark:
- the 10 classes, at their official ranges (vehicles 50 m, pedestrians and two-wheelers 40 m,
  cones and barriers 30 m);
- velocity error (AVE) and attribute error (AAE). Attributes are not predicted by a network; they
  follow from the predicted speed and class (moving above 0.2 m/s, otherwise the class's usual
  state, as mmdetection3d does);
- the nuScenes Detection Score, NDS = (5 · mAP + Σ over the five error metrics of
  (1 − min(1, error))) / 10;
- AP for night scenes and for rain scenes (from the scene descriptions), the per-condition result
  the roadmap asks for;
- **a check against the official devkit,** as the KITTI metric is checked against KITTI's devkit
  (ADR-008). `scripts/nuscenes_devkit_check.py` builds seeded synthetic detections for all 6,019
  val keyframes; `scripts/nuscenes_devkit_eval.py` scores them with `nuscenes-devkit` and
  compares. **Passed on 2026-12-17:** mAP 50.778 and NDS 53.04 both ways, and every TP error and
  per-class AP equal to within 0.001. Getting there took four fixes, each now in the metric:
  - the devkit scores barrier headings modulo pi;
  - it measures ranges and center distances on the world's ground plane, not the vehicle's
    tilted plane;
  - its range limits are strict;
  - its bicycle-rack test is 3D.
- The final model's detections are also scored by the devkit, as N1 states.

**6. Reference.** Published PointPillars results on nuScenes val, checked on 2026-12-17:

| Model | Heads | mAP | NDS | Source |
|---|---|---|---|---|
| PointPillars, SECOND FPN, 2x | one | 34.33 | 49.1 | mmdetection3d model zoo |
| PointPillars, FPN, 2x | one | 39.7 | 53.2 | mmdetection3d model zoo |
| PointPillar-MultiHead | six | 44.63 | 58.23 | OpenPCDet model zoo |
| PointPillars, 10 sweeps | one | 28.8 | 44.8 | nuScenes paper (Caesar et al. 2020), val |

The first row is our architecture: the same backbone, one head, no CBGS. It is the parity target.

**Out of scope for the first model:** cameras (fusion or painting with all six), tracking on
nuScenes (AMOTA), CBGS, the multi-head. Each may follow as its own experiment.

## Consequences

- A second release line (v2.0.0, `perceptnet-nuscenes`) once the final model is scored on val.
- Training is long: about 28,000 frames of 10 sweeps per epoch. It runs as chained resumable
  segments on the cluster.
- The data needs permanent storage. Explorer's `/scratch` is subject to a monthly purge, so the
  392 GB copy and the runs must move to `/projects` or `/work`, or be re-downloaded if purged.
- The KITTI-form loader stays, for the transfer test.
- The TensorRT pillar plugin reads four floats per point. A five-feature model needs the
  point-width parameter that box painting planned (A8) before it can run as an engine.
