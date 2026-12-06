# ADR-002: Pure-PyTorch PointPillars over PointNet++ / spconv stacks

**Status:** Accepted

## Context
The LiDAR branch needs a 3D detector. Options:
- **PointNet++ / point-based** — operates on raw points; accurate but ~10× slower, with gather/sample ops that are awkward to deploy.
- **Voxel + sparse-conv (SECOND, PV-RCNN)** — strong accuracy but depends on `spconv`, which requires CUDA to even *import* on many builds and complicates portability.
- **PointPillars** — collapses the z-axis into vertical "pillars" and runs a **dense 2D CNN** on the resulting BEV pseudo-image. Production-proven, fast, hardware-friendly.

We also have a hard constraint: the package must import and shape-test on a CPU/MPS Mac, and train on a cloud GPU, with one codebase.

## Decision
Implement PointPillars in **pure PyTorch** — no `spconv`, `mmdet3d`, or OpenPCDet. PointPillars uses *dense* 2D convolution on a scattered pseudo-image, so sparse-conv libraries buy nothing here. Pillarization is `unique`/scatter indexing; the backbone is ordinary `Conv2d`/`ConvTranspose2d`.

## Consequences
- **+** `import perceptnet.models.lidar_branch` works on CPU/MPS; the forward pass is shape-testable locally (`tests/test_pointpillars.py`).
- **+** No fragile pinned `mmcv`/`spconv`/CUDA-compile step; trains unchanged on the GPU box.
- **+** ONNX-exportable dense graph (ADR-004).
- **~** The **BEV-IoU anchor assigner is pure NumPy**, but AABB-prefiltered (skip the exact rotated-polygon clip for non-overlapping pairs), so the full KITTI anchor grid (~330k anchors) assigns in ~0.4s on CPU — fast enough for real training without a CUDA IoU kernel. A GPU is still wanted for 2D-CNN backbone throughput, not for assignment.
- **−** Pillarization runs on CPU (MPS `unique`/scatter are unreliable) before features move to the compute device — a minor host↔device copy.

## Update: matching the reference implementation (December 2026)
The first KITTI model scored 73.1 / 44.4 / 58.1 Moderate 3D AP (R40; Car / Pedestrian /
Cyclist), 5–7 points below OpenPCDet's PointPillars, although it follows the same recipe
(one-cycle AdamW at 3e-3, GT sampling 15 / 15 / 15, the same anchors and matching thresholds).
Two checks placed the gap before any retraining:

- **The metric is right.** KITTI's official C++ devkit, run on the same predictions, gives
  the same AP to within 0.07 for LiDAR-only (and to 0.01 once the evaluator intersects boxes
  in the camera frame, as the devkit does; [ADR-008](ADR-008-evaluation-protocol.md)).
- **The pipeline is right.** OpenPCDet's released weights (`pointpillar_7728.pth`, read with
  `weights_only=True`), converted to this implementation's module names and run through
  PerceptNet's own data loading, decoding and NMS, then scored by KITTI's devkit, reach
  77.31 / 52.29 / 62.64 (R11) against the 77.28 / 52.29 / 62.68 OpenPCDet publishes. In
  R40 that is 78.41 / 51.42 / 62.90, which also shows that the spec's Pedestrian target
  (> 55) is above what the reference PointPillars reaches.

So the gap was in the model. Comparing it with the reference layer by layer turned up:

- **Misaligned deep features.** The spec's 80 m y-range gives 500 pillars; the backbone
  halves that to 250, 125 and 63 (rounded up), so the deepest branch up-samples to 252 rows
  and was resized to 250. That shifts its features sideways by up to ~0.6 m at the edges,
  a pedestrian's width. The pseudo-image is now zero-padded to 504 rows, every branch lands
  on the same grid, and the output is cropped back (`bev_pad_multiple: 8`). OpenPCDet's
  range (496 rows) divides by 8 and never had the problem.
- **A shallower backbone**: 3 / 5 / 5 convs per block instead of the paper's and OpenPCDet's
  4 / 6 / 6 (`backbone_layer_nums: [3, 5, 5]`, the convs after each strided one).
- **Smaller details**: 9 point features instead of 10 (the z offset from the pillar
  center), padded slots zeroed after the PFN's ReLU, PyTorch's BatchNorm defaults instead
  of eps 1e-3 / momentum 0.01, and GT sampling that could paste objects over unlabeled
  vans and trucks (it now avoids every labeled box).

Not a cause: the pillar caps. Across 800 val and train frames the most non-empty pillars
in one frame is 9,417, so the spec's 12,000 cap never triggers, and the 100-point cap
touches under 1% of points. The spec's range, caps and anchors are unchanged.

Pasting objects adds pillars, so the cap was checked again on augmented training frames
(`scripts/pillar_stats.py`, 600 train_core frames x 3 epochs each). It still never binds. With
the first models' GT sampling the median is 5,624 pillars, the 99th percentile 9,084 and the
maximum 9,897. With the parity bundle's sampling, which always draws its 15 candidates per
class, the figures are 6,254, 9,265 and 10,029. The clean val frames peak at 8,706. Training
therefore keeps densest-first selection: random selection was planned only for caps binding
on more than 0.5% of frames.

**Result.** Retrained with these changes (80 epochs, the same recipe), the LiDAR model scores
75.56 / 46.87 / 58.27, up from 73.13 / 44.40 / 58.10 (both as the devkit scores them): +2.4
Car, +2.5 Pedestrian, +0.2 Cyclist. That clears the spec's Car target (> 75) but leaves 3-5
points to the reference. The remaining difference found in training is the batch: OpenPCDet's
model was trained on 8 GPUs x 4 frames, 32 frames per optimizer step at the same learning rate,
this one on 4, so it takes 8x as many, noisier steps. `train.accumulate: 8` (gradient
accumulation, with BatchNorm still over 4 frames as on each of those GPUs) reproduces that
setup on one GPU.

**Batch of 32: not the missing piece.** Trained with `accumulate: 8` (80 epochs, on the
final recipe with point dropout from [ADR-006](ADR-006-modality-dropout.md)), the model
scores 75.03 / 45.15 / 53.34 (mAP 57.84) against 75.33 / 44.91 / 59.22 (59.82) for the same
recipe at batch 4 (this repository's evaluator, Moderate 3D R40, one run each). Car and
Pedestrian end level, but Cyclist is 5.9 points lower, and with an eighth of the optimizer
steps the larger batch also learns more slowly (mAP 41.0 vs 46.9 after 10 epochs). Batch 4
stays the default; whatever separates this model from the reference is not the batch size
alone.
