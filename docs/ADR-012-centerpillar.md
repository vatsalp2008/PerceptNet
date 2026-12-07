# ADR-012: CenterPillar, a second LiDAR detector for small objects

**Status:** Stopped at gate C3 (December 2026). It passed C0 (latency) and C2 (it trains), but with
full-length training it did not gain on pedestrians: −0.56 Pedestrian AP on dev against PointPillars
P3, and −6.07 on cyclists. It does not ship; the code stays, tested, for future work.

## Context

The spec asks for Pedestrian 3D AP > 55 (KITTI val, Moderate). The PointPillars model reaches
44.9. OpenPCDet's released PointPillars weights, run through this pipeline, reach 51.4, so even
the reference implementation misses the target. The recipe-parity bundle (ADR-002, adopted on
dev in B1) adds about 7.5 Pedestrian AP on dev, which still leaves a gap.

On 2026-12-05 the project chose to add a stronger detector (plan A2) rather than give up the
target. The spec names PointPillars' anchor head, so a center-based head is a documented deviation.

## Decision

**CenterPillar** (`perceptnet/models/centerpillar.py`, `configs/kitti_centerpillar.yaml`,
`model.type: centerpillar`) keeps from PointPillars:
- the spec's pillar grid and caps;
- the pillar feature net and the scatter, so the TensorRT pre-processing plugins (ADR-010) apply
  unchanged;
- `Backbone2D`, whose stride-2 output stays the fusion head's 384-d BEV feature map.

It replaces the anchor head with CenterPoint-style center heads in **groups**, each at its own
stride:
- **Cars at stride 2** (0.32 m cells, on the backbone's output);
- **Pedestrians and cyclists at stride 1** (0.16 m), on a high-resolution path: a stem on the
  pseudo-image plus the backbone features upsampled back to the pillar grid. The PointPillars
  paper used a separate network for small objects for the same reason: at stride 2 a pedestrian
  covers about 2 × 2 cells.

At every cell a group predicts a heatmap per class, the center's sub-cell offset, z, the log of
the size, the sine and cosine of the heading, and the IoU of its box.

**Training** (`center_targets.py`, `center_losses.py`):
- Gaussian heatmaps, radius by CenterNet's formula for the box's size in cells (overlap 0.1, at
  least 2 cells);
- CenterNet's focal loss on the heatmaps;
- L1 on the regression targets at center cells;
- L1 between the predicted IoU and the 3D IoU of the box decoded at the center with its ground
  truth.

`scripts/train_lidar.py` trains either model type with the same data pipeline and augmentation.
Weights are saved as `pointpillars.pth` (weights only) for either type: the evaluation scripts
load it with the run's own config.

**Decoding** needs no anchors:
1. sigmoid, then 3 × 3 max-pool peaks;
2. the top 500 per group;
3. scores rectified with the predicted IoU, `score^(1−α) · IoU^α`, α per class (0.5 until chosen
   on dev);
4. the same class-agnostic rotated NMS as the anchor model, for the rare peaks of one object that
   survive.

**Integration.** `CenterPillar.detect()` returns what `PerceptNet.propose` returns for PointPillars:
boxes, scores, labels, per-class probabilities, BEV features. A detection's class probabilities
are the heatmaps at its peak cell for its own group's classes, and at the cell under its center
on the other group's grid. Fusion, tracking, the ROS node and the benchmark need no changes. The
dense ONNX export names its outputs as `dense()` does, so a TensorRT engine of the backbone and
heads stands in for them (`dense_backend`).

## Gates

| Gate | What | Decision | Result |
|---|---|---|---|
| C0 | LiDAR stage on an RTX A5000 with a TensorRT FP16 network, before training | ≤ 13 ms (budget 15) | passed: 9.22 ms p50, 10.78 p99 |
| C2 | 20 epochs on train_core (`experiments.sh c1s`, P1's data recipe) | it trains: losses fall, dev AP well above zero | passed: dev 3D AP 66.76 / 50.13 / 71.04, mAP 62.64 |
| C3 | two seeds × 80 epochs on train_core (`experiments.sh c3`), with the data recipe PointPillars adopted in B3 (P3) | go if Pedestrian ≥ +3.0 dev AP over P3 with Car and Cyclist ≥ −1.0; iterate once at +1.5–3.0; stop below +1.5 | **stop**: Car −1.08, Pedestrian −0.56, Cyclist −6.07 (two seeds, dev) |

C3 was first written against P1. B3 then adopted P3 for PointPillars, so C3 was moved to P3's
recipe and P3 as the baseline before it ran (`experiments/hypotheses.md`).

If C3 stops, Pedestrian > 55 goes back to the project owner. If it goes, CenterPillar ships
opt-in until it beats PointPillars on every class within the latency budget (plan decision 4).

## Consequences

- **Second model family:** there are now two LiDAR detector families. Checkpoints, configs and
  engines say which they are (`model.type`, the ONNX output names).
- **TensorRT:** the pre-processing plugins already fit. An end-to-end CenterPillar engine needs
  the peak decode in the graph and RotatedNMSGather's NMS without the rotated IoU (modes `none` /
  `circle`), not yet built.
- **Compute:** the stride-1 path runs convolutions on the full 500 × 440 pillar grid, four times
  the cells of the backbone's first block. C0 measures whether it fits.
