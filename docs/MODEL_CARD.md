# PerceptNet v1.2.0 — model card

Three weight files make up PerceptNet's camera + LiDAR 3D detector and tracker inputs for the
KITTI classes Car, Pedestrian and Cyclist. `make weights` downloads them into `checkpoints/` and
checks their SHA-256 ([ADR-011](ADR-011-release.md)). v1.0.0's card is in the
[v1.0.0 release](https://github.com/vatsalp2008/PerceptNet/releases/tag/v1.0.0) and its numbers in
[`results/v1.0.0/`](../results/v1.0.0/).

| File (release asset) | Goes to | What it is |
|---|---|---|
| `pointpillars_v1.2.0.pth` (19.4 MB) | `checkpoints/pointpillars/pointpillars.pth` | PointPillars LiDAR detector |
| `fusion_head_v1.2.0.pth` (2.7 MB) | `checkpoints/fusion/fusion_head.pth` | ROI fusion head (second stage) |
| `yolov8m_kitti_v1.2.0.pt` (52.1 MB) | `checkpoints/camera/yolov8m_kitti.pt` | YOLOv8m fine-tuned on KITTI (camera branch) |

The LiDAR detector runs on its own. The fusion model needs all three files: the fusion head was
trained on these exact PointPillars proposals and YOLO features. It finds its camera weights by
SHA-256 and stops with an error if they are missing. It also warns if it gets LiDAR weights other than the
ones it was trained with.

**What changed from v1.0.0:** a stronger LiDAR model (+3.4 to +3.6 AP per class), a fusion head
trained on thinned scans, and a per-class decision on what fusion does. In v1.2 the fusion
model's *detections* are the LiDAR-only ones for every class; the fusion head re-scores
pedestrians for the *tracker* (below).

## Models

- **PointPillars** (Lang et al., 2019), with the architecture of OpenPCDet's KITTI model
  ([ADR-002](ADR-002-pointpillars.md)). Input: one Velodyne HDL-64E scan, x/y/z/intensity in
  the LiDAR frame. Settings (the spec's, unchanged from v1.0.0):
  - range x ∈ [0, 70.4] m, y ∈ [−40, 40] m, z ∈ [−3, 1] m;
  - 0.16 m pillars, at most 12,000 pillars per scan and 100 points per pillar;
  - three anchor classes, each at two rotations;
  - rotated NMS, class-agnostic, BEV IoU 0.01.

  Output: 3D boxes (x, y, z, l, w, h, yaw), class and score, plus 384-channel BEV features that
  the fusion head reads. With TensorRT the whole stage, points to detections, is one engine
  ([ADR-010](ADR-010-trt-plugins.md)).
- **Fusion head** ([ADR-001](ADR-001-roi-fusion.md)). For up to 100 LiDAR proposals per scan it
  projects each box into the image, pools 7×7 ROIAlign features from YOLO's stride-8 (P3) map and
  the proposal's BEV features, and outputs a box refinement and class probabilities. How they are
  used is recorded in the checkpoint:
  - **Detections:** every class passes through (`class_policy`: the LiDAR box, score and
    label, unchanged). The policy chosen on dev re-scored cyclists; on val that lost 6.2 AP, so
    the project owner passed them through too.
  - **Tracker input:** pedestrians are tracked on the head's plain re-scoring of the same frame
    (`tracker_input: {Pedestrian: plain}`: the geometric mean of the LiDAR and head
    probabilities, refined boxes), the other classes on the published detections
    ([ADR-003](ADR-003-ab3dmot.md)). Without an image the tracker takes the published
    detections.
- **YOLOv8m** (Ultralytics), fine-tuned from the COCO weights on KITTI's 2D boxes. Its role here
  is the fusion head's image features; it also feeds the camera-only fallback when the LiDAR is
  missing.

## Training data and recipe

- **Data:** KITTI 3D object detection, the 3,712-frame `train` split (Chen et al., 3DOP). LiDAR
  points and labels are limited to the front camera's field of view, which is all KITTI labels.
  Every model is its run's last epoch; nothing was selected on `val`
  ([ADR-009](ADR-009-experiment-protocol.md)). The recipes were chosen on `dev`, a held-out fifth
  of `train`'s drives, with two seeds per arm, then retrained on all of `train` (seed 0).
- **PointPillars** (`configs/kitti_pointpillars.yaml`): 80 epochs, AdamW with a one-cycle
  schedule (peak 3e-3), batch 4. Augmentation:
  - GT sampling of 15 candidates per class from a database of full scans, colliding pairs both
    dropped, pasted objects stood on each frame's estimated road plane;
  - flips, ±45° rotation, 0.95–1.05 scaling, points shuffled;
  - point dropout: half of the scans lose up to 60% of their points, and objects thinned below
    5 points become ignore regions ([ADR-006](ADR-006-modality-dropout.md));
  - PFN BatchNorm over the whole batch and each frame's loss normalized by its own positives.
- **YOLOv8m:** 100 epochs on KITTI `train` 2D boxes, the last epoch. This is the same fine-tune
  as v1.0.0's, whose `best.pt` (epoch 60) had been picked by Ultralytics on `val`; v1.2 ships
  `last.pt`. Ultralytics evaluated `val` after each epoch, which changes nothing in the weights.
- **Fusion head** (`configs/fusion.yaml`): 20 epochs on the frozen LiDAR and camera branches.
  Proposals come from the trained PointPillars plus 4 jittered copies of each ground-truth box
  with at least 5 points. Half of the training scans are thinned (up to 60%), and the camera is
  dropped for 20% of the frames.

## Evaluation (KITTI `val`, 3,769 frames, Moderate, 3D AP R40)

| | Car @0.7 | Pedestrian @0.5 | Cyclist @0.5 | mAP |
|---|---|---|---|---|
| LiDAR only (`pointpillars`) | 78.76 | 48.34 | 62.82 | 63.31 |
| Fusion (all three files): every class passed through | 78.76 | 48.34 | 62.82 | 63.31 |
| Camera 2D AP (`yolov8m_kitti`) | 95.61 | 69.06 | 50.34 | 71.67 |
| *v1.0.0 LiDAR only / fusion* | *75.33 / 81.25* | *44.91 / 51.25* | *59.22 / 55.92* | *59.82 / 62.81* |

KITTI's official C++ devkit agrees with these numbers within 0.01 AP. Other measurements:

- **Robustness:** with half of the LiDAR points dropped, LiDAR-only (and so fusion) keeps 58.46
  mAP (−8%). Without the camera fusion is unchanged; without the LiDAR it falls back to the
  monocular camera, which barely localizes (0.4 mAP).
- **Tracking** (AB3DMOT, KITTI tracking val, the `tuned` profile): MOTA 86.3 / 77.8 / 77.7 (Car /
  Pedestrian / Cyclist), 0 / 5 / 0 ID switches.
- **Speed:** on an RTX A5000 with TensorRT FP16 the full pipeline takes 5.1 ms per frame (5.8 ms
  with the code released with these weights), and the ROS 2 node 10 (13 p99) ms per scan.
- **nuScenes-mini, zero-shot:** 18.5 nuScenes mAP with one sweep, 27.9 with three sweeps at
  KITTI's sensor height (v1.0.0 fusion: 16.6 / 31.0).

The README and [`results/`](../results/) hold every table. KITTI `val` shares no drive with
`train`. Some KITTI tracking sequences do share drives with `train`, so the tracking numbers are
optimistic.

## Limitations

- **Spec targets missed:** Pedestrian 3D AP is 48.3 against the spec's target of > 55.
  OpenPCDet's PointPillars weights reach 51.4 through this pipeline, and CenterPillar, a stronger
  detector tried for it, was no better on dev ([ADR-012](ADR-012-centerpillar.md)).
- **Fusion adds nothing to KITTI detections.** On `val` the fusion head improves no class over
  this LiDAR model, so v1.2 passes every class through. The camera's contribution is the
  pedestrian tracker's input and the fallback. v1.0.0's fusion had the best Car AP (81.25).
- **Camera-only fallback:** a geometric placeholder, under 1 mAP at KITTI's IoU thresholds.
- **One sensor setup:** trained for one 64-beam LiDAR, one camera and their calibration, on
  daytime drives around Karlsruhe.
  - Zero-shot on nuScenes-mini (32 beams, Boston and Singapore) the model reaches 18.5 nuScenes
    mAP with one sweep. Other sensors need retraining or at least an adapted input
    ([ADR-008](ADR-008-evaluation-protocol.md)).
  - Night, rain and snow were not tested.
- **Not validated for safety-critical use.** These are research models. They are not meant for
  controlling a vehicle or for any decision affecting people's safety.

## Intended use

Research, education and benchmarking of camera + LiDAR perception on KITTI-like data, including
as a starting point for fine-tuning. Commercial use is not permitted (see Licenses).

## Licenses

These files are model weights, which the repository's MIT license for code does not cover.

- **`pointpillars_v1.2.0.pth`, `fusion_head_v1.2.0.pth`:** trained on KITTI, which is published
  under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The weights are
  released under the same license, so use is non-commercial, with attribution, and derivatives
  must be shared alike.
- **`yolov8m_kitti_v1.2.0.pt`:** fine-tuned from Ultralytics' YOLOv8m weights, which are licensed
  [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). AGPL-3.0 applies, and because the
  fine-tune used KITTI, so does CC BY-NC-SA 3.0.

Attribution for KITTI: A. Geiger, P. Lenz, R. Urtasun, *Are we ready for Autonomous Driving? The
KITTI Vision Benchmark Suite*, CVPR 2012. This is a description of the licenses involved, not
legal advice.

## Checksums (SHA-256)

```
82e0d873c82f64f893fe1b5d7053aa5d1908287a3b4018c847c8d0e286cbf52e  pointpillars_v1.2.0.pth
b43d497487b085b302f6081f6ddfe1f8d6275c5af08b9a643dacff3cfd89d381  fusion_head_v1.2.0.pth
5d752e0cb56db2cf1f1a3f72b0ee3514b9a8fba7bfda134c6e68fe9ef4056ea4  yolov8m_kitti_v1.2.0.pt
```

The same values are in `SHA256SUMS` on the release page and in
`perceptnet/weights_manifest.json`. `python scripts/download_weights.py --check` verifies a local
copy.
