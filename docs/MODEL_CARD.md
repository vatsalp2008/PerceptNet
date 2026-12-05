# PerceptNet v1.0.0 — model card

Three weight files make up PerceptNet's camera + LiDAR 3D detector for the KITTI classes
Car, Pedestrian and Cyclist. `make weights` downloads them into `checkpoints/` and checks
their SHA-256 ([ADR-011](ADR-011-release.md)).

| File (release asset) | Goes to | What it is |
|---|---|---|
| `pointpillars_v1.0.0.pth` (19.4 MB) | `checkpoints/pointpillars/pointpillars.pth` | PointPillars LiDAR detector |
| `fusion_head_v1.0.0.pth` (2.7 MB) | `checkpoints/fusion/fusion_head.pth` | ROI fusion head (second stage) |
| `yolov8m_kitti_v1.0.0.pt` (52.1 MB) | `checkpoints/camera/yolov8m_kitti.pt` | YOLOv8m fine-tuned on KITTI (camera branch) |

The LiDAR detector runs on its own. The fusion model needs all three files: the fusion head
was trained on these exact PointPillars proposals and YOLO features. It finds its camera
weights by SHA-256 and stops with an error if they are missing. It also warns if it gets
LiDAR weights other than the ones it was trained with.

## Models

- **PointPillars** (Lang et al., 2019), with the architecture of OpenPCDet's KITTI model
  ([ADR-002](ADR-002-pointpillars.md)). Input: one Velodyne HDL-64E scan, x/y/z/intensity
  in the LiDAR frame. Settings:
  - range x ∈ [0, 70.4] m, y ∈ [−40, 40] m, z ∈ [−3, 1] m;
  - 0.16 m pillars, at most 12,000 pillars per scan and 100 points per pillar;
  - three anchor classes, each at two rotations;
  - rotated NMS, class-agnostic, BEV IoU 0.01.

  Output: 3D boxes (x, y, z, l, w, h, yaw), class and score, plus 384-channel BEV features
  that the fusion head reads.
- **Fusion head** ([ADR-001](ADR-001-roi-fusion.md)). For up to 100 LiDAR proposals per
  scan it:
  1. projects each box into the image;
  2. pools 7×7 ROIAlign features from YOLO's stride-8 (P3) feature map;
  3. pools the proposal's BEV features;
  4. outputs a box refinement and class probabilities.

  The final score is the geometric mean of the LiDAR and head probabilities. Without an image
  it runs on zero-filled image features.
- **YOLOv8m** (Ultralytics), fine-tuned from the COCO weights on KITTI's 2D boxes. Its role
  here is the fusion head's image features; it also feeds the camera-only fallback.

## Training data and recipe

- **Data:** KITTI 3D object detection, the 3,712-frame `train` split (Chen et al., 3DOP).
  LiDAR points and labels are limited to the front camera's field of view, which is all KITTI
  labels. Classes: Car, Pedestrian, Cyclist.
- **PointPillars:** 80 epochs, AdamW with a one-cycle schedule (peak 3e-3), batch 4. It also
  used:
  - GT sampling of up to 15 objects per class;
  - flips, ±45° rotation and 0.95–1.05 scaling;
  - random point dropout: half of the scans lose up to 60% of their points
    ([ADR-006](ADR-006-modality-dropout.md)).
- **YOLOv8m:** 100 epochs on KITTI `train` 2D boxes. **Disclosure:** this file is
  Ultralytics' `best.pt`, epoch 60 of 100. Ultralytics picked that epoch on KITTI `val`
  mAP50-95 during the fine-tune, so the camera weights were selected on the split used to
  report results. The last epoch scores within 0.005 mAP50-95 of it. The fusion head was
  trained on this file, so v1.0.0 ships it. From v1.2 the camera is fine-tuned and selected
  without touching `val` ([ADR-009](ADR-009-experiment-protocol.md)).
- **Fusion head:** 20 epochs on the frozen LiDAR and camera branches. Proposals come from the
  trained PointPillars plus 4 jittered copies of each ground-truth box. The camera is dropped
  for 20% of the frames during training.

## Evaluation (KITTI `val`, 3,769 frames, Moderate, 3D AP R40)

| | Car @0.7 | Pedestrian @0.5 | Cyclist @0.5 | mAP |
|---|---|---|---|---|
| LiDAR only (`pointpillars`) | 75.33 | 44.91 | 59.22 | 59.82 |
| Fusion (all three files) | 81.25 | 51.25 | 55.92 | 62.81 |
| Camera 2D AP (`yolov8m_kitti`) | 95.82 | 68.86 | 52.93 | 72.54 |

KITTI's official C++ devkit agrees with these numbers within 0.02 AP. Other measurements:

- **Robustness:** with half of the LiDAR points dropped, fusion keeps 58.23 mAP (−7%) and
  LiDAR-only 53.09 (−11%).
- **Tracking:** with the AB3DMOT tracker on KITTI tracking val, MOTA is 87.2 / 74.9 / 61.2
  (Car / Pedestrian / Cyclist).
- **Speed:** on an RTX A5000 with TensorRT FP16 the full pipeline takes 17.5 ms per frame.

The README and [`results/`](../results/) hold every table. KITTI `val` shares no drive with
`train`. Some KITTI tracking sequences do share drives with `train`, so the tracking numbers
are optimistic.

## Limitations

- **Spec targets missed:** LiDAR-only Pedestrian AP is 44.9 against the spec's target of
  > 55, and Cyclist 59.2 against > 60.
- **Fusion and cyclists:** fusion lowers Cyclist AP by 3.3, because the camera is weakest on
  cyclists.
- **Camera-only fallback:** a geometric placeholder, at 0.3 mAP at KITTI's IoU thresholds.
- **One sensor setup:** trained for one 64-beam LiDAR, one camera and their calibration, on
  daytime drives around Karlsruhe.
  - Zero-shot on nuScenes-mini (32 beams, Boston and Singapore), fusion reaches 16.6 nuScenes
    mAP and 7.4 Car 3D AP. Other sensors need retraining or at least an adapted input
    ([ADR-008](ADR-008-evaluation-protocol.md)).
  - Night, rain and snow were not tested.
- **Not validated for safety-critical use.** These are research models. They are not meant for
  controlling a vehicle or for any decision affecting people's safety.

## Intended use

Research, education and benchmarking of camera + LiDAR perception on KITTI-like data,
including as a starting point for fine-tuning. Commercial use is not permitted (see
Licenses).

## Licenses

These files are model weights, which the repository's MIT license for code does not cover.

- **`pointpillars_v1.0.0.pth`, `fusion_head_v1.0.0.pth`:** trained on KITTI, which is
  published under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
  The weights are released under the same license, so use is non-commercial, with
  attribution, and derivatives must be shared alike.
- **`yolov8m_kitti_v1.0.0.pt`:** fine-tuned from Ultralytics' YOLOv8m weights, which are
  licensed [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). AGPL-3.0 applies, and
  because the fine-tune used KITTI, so does CC BY-NC-SA 3.0.

Attribution for KITTI: A. Geiger, P. Lenz, R. Urtasun, *Are we ready for Autonomous Driving?
The KITTI Vision Benchmark Suite*, CVPR 2012. This is a description of the licenses involved,
not legal advice.

## Checksums (SHA-256)

```
c6a03e08db77c22a3f23439338726677eedf879f86cab0d372adb3b2521df0e9  pointpillars_v1.0.0.pth
805d095e6e0592bf1acfda91868633c036b4072eb0def98c55cc9ba5b35f13d7  fusion_head_v1.0.0.pth
fd571955d6f259e6ab6ee8ea9c14327bbc6104af00dfdc8f5c62e6198a37f233  yolov8m_kitti_v1.0.0.pt
```

The same values are in `SHA256SUMS` on the release page and in
`perceptnet/weights_manifest.json`. `python scripts/download_weights.py --check` verifies a
local copy.
