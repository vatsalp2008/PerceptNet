# PerceptNet

[![CI](https://github.com/vatsalp2008/PerceptNet/actions/workflows/ci.yml/badge.svg)](https://github.com/vatsalp2008/PerceptNet/actions/workflows/ci.yml)

**Production-grade multi-modal perception pipeline fusing camera and LiDAR for real-time 3D object detection and tracking.**

PerceptNet fuses RGB camera and LiDAR point clouds to perform 3D object detection, classification, and
multi-object tracking — mirroring the perception stack used in production autonomous-driving systems.
Each modality is processed independently (YOLO v8 for the camera, a PointPillars BEV backbone for
LiDAR), fused at the feature level via ROI-based late fusion, and the resulting detections are tracked
across time with a 3D Kalman filter + Hungarian association (AB3DMOT).

`PyTorch · PointPillars · YOLO v8 · ROI Fusion · AB3DMOT · TensorRT · ROS 2 · KITTI`

> ### Status
>
> Trained and evaluated on KITTI (December 2026). Every number below is measured: detection on
> the 3,769-frame val split, tracking on the 11 KITTI tracking val sequences that AB3DMOT uses.
> The JSON behind each table is in [`results/`](results/), and
> [`results/RESULTS.md`](results/RESULTS.md) has every table with Easy / Hard, BEV and R11.
>
> **Met:** fusion beats LiDAR-only by +3.9 mAP (Car +7.9, Pedestrian +6.4); the full pipeline
> runs in 17.4 ms (57.7 FPS) on an RTX A5000, inside every per-stage budget; losing the camera
> falls back to LiDAR-only accuracy; the tracker keeps 0–4 ID switches per class.
>
> **Missed:** the LiDAR-only baseline is below the spec's targets (Car 73.1 vs > 75, Pedestrian
> 44.4 vs > 55, Cyclist 58.1 vs > 60); fusion lowers Cyclist AP by 2.7; with half the LiDAR
> points dropped, fusion loses 15% of its mAP (spec: < 8%); INT8 loses 1.0 Car AP, so FP16 ships
> ([ADR-004](docs/ADR-004-tensorrt-int8.md)); the nuScenes loader is a stub, so there is no
> cross-dataset result.

---

## Architecture

```mermaid
flowchart TD
    IMG[RGB image] --> CAM["Camera Branch<br/>YOLO v8 + FPN"]
    PC[LiDAR point cloud] --> LID["LiDAR Branch<br/>Pillarize → PointPillars BEV"]
    CAM -->|FPN features| FUSE["Sensor Fusion<br/>ROI-based late fusion<br/>project → ROIAlign → MLP"]
    LID -->|3D proposals + BEV feats| FUSE
    FUSE --> DET["3D detections<br/>class · box · heading · conf"]
    DET --> TRK["AB3DMOT tracker<br/>3D Kalman + Hungarian"]
    TRK --> ROS["ROS 2<br/>/perception/objects"]
    TRK --> VIZ["Open3D / image viz"]
    TRK --> EVAL["KITTI mAP + MOTA"]
    DET --> TRT["TensorRT FP16/INT8"]
```

<details>
<summary>Text version (same flow)</summary>

```
[KITTI]
   ├── RGB frames ──► Camera Branch: YOLO v8 + FPN ──► 2D dets + image feature maps
   └── Point cloud ─► LiDAR Branch: Pillarize → PointPillars BEV → 3D proposals
                                  │
                                  ▼
                       Sensor Fusion (ROI-based late fusion)
                       project 3D proposals → image ROI → ROIAlign
                       → concat [LiDAR | image] features → MLP refine
                                  │
                                  ▼
                       3D detections (class, box, heading, conf)
                                  │
                                  ▼
                       AB3DMOT tracker (3D Kalman + Hungarian)
                                  │
            ┌─────────────────────┼───────────────────────┐
            ▼                     ▼                         ▼
   ROS 2 /perception/objects   Open3D / image viz    KITTI mAP + MOTA eval
                                                      TensorRT optimized inference
```

</details>

Full specification: [`Project_Perception_MultiModal_Fusion.md`](Project_Perception_MultiModal_Fusion.md).

---

## Results

Models are trained on KITTI's 3,712-frame `train` split and evaluated on the 3,769-frame `val`
split with the official protocol ([Evaluation protocol](#evaluation-protocol)). `make results`
copies a run's result files into [`results/`](results/) and rebuilds
[`results/RESULTS.md`](results/RESULTS.md).

### Detection — KITTI val, Moderate, 3D AP (R40)

| Setting | Car @0.7 | Pedestrian @0.5 | Cyclist @0.5 | mAP |
|---|---|---|---|---|
| Camera only (2D AP, YOLO v8m fine-tuned on KITTI) | 95.82 | 68.86 | 52.93 | 72.54 |
| LiDAR only (PointPillars) | 73.12 | 44.45 | 58.10 | 58.56 |
| **Fusion (PointPillars + ROI fusion head)** | **81.00** | **50.87** | 55.36 | **62.41** |
| Δ fusion − LiDAR | **+7.88** | **+6.42** | −2.74 | +3.86 |

Spec targets: LiDAR-only Car > 75, Pedestrian > 55, Cyclist > 60 (all missed); fusion Car ~77
(beaten) with a +2–5 point gain on Pedestrian and Cyclist (beaten on Pedestrian, negative on
Cyclist).

| Ablation | Car | Pedestrian | Cyclist | mAP |
|---|---|---|---|---|
| Fusion model, image removed at test time | 73.17 | 45.79 | 57.92 | 58.96 |
| Second stage trained without images | 73.20 | 45.81 | 58.89 | 59.30 |
| Fusion boxes, LiDAR scores (box refinement only) | 79.84 | 44.65 | 56.30 | 60.26 |
| Fusion boxes, fusion-head scores only | 78.12 | 48.60 | 51.34 | 59.35 |
| Camera only: monocular 3D fallback | 0.14 | 0.60 | 0.25 | 0.33 |

- **The image is what helps.** Trained without images, the same second stage adds 0.7 mAP to
  LiDAR-only; with images, 3.9.
- **Cars gain from localization, pedestrians from re-scoring.** Refining the boxes with image
  features lifts Car to 79.8 on its own. Combining the LiDAR and fusion-head scores (geometric
  mean, fixed before any val run) brings the Pedestrian gain and beats either score alone
  ([ADR-001](docs/ADR-001-roi-fusion.md)).
- **Cyclists lose.** The camera is weakest on them (2D AP 52.9), and fusion drops cyclists that
  LiDAR-only finds: with loose matching (IoU 0.25) it trails LiDAR-only by 9.9 Cyclist AP.
- **Losing the camera costs nothing extra.** With the image removed at test time the fusion
  model scores 58.96 mAP, slightly above LiDAR-only ([ADR-006](docs/ADR-006-modality-dropout.md)).
- **The camera-only fallback is a placeholder.** YOLO boxes lifted to 3D with class mean sizes
  and depth from box height score near zero at the official IoU (9.9 mAP with loose matching):
  enough to keep objects in the output during a LiDAR outage, not accurate boxes.

### Inference — RTX A5000, TensorRT 11.5

The RTX A5000 is an Ampere GA102 GPU, like the spec's reference RTX 3080. PointPillars on its
own, pillarization through NMS, one frame at a time: 50 warm-up and 500 timed runs over 50
val frames (20 runs on the CPU); AP on all 3,769 val frames.

| Metric | PyTorch CPU | PyTorch GPU | TRT FP32 | **TRT FP16** | TRT INT8 |
|---|---|---|---|---|---|
| Latency p50 (ms) | 688.8 | 12.6 | 10.9 | **9.4** | 9.2 |
| Latency p99 (ms) | 766.6 | 14.4 | 12.7 | **11.2** | 11.0 |
| FPS | 1.4 | 78.5 | 90.7 | **104.9** | 107.3 |
| Backbone + head p50 (ms) | 563.5 | 4.65 | 3.01 | **1.50** | 1.15 |
| 3D AP Car Mod. (R40) | — | 73.12 | 73.12 | **73.13** | 72.11 |
| Δ Car AP vs PyTorch FP32 | — | — | +0.00 | **+0.01** | −1.00 |
| Δ mAP vs PyTorch FP32 | — | — | +0.02 | **−0.01** | −0.46 |

INT8 is 0.2 ms faster than FP16 but loses 1.0 Car AP, which fails the spec's < 1% limit, so the
pipeline ships FP16 ([ADR-004](docs/ADR-004-tensorrt-int8.md)). The network itself takes only
1.5 ms of FP16's 9.4; pillarization, decoding and NMS take the rest.

Full pipeline with the TensorRT FP16 engines, one frame at a time (20 warm-up and 300 timed runs
over 50 val frames, a CUDA sync around each stage):

| Stage | p50 (ms) | p99 (ms) | Spec budget (ms) |
|---|---|---|---|
| Camera: YOLO v8m backbone + FPN | 3.16 | 3.98 | < 5 |
| LiDAR: PointPillars, decoding, NMS, proposal features | 11.12 | 12.76 | < 15 |
| Fusion head: ROI projection, ROIAlign, MLP, re-scoring | 1.54 | 1.86 | < 5 with tracking |
| Tracking: AB3DMOT, three classes | 1.32 | 2.53 | |
| **End to end, stages in sequence** | **17.40** | **18.89** | **< 25** |
| FPS (mean) | **57.7** | | > 40 |

With the PyTorch camera the pipeline takes 25.9 ms (39.2 FPS). The FP16 camera engine leaves
fusion AP unchanged (62.42 mAP with either camera).

### Modality robustness — KITTI val, Moderate 3D AP (R40)

Each corruption is seeded per frame, so both models see the same degraded input. mAP over Car,
Pedestrian and Cyclist; in brackets, the change from the model's own full-sensor score.

| Scenario | LiDAR only | Fusion | Fusion − LiDAR |
|---|---|---|---|
| Full sensors | 58.56 | **62.41** | +3.86 |
| Camera dropout (image features zeroed) | 58.56 | 58.96 (−6%) | +0.40 |
| LiDAR 50% point dropout | 46.79 (−20%) | **53.02** (−15%) | +6.24 |
| LiDAR 90% point dropout | 10.67 (−82%) | **18.19** (−71%) | +7.52 |
| Camera dropout + LiDAR 50% dropout | 46.79 (−20%) | 46.97 (−25%) | +0.19 |
| LiDAR missing (camera-only fallback) | 0.00 | 0.33 | +0.33 |

- **Fusion degrades more slowly than LiDAR-only.** With half the points dropped it loses 15% of
  its mAP against LiDAR-only's 20%, and its lead grows as the cloud thins (+3.9, +6.2, +7.5 mAP).
  The spec expected less than 8% against 31%: fusion loses more than hoped, LiDAR-only less.
- **Losing the camera falls back to LiDAR-only accuracy, not below it.** Without the image,
  fusion stays level with LiDAR-only, also when the LiDAR is degraded (46.97 vs 46.79): zero-filled
  image features are safe ([ADR-006](docs/ADR-006-modality-dropout.md)).
- **Without LiDAR the fallback keeps objects, not boxes** (0.33 mAP at the official IoU).

### Tracking — KITTI tracking val, AB3DMOT protocol

| | Car | Pedestrian | Cyclist |
|---|---|---|---|
| **Fused detections**: sAMOTA / MOTA | 93.79 / 87.22 | 80.83 / 74.47 | 68.67 / 61.80 |
| ID switches / fragmentations | 0 / 86 | 3 / 326 | 0 / 14 |
| **LiDAR-only detections**: sAMOTA / MOTA | 93.32 / 86.26 | 78.60 / 64.43 | 85.91 / 75.52 |
| ID switches / fragmentations | 3 / 42 | 4 / 242 | 0 / 24 |
| LiDAR-only, no ego-motion compensation: ID switches | 103 | 167 | 86 |
| Ground-truth boxes (tracker upper bound): MOTA / ID switches | 99.95 / 0 | 99.93 / 7 | 100.00 / 0 |

- Fused detections raise Pedestrian MOTA by 10 points (precision 94% vs 81%) and lower Cyclist
  MOTA by 14 (recall 65% vs 95%), as in detection.
- Ego-motion compensation keeps ID switches at 0–4 per class; without it there are 86–167
  ([ADR-003](docs/ADR-003-ab3dmot.md)).
- The spec's MOTA > 75 holds for cars with either detector and for cyclists with LiDAR-only
  detections (75.5); Pedestrian peaks just short, at 74.5 with fused detections.
- Caveat: the tracking sequences share drives with object-benchmark training frames, so these
  numbers are optimistic.
- Cross-checked: AB3DMOT's own evaluation script, run on the same result files, agrees with our
  port within 0.03 sAMOTA and 0.15 MOTA points on Python 3.12+. On older Python it reports lower
  sAMOTA (fused detections: 90.60 / 78.20 / 62.24) because of a floating-point artifact in its
  threshold sweep ([details](results/tracking/AB3DMOT_CROSSCHECK.md)).

### Figures

![Fused detections on KITTI val frame 001221: camera view and bird's-eye view](docs/figures/detection_fusion_001221.jpg)

*Fused detections on val frame 001221 (score ≥ 0.3). Camera view: ground truth in white,
predictions in green (car) and blue (cyclist). Bird's-eye view: ground truth in black,
predictions dashed, over the LiDAR points.*

![Tracking sequence 0008 in world coordinates: ground truth, LiDAR-only and fused tracks](docs/figures/tracks_0008.png)

*KITTI tracking sequence 0008 in world coordinates: ground-truth tracks, then AB3DMOT on
LiDAR-only and on fused detections (the tracks the MOT metrics count, at least 3 frames long).
A colour change along a path is an identity change.*

<details>
<summary>Training curves</summary>

![PointPillars training: losses and val AP](docs/figures/lidar_training.png)

*PointPillars, 80 epochs: losses, and val 3D AP every 10 epochs.*

![Fusion head training with and without images](docs/figures/fusion_training.png)

*Fusion second stage, 20 epochs, with images (solid) and without (dashed).*

</details>

---

## Quick start

```bash
# 1. Environment (macOS arm64 / Linux, Python 3.10–3.12; CPU is fine for the core)
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Tests (fast suite ~5 s; `-m slow` adds the end-to-end overfit check, ~1 min)
make test

# 3. Pipeline checks on the committed fixture, no download needed
make overfit            # LiDAR train -> decode -> NMS -> official eval: ~100 AP on 2 frames
make train-fusion-smoke evaluate-smoke

# 4. KITTI (manual download, see Dataset setup), then on a CUDA machine:
make gt-database        # GT-sampling database from the train split
make train-lidar        # PointPillars, 80 epochs, validates on val every 10
make train-camera       # optional: YOLO v8m fine-tuned on KITTI 2D boxes
make train-fusion       # ROI fusion head on the frozen LiDAR + camera branches
make evaluate robustness
make track              # needs the KITTI tracking download
make results            # copy the result JSONs into results/, write results/RESULTS.md
```

All training scripts resume with `--resume auto` and log to `<checkpoint_dir>/metrics.jsonl`
(training curves) plus MLflow. Slurm scripts for a GPU cluster are in
[`cluster/explorer/`](cluster/explorer/README.md). `make help` lists every target.

---

## Evaluation protocol

* **Splits.** Train on the standard 3,712-frame `train` split, report on the 3,769-frame `val`
  split (Chen et al., 3DOP), both shipped in `perceptnet/data/splits/`. The GT-sampling
  database and the YOLO fine-tune use `train` only.
* **Metric.** `perceptnet/evaluation/kitti_eval.py` ports the KITTI devkit logic: Easy /
  Moderate / Hard difficulty filters, Van and Person_sitting ignored for Car and Pedestrian,
  too-small detections ignored, DontCare regions for the 2D metric, IoU 0.7 / 0.5 / 0.5, and
  AP at 40 recall points (R40, current leaderboard) and 11 (R11, older papers). The headline
  number is Moderate 3D AP (R40). `scripts/evaluate.py --save-dir` also writes KITTI-format
  result files for an independent check with the official C++ devkit.
* **Field of view.** KITTI labels cover only the front camera's view, so LiDAR points and
  detections outside the image are dropped in training and evaluation.
* **Tracking.** `scripts/track.py` runs on AB3DMOT's 11 validation sequences of the KITTI
  tracking benchmark and scores them with a port of AB3DMOT's KITTI 3D MOT evaluation
  (`perceptnet/evaluation/kitti_mot.py`): 3D IoU >= 0.25 to match, KITTI's ignore rules
  (truncated / unknown-occlusion objects, Van for Car, DontCare regions, boxes under 25 px),
  sAMOTA / AMOTA / AMOTP over 40 recall levels, and MOTA, MOTP, ID switches and
  fragmentations at the best track-score threshold. Tracks are ego-motion compensated with
  the OXTS poses. `--save-dir` writes KITTI tracking-format results for AB3DMOT's own script,
  which agrees with the port ([cross-check](results/tracking/AB3DMOT_CROSSCHECK.md)).
  Caveat: the tracking sequences come from the same drives as some object-benchmark
  training frames, so detector-based tracking numbers are optimistic.

---

## Component status

| Component | Runs on | Status |
|---|---|---|
| Data loader, calibration, splits, FOV filter, GT sampling (Module 1) | CPU | ✅ implemented + tested |
| Camera branch — YOLO v8 pixel-aligned FPN features (Module 2) | CPU/MPS/GPU | ✅ YOLO v8m fine-tuned on KITTI 2D boxes (100 epochs): 2D AP 95.8 / 68.9 / 52.9 (Car / Ped / Cyc, Moderate) |
| LiDAR branch — PointPillars, direction classifier, rotated NMS (Module 3) | CPU test / GPU train | ✅ trained 80 epochs on KITTI: 3D AP 73.1 / 44.4 / 58.1, below the spec's targets |
| Fusion — ROI fusion head + training loop (Module 4) | CPU test / GPU train | ✅ trained 20 epochs on the frozen branches: 3D AP 81.0 / 50.9 / 55.4; refines the LiDAR proposals' boxes and re-scores them (geometric mean, ADR-001) |
| Camera-only fallback — monocular geometric lifting of YOLO boxes (Module 4) | CPU/GPU | ✅ tested; used when LiDAR is missing (`camera_only`, or automatically by `fusion` on an empty cloud); a simple geometric baseline: 0.3 3D mAP at the official IoU |
| Tracker — AB3DMOT + ego-motion compensation + KITTI tracking runner (Module 5) | CPU | ✅ on the 11 KITTI tracking val sequences with fused detections: MOTA 87.2 / 74.5 / 61.8, 0 / 3 / 0 ID switches |
| ONNX / TensorRT (Module 6) | ONNX on CPU / TRT on GPU | ✅ LiDAR engines FP32 / FP16 / INT8 (ModelOpt Q/DQ, head kept FP16) and a YOLO backbone + neck FP16 engine, built and benchmarked on an RTX A5000 (TensorRT 11.5); FP16 ships (INT8 fails the accuracy rule); full pipeline 17.4 ms, within every per-stage budget (ADR-004) |
| ROS 2 node + KITTI player (Module 7) | ROS 2 Humble in Docker | ✅ runs in `docker/Dockerfile.ros2` (arm64 + x86): player -> fusion -> per-class trackers -> `/perception/{objects,markers,camera_debug}`; `make ros2-track` replays a KITTI tracking drive with OXTS odometry for ego-motion-compensated tracking (checked on real frames of sequence 0001); `camera_only` mode runs on camera frames alone |
| Evaluation — official KITTI protocol, robustness study, KITTI 3D MOT (AB3DMOT protocol) | CPU | ✅ implemented + tested |

---

## Project structure

```
perceptnet/        data · models · tracking · fusion · evaluation · optimization · visualization · ros2
scripts/           train_lidar · train_fusion · train_camera · create_gt_database · evaluate · robustness · track
                   benchmark · export_onnx · visualize · plot_training · plot_tracks · report · collect_results · infer_ros
cluster/explorer/  Slurm jobs: env setup, GPU smoke test, training, evaluation, tracking, benchmark
configs/           kitti_pointpillars.yaml · fusion.yaml · ros2.yaml
results/           measured results: the JSON behind the README tables + RESULTS.md (`make results`)
tests/             unit tests + tests/fixtures/mini_kitti (committed, runs with zero download)
docs/              ADR-001 … ADR-008, architecture, figures
docker/            Dockerfile.cuda (training) · Dockerfile.ros2 (node)
```

---

## Architecture Decision Records

1. [ADR-001 — ROI-based late fusion](docs/ADR-001-roi-fusion.md)
2. [ADR-002 — Pure-PyTorch PointPillars](docs/ADR-002-pointpillars.md)
3. [ADR-003 — AB3DMOT for 3D tracking](docs/ADR-003-ab3dmot.md)
4. [ADR-004 — TensorRT INT8 + ONNX subgraph strategy](docs/ADR-004-tensorrt-int8.md)
5. [ADR-005 — Temporal synchronization](docs/ADR-005-temporal-sync.md)
6. [ADR-006 — Modality dropout design](docs/ADR-006-modality-dropout.md)
7. [ADR-007 — ROS 2 over ROS 1](docs/ADR-007-ros2.md)
8. [ADR-008 — Evaluation protocol: splits, camera FOV, official KITTI AP](docs/ADR-008-evaluation-protocol.md)

---

## Dataset setup

PerceptNet uses the **KITTI 3D Object Detection** benchmark. KITTI requires a free account, so the
data cannot be auto-downloaded.

1. Register at [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d).
2. Download: *left color images* (`image_2`), *Velodyne point clouds* (`velodyne`), *camera calibration*
   (`calib`), and *training labels* (`label_2`).
3. Unzip into:
   ```
   data/kitti/training/{image_2, velodyne, label_2, calib}
   data/kitti/testing/{image_2, velodyne, calib}
   ```
4. Run `make data` to verify the layout and frame counts.
5. For tracking, also download the *tracking* benchmark
   (`data_tracking_{velodyne,image_2,label_2,calib,oxts}`) into `data/kitti_tracking/training/`;
   `oxts` (GPS/IMU) gives the ego poses used for ego-motion compensation.

The committed `tests/fixtures/mini_kitti/` lets the test suite and demos run **without** downloading
anything.

---

*Built by Vatsal Patel · [github.com/vatsalp2008/PerceptNet](https://github.com/vatsalp2008/PerceptNet)*
