# PerceptNet

[![CI](https://github.com/vatsalp2008/PerceptNet/actions/workflows/ci.yml/badge.svg)](https://github.com/vatsalp2008/PerceptNet/actions/workflows/ci.yml)

**Production-grade multi-modal perception pipeline fusing camera and LiDAR for real-time 3D object detection and tracking.**

PerceptNet fuses RGB camera and LiDAR point clouds to perform 3D object detection, classification, and
multi-object tracking — mirroring the perception stack used in production autonomous-driving systems.
Each modality is processed independently (YOLO v8 for the camera, a PointPillars BEV backbone for
LiDAR), fused at the feature level via ROI-based late fusion, and the resulting detections are tracked
across time with a 3D Kalman filter + Hungarian association (AB3DMOT).

`PyTorch · PointPillars · YOLO v8 · ROI Fusion · AB3DMOT · TensorRT · ROS 2 · KITTI`

> ### ⚠️ Status & Reproducibility — read this first
>
> **The full pipeline is implemented and verified end to end on CPU, but it has not been trained
> on KITTI yet, so every number in the results tables below is a TARGET, not a measured result.**
>
> What "verified" means here: on the committed 2-frame fixture, LiDAR training, decoding, the
> direction classifier, rotated NMS and the official-protocol evaluator take an untrained
> PointPillars to ~100 AP (`make overfit`, also a CI test), and the fusion head does the same
> with real YOLO features. That proves the pieces fit together and can learn. It says nothing
> about KITTI accuracy, which needs the dataset (free account, manual download) and a GPU run
> (`cluster/explorer/`). Cells are filled in only after such a run; see
> [Component status](#component-status).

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
[KITTI / nuScenes]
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

### Detection — KITTI val, Moderate difficulty (3D AP) — *TARGET, untrained*

| Setting        | Car @0.7 | Pedestrian @0.5 | Cyclist @0.5 |
|----------------|----------|-----------------|--------------|
| Camera only (2D AP) | — | — | — |
| LiDAR only (3D AP)  | _target ~75%_ | _target ~55%_ | _target ~60%_ |
| **Fusion (3D AP)**  | _target ~77%_ | _target ~59%_ | _target ~63%_ |
| Δ fusion − LiDAR    | — | _target +4%_ | _target +3%_ |

### Inference benchmark (single frame) — *TARGET, not measured*

| Metric          | PyTorch CPU | PyTorch GPU | TRT FP16 | TRT INT8 |
|-----------------|-------------|-------------|----------|----------|
| Latency p50 (ms)| —           | —           | —        | _target ~22_ |
| Latency p99 (ms)| —           | —           | —        | —        |
| FPS             | —           | —           | —        | _target >40_ |
| mAP (Car Mod.)  | —           | —           | —        | —        |
| mAP drop vs FP32| —           | —           | —        | _target <1%_ |

### Modality robustness — *TARGET, not measured*

| Scenario               | Car mAP (Mod.) | Δ vs full fusion |
|------------------------|----------------|------------------|
| Full fusion (baseline) | _target ~77%_  | —                |
| Camera dropout         | —              | —                |
| LiDAR 50% dropout      | —              | _target <8% drop_ |
| LiDAR 90% dropout      | —              | —                |
| LiDAR-only @ 50% drop  | —              | _target ~31% drop_ |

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
  the OXTS poses. `--save-dir` writes KITTI tracking-format results for AB3DMOT's own script.
  Caveat: the tracking sequences come from the same drives as some object-benchmark
  training frames, so detector-based tracking numbers are optimistic.

---

## Component status

| Component | Runs on | Status |
|---|---|---|
| Data loader, calibration, splits, FOV filter, GT sampling (Module 1) | CPU | ✅ implemented + tested |
| Camera branch — YOLO v8 pixel-aligned FPN features (Module 2) | CPU/MPS/GPU | ✅ tested; ⏳ KITTI fine-tune (`train_camera.py`) not run |
| LiDAR branch — PointPillars, direction classifier, rotated NMS (Module 3) | CPU test / GPU train | ✅ overfits the fixture to ~100 AP; ⏳ KITTI training not run |
| Fusion — ROI fusion head + training loop (Module 4) | CPU test / GPU train | ✅ overfits the fixture; second stage re-scores the LiDAR proposals (geometric mean) and starts as an identity refinement (ADR-001); ⏳ KITTI training |
| Camera-only fallback — monocular geometric lifting of YOLO boxes (Module 4) | CPU/GPU | ✅ tested; used when LiDAR is missing (`camera_only`, or automatically by `fusion` on an empty cloud); a simple baseline, low 3D AP by design |
| Tracker — AB3DMOT + ego-motion compensation + KITTI tracking runner (Module 5) | CPU | ✅ tested; oracle run on the 11 KITTI val sequences (GT boxes as detections): MOTA 99.9 / 99.9 / 100 (Car / Ped / Cyc), 0 / 7 / 0 ID switches; ⏳ with detector output |
| ONNX / TensorRT (Module 6) | ONNX on CPU / TRT on GPU | ✅ LiDAR engines FP32 / FP16 / INT8 (ModelOpt Q/DQ, head kept FP16) and a YOLO backbone + neck FP16 engine, built and benchmarked on an RTX A5000 (TensorRT 11.5); full pipeline within the spec's per-stage budget (ADR-004) |
| ROS 2 node + KITTI player (Module 7) | ROS 2 Humble in Docker | ✅ runs in `docker/Dockerfile.ros2` (arm64 + x86): player -> fusion -> per-class trackers -> `/perception/{objects,markers,camera_debug}`; `make ros2-track` replays a KITTI tracking drive with OXTS odometry for ego-motion-compensated tracking (checked on real frames of sequence 0001); `camera_only` mode runs on camera frames alone |
| Evaluation — official KITTI protocol, robustness study, KITTI 3D MOT (AB3DMOT protocol) | CPU | ✅ implemented + tested |

Legend: ✅ runs & tested here · ⏳ needs cloud NVIDIA GPU · 🔧 needs Linux + ROS 2.

---

## Project structure

```
perceptnet/        data · models · tracking · fusion · evaluation · optimization · visualization · ros2
scripts/           train_lidar · train_fusion · train_camera · create_gt_database · evaluate · robustness · track
                   benchmark · export_onnx · visualize · plot_training · plot_tracks · report · infer_ros
cluster/explorer/  Slurm jobs: env setup, GPU smoke test, training, evaluation
configs/           kitti_pointpillars.yaml · fusion.yaml · ros2.yaml
tests/             unit tests + tests/fixtures/mini_kitti (committed, runs with zero download)
docs/              ADR-001 … ADR-008, architecture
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
