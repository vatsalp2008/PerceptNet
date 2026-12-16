# PerceptNet

[![CI](https://github.com/vatsalp2008/PerceptNet/actions/workflows/ci.yml/badge.svg)](https://github.com/vatsalp2008/PerceptNet/actions/workflows/ci.yml)

**Production-grade multi-modal perception pipeline fusing camera and LiDAR for real-time 3D object detection and tracking.**

PerceptNet fuses RGB camera and LiDAR point clouds to perform 3D object detection, classification, and
multi-object tracking — mirroring the perception stack used in production autonomous-driving systems.
Each modality is processed independently (YOLO v8 for the camera, a PointPillars BEV backbone for
LiDAR), fused at the feature level via ROI-based late fusion, and the resulting detections are tracked
across time with a 3D Kalman filter + Hungarian association (AB3DMOT).

`PyTorch · PointPillars · YOLO v8 · ROI Fusion · AB3DMOT · TensorRT · ROS 2 · KITTI`

![The 3D viewer on KITTI tracking drive 0015: the LiDAR scan, and tracked cars, pedestrians and cyclists with ids, speeds and trails](docs/figures/viewer_chase_0015.webp)

*What the ROS node publishes on KITTI tracking drive 0015 (9.5 to 22 s, at a red light while
people cross), as the 3D viewer shows it: v1.2.0's tracks with their ids, speeds and four-second
trails, over the LiDAR scan.*

**See it:** [the project page](https://vatsalp2008.github.io/PerceptNet/), with an 80-second
explainer, and [the 3D viewer](https://vatsalp2008.github.io/PerceptNet/viewer/), which replays the
drive in the browser. You can turn a sensor off there, compare the tracks with human labels, or
see the whole drive stitched into one map. `make web-scene site-serve` runs it locally
([`site/`](site/)).

> ### Status
>
> v1.4.0, with v1.2.0's models, trained and evaluated on KITTI (December 2026). Every number
> below is measured: detection on the 3,769-frame val split, tracking on the 11 KITTI tracking
> val sequences that AB3DMOT uses, a zero-shot test on nuScenes-mini, and the ROS 2 node
> replaying a recorded drive.
> Recipes were chosen on `dev`, a held-out fifth of the training drives, and each final model was
> scored once on val ([ADR-009](docs/ADR-009-experiment-protocol.md)). The JSON behind each table
> is in [`results/`](results/), and [`results/RESULTS.md`](results/RESULTS.md) has every table
> with Easy / Hard, BEV and R11; v1.0.0's are in [`results/v1.0.0/`](results/v1.0.0/).
>
> **Met:** LiDAR-only Car 78.8 (> 75) and Cyclist 62.8 (> 60); tracking MOTA 86.3 / 77.8 / 77.7
> (Car / Pedestrian / Cyclist, > 75 for pedestrians) with 0–5 ID switches per class; with half
> the LiDAR points dropped, 7.7% of mAP lost (< 8%); the full pipeline runs in 5.1 ms (196 FPS)
> on an RTX A5000, inside every per-stage budget, with the whole LiDAR stage in one TensorRT
> engine (2.1 ms); the ROS 2 node keeps up with the 10 Hz sensor (10 ms per scan), fusing each scan
> with its own camera image.
>
> **Missed:** LiDAR-only Pedestrian (48.3 vs > 55), where OpenPCDet's PointPillars reaches 51.4
> through the same pipeline and a stronger detector tried for it (CenterPillar) was no better;
> fusion adds nothing to KITTI detections with this LiDAR model, so v1.2 passes every class
> through and uses the camera for the pedestrian tracker and the fallback; zero-shot on nuScenes
> the boxes rarely meet KITTI's IoU thresholds (18.5 nuScenes mAP), and NDS is not computed.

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

v1.2.0's models are trained on KITTI's 3,712-frame `train` split and evaluated on the 3,769-frame
`val` split with the official protocol ([Evaluation protocol](#evaluation-protocol)). Their recipes
were chosen on `dev`, a held-out fifth of `train`'s drives, with two seeds per arm
([`experiments/hypotheses.md`](experiments/hypotheses.md)). `make results` copies a run's result
files into [`results/`](results/) and rebuilds [`results/RESULTS.md`](results/RESULTS.md).

### Detection — KITTI val, Moderate, 3D AP (R40)

| Setting | Car @0.7 | Pedestrian @0.5 | Cyclist @0.5 | mAP |
|---|---|---|---|---|
| Camera only (2D AP, YOLO v8m fine-tuned on KITTI) | 95.61 | 69.06 | 50.34 | 71.67 |
| LiDAR only (PointPillars) | **78.76** | **48.34** | **62.82** | **63.31** |
| **Fusion, as shipped: every class passed through** | 78.76 | 48.34 | 62.82 | 63.31 |
| Fusion with the policy chosen on dev (not shipped) | 78.76 | 48.34 | 56.66 | 61.25 |
| ... the same head with the image removed | 78.76 | 48.34 | 64.40 | 63.83 |
| *v1.0.0: LiDAR only* | *75.33* | *44.91* | *59.22* | *59.82* |
| *v1.0.0: fusion* | *81.25* | *51.25* | *55.92* | *62.81* |
| *Reference: OpenPCDet's PointPillars weights, this pipeline* | *78.41* | *51.42* | *62.90* | *64.24* |

Spec targets: LiDAR-only Car > 75 and Cyclist > 60 (met), Pedestrian > 55 (missed). Fusion should
add to LiDAR-only; on KITTI val, with this LiDAR model, it does not.

- **The LiDAR model gained 3.4–3.6 AP on every class** and now matches OpenPCDet's reference
  weights on Car and Cyclist (+0.35, −0.08). Two changes, each chosen on dev: the parts of
  OpenPCDet's recipe we lacked, kept at the spec's settings (+5.5 dev mAP: GT sampling, road
  planes, BatchNorm, loss normalization), and point dropout that turns objects thinned away into
  ignore regions ([ADR-002](docs/ADR-002-pointpillars.md),
  [ADR-006](docs/ADR-006-modality-dropout.md)).
- **Pedestrians stay short of 55.** The reference reaches 51.4, and CenterPillar, a second
  detector with a stride-1 path for small objects, was no better on dev (−0.6 Pedestrian, −6.1
  Cyclist), so it stopped at its gate ([ADR-012](docs/ADR-012-centerpillar.md)).
- **Why fusion passes every class through.** The second stage decodes each class by a policy
  chosen on dev. There it lowered Car and Pedestrian by about 1 AP in every setting, so both passed
  through, and raised Cyclist by 6.0. On val the cyclist re-scoring went the other way (−6.2, and
  −7.7 at loose IoU: it ranks real cyclists down), so cyclists pass through too, by the project
  owner's decision. Fusion can no longer be worse than LiDAR-only. v1.0.0's head, on a weaker
  LiDAR model, had added +5.9 Car and +6.3 Pedestrian ([ADR-001](docs/ADR-001-roi-fusion.md)).
- **The head still serves the tracker.** Pedestrians are tracked on its re-scoring, which is more
  precise at the tracker's threshold (see Tracking).
- **The camera-only fallback is a placeholder.** YOLO boxes lifted to 3D with class mean sizes
  and depth from box height score 0.4 mAP at the official IoU (10.4 with loose matching): enough to
  keep objects in the output during a LiDAR outage, not accurate boxes.

### Inference — RTX A5000, TensorRT 11.5

The RTX A5000 is an Ampere GA102 GPU, like the spec's reference RTX 3080. PointPillars on its own,
points to detections, one frame at a time: 50 warm-up and 500 timed runs over 50 val frames; AP on
all 3,769 val frames ([`results/benchmark/`](results/benchmark/)).

| Metric | PyTorch GPU | TRT FP16, network only | TRT FP32, one engine | **TRT FP16, one engine** | TRT INT8, one engine |
|---|---|---|---|---|---|
| Latency p50 (ms) | 13.8 | 9.5 | 3.6 | **2.1** | 1.6 |
| Latency p99 (ms) | 15.3 | 11.0 | 3.7 | **2.1** | 1.6 |
| FPS | 72.1 | 104.4 | 275.8 | **487.0** | 632.3 |
| 3D AP Car / Ped / Cyc (Mod., R40) | 78.76 / 48.35 / 62.81 | 78.80 / 48.37 / 62.85 | 78.76 / 48.41 / 62.82 | **78.79 / 48.34 / 62.84** | 77.03 / 47.71 / 59.39 |

**One engine** runs the whole LiDAR stage in TensorRT: pillarization, the network, decoding, NMS and
the fusion head's features. The pre- and post-processing are TensorRT plugins that reproduce the
PyTorch code exactly on every val frame ([ADR-010](docs/ADR-010-trt-plugins.md)). With the
network-only engine, pillarization, decoding and NMS still run in PyTorch, partly on the CPU.

FP16 ships. A lower precision must stay within 1 AP of FP32 on every class
([ADR-004](docs/ADR-004-tensorrt-int8.md)); INT8 is 23% faster than FP16 but loses 1.7 Car and 3.4 Cyclist AP against FP32, so it
remains an option, not the default.

Full pipeline with the TensorRT FP16 engines, one frame at a time, the image given as its decoded
bytes as the ROS node gives it (one warm-up pass over the 50 val frames, then 300 timed runs, a
CUDA sync around each stage;
[`results/benchmark/benchmark_pipeline_NVIDIA_RTX_A5000.json`](results/benchmark/benchmark_pipeline_NVIDIA_RTX_A5000.json)):

| Stage | p50 (ms) | p99 (ms) | Spec budget (ms) |
|---|---|---|---|
| Camera: YOLO v8m backbone + FPN, from the image's bytes | 1.87 | 2.05 | < 5 |
| LiDAR: one engine, points to detections and features | 1.84 | 1.87 | < 15 |
| Fusion head: ROI projection, ROIAlign, MLP, decoding and the tracker's input, one CUDA graph | 0.60 | 0.62 | < 5 with tracking |
| Tracking: one copy to the host, AB3DMOT, three classes | 0.74 | 1.39 | |
| **End to end, stages in sequence** | **5.05** | **5.73** | **< 25** |
| FPS (mean) | **195.7** | | > 40 |

- **The second stage runs at a fixed size.** It works on the LiDAR engine's 100 padded
  detections, so it is captured once per image size in a CUDA graph and replayed: one launch
  instead of about sixty from Python. The detection count is read only at the end.
- **The tracker's input is in the graph too.** The pedestrians' second decoding, from the same
  head outputs, adds 0.16 ms to the stage; run after the graph from Python it took 0.5 ms (the
  stage 0.94 ms, the pipeline 5.81). Earlier timings: 5.20 ms with v1.0.0's models and no tracker
  input; before the fixed-size stage, 8.58 ms; with the network-only LiDAR engine, 17.45.
- **The camera takes the image's bytes** and converts them on the GPU through a 256-entry table
  that gives the network exactly the float path's input. From float images the camera takes
  3.15 ms.
- **Accuracy is unchanged** in the deployed path: fusion AP 78.79 / 48.34 / 62.84 with the
  TensorRT engines, against 78.76 / 48.35 / 62.81 in PyTorch.

### Modality robustness — KITTI val, Moderate 3D AP (R40)

Each corruption is seeded per frame, so both models see the same degraded input. mAP over Car,
Pedestrian and Cyclist; in brackets, the change from the model's own full-sensor score. The
shipped fusion model passes every class through, so it scores exactly the LiDAR-only column,
except with the LiDAR missing, where it falls back to the camera.

| Scenario | LiDAR only = fusion as shipped | Fusion with the dev policy (not shipped) |
|---|---|---|
| Full sensors | **63.31** | 61.25 |
| Camera dropout (image features zeroed) | 63.31 | 63.84 |
| LiDAR 50% point dropout | **58.46** (−8%) | 57.97 (−5%) |
| LiDAR 90% point dropout | 25.80 (−59%) | 28.81 (−53%) |
| Camera dropout + LiDAR 50% dropout | 58.46 (−8%) | 58.53 (−4%) |
| LiDAR missing (camera-only fallback) | 0.00; fusion as shipped 0.43 | 0.43 |

- **With half the LiDAR points gone, the model loses 7.7% of its mAP**, inside the spec's 8% (the
  spec expected 31% for LiDAR-only). Training on randomly thinned scans brought this down from
  20% in the first models ([ADR-006](docs/ADR-006-modality-dropout.md)).
- **The dev-policy head was the better one only on very thin scans** (+3.0 mAP at 90% dropout,
  mostly cyclists), and worse on full ones; v1.0.0's head had helped more as the cloud thinned
  (+9.5 at 90%).
- **Without LiDAR the fallback keeps objects, not boxes** (0.43 mAP at the official IoU).

### Tracking — KITTI tracking val, AB3DMOT protocol

As shipped: the `tuned` tracker profile (chosen on the ten other tracking sequences), pedestrians
tracked on the fusion head's re-scoring, cars and cyclists on the published (LiDAR) detections
([ADR-003](docs/ADR-003-ab3dmot.md)).

| | Car | Pedestrian | Cyclist |
|---|---|---|---|
| **As shipped**: sAMOTA / MOTA | 95.07 / **86.29** | 84.95 / **77.83** | 90.74 / **77.74** |
| ID switches / fragmentations | 0 / 22 | 5 / 166 | 0 / 30 |
| The same inputs, the spec's tracker settings: MOTA | 86.01 | 75.77 | 77.74 |
| LiDAR-only detections, the spec's settings: MOTA | 86.01 | 64.67 | 77.74 |
| Fusion with the dev policy, `tuned` (val's first look): MOTA | 86.26 | 65.73 | 63.35 |
| *v1.0.0 fusion: MOTA* | *87.16* | *74.90* | *61.20* |
| Ground-truth boxes (tracker upper bound): MOTA / ID switches | 99.95 / 0 | 99.93 / 7 | 100.00 / 0 |

- **Pedestrians: the head's re-scoring is worth 12 MOTA points** to the tracker (77.83 against
  65.73 on the passed-through detections, both `tuned`; precision 93% vs 82% at about the same
  recall), though it lowers their AP on dev. What the tracker takes is therefore
  chosen per class for MOTA, on the tuning sequences
  ([`scripts/compare_tracker_inputs.py`](scripts/compare_tracker_inputs.py)). The rule written for
  that choice said no; the project owner overrode it after a diagnostic showed why, and val was
  scored a second time, as logged in [`experiments/val_ledger.csv`](experiments/val_ledger.csv).
- **Cyclists track best on LiDAR-only detections** (recall 95%), +16.5 MOTA over v1.0.0. Car is
  0.9 below v1.0.0, whose head re-scored cars too.
- Ego-motion compensation keeps ID switches at 0–5 per class; without it there were 69–164 in
  v1.0.0 ([ADR-003](docs/ADR-003-ab3dmot.md)).
- These follow AB3DMOT's protocol: a track is kept or dropped whole, by a threshold picked
  afterwards. The ROS node publishes live, which scores 5–10 MOTA points lower on the tuning
  sequences (see the ROS 2 node below).
- Caveat: the tracking sequences share drives with object-benchmark training frames, so these
  numbers are optimistic.
- Cross-checked on the first model's result files: AB3DMOT's own evaluation script agrees with
  our port within 0.03 sAMOTA and 0.15 MOTA points on Python 3.12+. On older Python it reports
  lower sAMOTA because of a floating-point artifact in its threshold sweep
  ([details](results/v1.0.0/tracking/AB3DMOT_CROSSCHECK.md)).

### Zero-shot on nuScenes-mini

The KITTI-trained models, unchanged, on nuScenes-mini's 404 keyframes (front camera, LiDAR boxes
in its field of view), scored two ways: KITTI's Moderate 3D AP (R40) at KITTI's IoU thresholds,
and nuScenes' own metrics, which match by center distance and report the box errors separately
([ADR-008](docs/ADR-008-evaluation-protocol.md)). As shipped, fusion equals LiDAR-only here too.

| Setting | Model | 3D AP Car / Ped. / Cyc. | nuScenes mAP | Translation (m) / scale / heading (rad) error |
|---|---|---|---|---|
| As trained, one sweep | LiDAR only = fusion as shipped | 5.6 / 3.8 / 0.8 | 18.5 | 0.22 / 0.35 / 0.70 |
| | Fusion, dev policy (not shipped) | 5.6 / 3.8 / 7.1 | 27.4 | 0.20 / 0.35 / 0.78 |
| Three sweeps, cloud moved to KITTI's sensor height | LiDAR only | 5.3 / 10.2 / 0.8 | 27.9 | 0.29 / 0.34 / 0.69 |
| | Fusion, dev policy (not shipped) | 5.3 / 10.2 / 3.8 | 35.7 | 0.27 / 0.33 / 0.76 |
| ... and boxes scaled to nuScenes' mean sizes | LiDAR only | 4.3 / 11.8 / 8.3 | 27.9 | 0.29 / 0.26 / 0.69 |
| | Fusion, dev policy (not shipped) | 4.3 / 11.8 / 15.2 | 35.7 | 0.27 / 0.28 / 0.76 |
| *v1.0.0, one sweep / three sweeps* | *LiDAR only* | | *11.3 / 19.3* | |
| | *Fusion* | | *16.6 / 31.0* | |

- **Found, but not fitted.** KITTI's IoU thresholds put the transfer near zero. With loose IoU
  (Car 0.5, others 0.25) the LiDAR model reaches 34.1 Car 3D AP: the boxes are near the objects,
  but their size and heading do not match nuScenes' labels.
- **The sensor accounts for much of the gap.** nuScenes' LiDAR has 32 beams to KITTI's 64 and sits
  at another height; merging three sweeps and aligning the height adds 9 nuScenes mAP without any
  training on nuScenes. Simulating a 32-beam LiDAR in training helped here (+11 nuScenes mAP) but
  cost 3.7 Cyclist AP on KITTI dev, so it was not adopted (plan A5).
- **The dev-policy head helped most here** (+9 nuScenes mAP), but mostly on 23 Moderate cyclists,
  too few to rely on. NDS is not computed: it needs velocity and attribute outputs this detector
  does not have.

### ROS 2 node — a recorded KITTI drive replayed as a bag

`perceptnet_node` (fusion, the `tuned` tracker with ego-motion compensation) fed KITTI tracking
drive 0015 (376 frames, 37.6 s) from a ROS 2 bag, at the recorded rate and twice as fast
(`cluster/explorer/ros2_replay.sbatch`). The node draws the debug image and the RViz markers only
while something subscribes to them, so each setting ran without and with a viewer (two subscribers
standing in for RViz):

| Weights, GPU, backend | Viewer | Rate | Scans processed / skipped | Per scan, median / p99 | Input / model / tracking + objects / debug image |
|---|---|---|---|---|---|
| **v1.2.0**, RTX A5000, TensorRT FP16, one LiDAR engine | – | 1x | 369 / 7 | **8 / 11 ms** | 1 / 4 / 3 / 0 ms |
| v1.2.0, RTX A5000, TensorRT FP16, one LiDAR engine | – | 2x | 361 / 15 | 8 / 11 ms | 1 / 4 / 3 / 0 ms |
| v1.2.0, RTX A5000, TensorRT FP16, one LiDAR engine | ✓ | 1x | 370 / 6 | 13 / 17 ms | 1 / 4 / 4 / 3 ms |
| v1.0.0, RTX A5000, TensorRT FP16, one LiDAR engine | – | 1x | 368 / 8 | 10 / 12 ms | 2 / 5 / 2 / 0 ms |
| v1.0.0, RTX A5000, TensorRT FP16, network-only engine | – | 1x | 368 / 8 | 20 / 23 ms | 3 / 14 / 2 / 0 ms |
| v1.0.0, V100, PyTorch | – | 1x | 367 / 9 | 36 / 39 ms | 3 / 31 / 3 / 0 ms |

- **The node keeps up with the 10 Hz sensor, and with 2x**, fusing every scan with its own camera
  image. Every skipped scan falls among the first 50, while the stream starts.
- **The node tracks as the tracking numbers were measured.** Its tracker takes every detection
  from 0.1 up and runs the `tuned` profile; on the ten tuning sequences its tracks equal
  `scripts/track.py`'s exactly (MOTA 84.77 / 81.16 / 52.25, Car / Pedestrian / Cyclist, final
  models; `scripts/node_tracking_check.py`).
- **What it publishes is decided live.** AB3DMOT's MOTA keeps or drops a whole track by its mean
  score, with the threshold picked afterwards. A node has to decide frame by frame, so it publishes
  a track once its mean score so far reaches a per-class threshold chosen on the tuning sequences
  (Car 0.4, Pedestrian 0.15, Cyclist 0.55; `configs/tracking.yaml`). There its published tracks
  score 79.65 / 76.32 / 42.66 MOTA: deciding live costs 5–10 points against the protocol's
  numbers, which no causal rule tried (current score, running mean, latched, hysteresis, minimum
  hits) closed.
- **On val, scored once:** the node's tracks score 86.31 / 77.82 / 77.74 MOTA with the protocol's
  threshold afterwards, the tracking table's "As shipped" row within 0.02, and **80.69 / 76.09 /
  65.80 as published live**. That is what a subscriber receives.
- **Tracking takes about 2 ms per scan:** the `tuned` tracker coasts tracks through a missed frame,
  associates high-score detections first, and gets the pedestrians from a second decoding.
  Offline the node takes 7.2 ms per scan (9.0 ms p99) with two host synchronizations
  (`scripts/benchmark.py --node`); on a busier shared machine, up to 8.5 ms.
- **One LiDAR engine took 7 ms off every scan.** With pillarization, decoding and NMS inside the
  TensorRT engine (ADR-010), the model stage went from 14 to 4–5 ms per scan. The node's warm-up
  also runs the second stage on synthetic proposals: an engine keeps its own score threshold, so
  the empty warm-up scan no longer reaches ROIAlign and the fusion head, and the first real scan
  paid their set-up (25 s on a fresh node).
- **Nothing in a scan waits for the host.** The second stage runs at a fixed size from a CUDA
  graph, the camera network takes the image's bytes, and the points' upload and camera-view crop
  no longer wait for their count ([ADR-007](docs/ADR-007-ros2.md)).
- **The host was the bottleneck, not the model.** The same replay first took 46 ms per scan on
  the A5000 (76 ms p99), and the model 19 of it. Most of the rest came from two thread pools on
  the job's six CPUs: after each NumPy matrix product OpenBLAS's threads kept spinning, and
  PyTorch's next parallel region waited for cores. The node now gives BLAS one thread
  (`perceptnet.utils.limit_cpu_threads`). It also decodes scans in place, crops them to the
  camera's view on the GPU, runs the camera network alongside the LiDAR stage on a second CUDA
  stream, and copies the detections back in one transfer. Each change left the tracks
  bit-identical on the whole drive ([ADR-007](docs/ADR-007-ros2.md)).
- **Each scan is fused with the image of the same timestamp** ([ADR-005](docs/ADR-005-temporal-sync.md)).
  Getting there took four fixes outside the model, from a 171 ms message setter to the DDS
  transport ([ADR-007](docs/ADR-007-ros2.md)).

### What the node publishes: speed, uncertainty, health

- **`/perception/tracked_objects`** (`perceptnet_msgs/TrackedObjectArray`, `ros2_ws/src/perceptnet_msgs`):
  per track the id, class, score, box, velocity and speed in m/s, the 6x6 covariance of position
  and velocity, its age and detections, and whether this scan detected it or its box is predicted.
  `/perception/objects` (`vision_msgs/Detection3DArray`) is unchanged.
- **`/diagnostics`** once a second: how old each input is, the time per scan against the 100 ms
  budget, skipped scans, the working mode and GPU memory (`perceptnet/ros2/health.py`).

Speed against KITTI's labels on the 11 val sequences, the published tracks of v1.2's models,
scored once (`scripts/speed_check.py`, [`results/node/speed_val.json`](results/node/speed_val.json)).
The reference is each labelled object's motion over 0.6 s; label jitter leaves about 0.2 m/s of
noise in it:

| Class | Velocity error, median: all / moving / standing | First 1–2 detections | Velocity errors in the 95% ellipse | Position errors in the 95% ellipse |
|---|---|---|---|---|
| Car | 0.26 / 0.55 / 0.13 m/s | 1.06 m/s (1 in 10 over 9.2) | 0.93 | 0.96 |
| Pedestrian | 0.17 / 0.17 / 0.15 m/s | 1.05 m/s | 0.97 | 0.98 |
| Cyclist | 0.34 / 0.40 / 0.09 m/s | 1.90 m/s (8 cases) | 0.99 | **0.80** |

- **Speeds are good once a track has a few detections, and poor before.** The filter starts each
  track at zero velocity. Its covariance says so, which is what it is for: a planner should weight
  a speed by it.
- **The covariance is calibrated.** As the tracker keeps it, it was far too cautious for cars and
  cyclists (all of their errors inside the 95% ellipse) and too confident for pedestrian positions
  (75%). Per-class factors fitted on the tuning sequences (`covariance_scale` in
  `configs/tracking.yaml`) bring val to 93–99% for velocity. Cyclist positions are the exception
  at 80%: their factor rests on 270 matches.
- **It degrades instead of going quiet** ([ADR-006](docs/ADR-006-modality-dropout.md)). Without
  a camera image a scan runs LiDAR-only, and pedestrians are then published from a mean score of
  0.35 instead of 0.15, chosen on the tuning sequences. On val, scored once, pedestrians published
  without the camera reach MOTA 49.42 with it, against −150.42 with the camera's threshold (76.09
  with the camera). With no LiDAR scan for
  300 ms, camera images drive detection through the monocular fallback: a replay with the LiDAR cut
  for 12 s kept publishing tracked objects throughout, and `/diagnostics` reported each switch.
- **Tracking restarts when time jumps** (a bag looping back, or a pause over 1 s), so no track
  coasts across the gap. Ids keep counting up.
- **It holds steady for hours.** A 6-hour soak replayed the ten tuning drives back to back at
  10 Hz through the node's per-scan code, 215,788 scans on a P100 with PyTorch (`scripts/soak.py`,
  [`results/node/soak_6h.verdict.json`](results/node/soak_6h.verdict.json)): p99 59.8 ms in the first
  hour and 59.6 in the last, resident memory +5.8 MB per hour, at most 25 live tracks in both, and
  exactly one tracking restart at each of the 526 drive boundaries. One thing to plan for:
  PyTorch's allocator kept 11.6 GB of GPU memory reserved for 147 MB in use. It did not grow, but
  on a 12 GB card the node's own health report warns about it; a smaller or shared GPU needs the
  allocator capped.

### Figures

![One frame, step by step: YOLO's 2D boxes, the 3D detections in the image, the LiDAR pillars, the anchor head's per-class scores, and the 3D boxes from above](docs/figures/stages_0015_120.jpg)

*v1.2.0 on frame 120 of KITTI tracking drive 0015, one step at a time
(`scripts/explain_frame.py`).*
- *Top:* YOLO's 2D boxes, and the fused 3D detections (score ≥ 0.3) projected into the image.
- *Bottom, the 45 m in front of the car from above:* the scan's 0.16 m pillars, PointPillars'
  per-class scores (Car blue, Pedestrian pink, Cyclist amber), and the 3D detections.

![Tracked objects on KITTI tracking drive 0015: 3D boxes with track IDs in the camera image, and a bird's-eye view](docs/figures/tracks_fusion_0015.webp)

*v1.2.0's tracks on KITTI tracking drive 0015 (first 10 s), scored with AB3DMOT's protocol:
- the `tuned` profile;
- pedestrians on the fusion head's scores, cars and cyclists on the LiDAR detections;
- 3D boxes and track ids projected into the camera image, and the bird's-eye view.

`make video SEQ=0015` renders the whole drive.*

<details>
<summary>Training curves</summary>

![PointPillars training: losses and val AP](docs/figures/lidar_training.png)

*v1.0.0's PointPillars, 80 epochs: losses, and val 3D AP every 10 epochs.*

![Fusion head training with and without images](docs/figures/fusion_training.png)

*v1.0.0's fusion second stage, 20 epochs, with images (solid) and without (dashed).*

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

# 4. The released models, no training (data, licenses, limits: docs/MODEL_CARD.md)
make weights            # v1.2.0 weights into checkpoints/, SHA-256 verified; rerunning is a no-op
make evaluate           # their KITTI val AP: LiDAR only, fusion, camera removed (needs KITTI)
make visualize          # camera + BEV renders of val frames: ground truth vs predictions
make engines            # TensorRT engines for this GPU (CUDA + TensorRT); engines are never shipped
make ros2-build ros2-run   # the ROS 2 node on the fixture with the released LiDAR model

# 5. Training from scratch: KITTI (manual download, see Dataset setup), then on a CUDA machine:
make gt-database        # GT-sampling database (v2, full scans) and road planes from the train split
make train-lidar        # PointPillars with v1.2's recipe, 80 epochs, validates every 10 (on val by default)
make train-camera       # optional: YOLO v8m fine-tuned on KITTI 2D boxes
make train-fusion       # ROI fusion head on the frozen LiDAR + camera branches
make evaluate robustness
make track              # needs the KITTI tracking download
make video SEQ=0015     # that drive as an MP4: projected 3D tracks + bird's-eye view (needs ffmpeg)
make evaluate-nuscenes  # zero-shot on nuScenes-mini (see Dataset setup)
make benchmark          # latency + AP per backend: PyTorch CPU/GPU, TensorRT FP32/FP16/INT8 (sm_75+)
make results            # copy the result JSONs into results/, write results/RESULTS.md

# 6. ROS 2 (Docker): record a KITTI tracking drive as a bag, replay it into the node at 1x / 2x
make ros2-build && make ros2-record SEQ=0001 && make ros2-replay SEQ=0001 RATE=2.0
```

All training scripts resume with `--resume auto` and log to `<checkpoint_dir>/metrics.jsonl`
(training curves) plus MLflow. Slurm scripts for a GPU cluster are in
[`cluster/explorer/`](cluster/explorer/README.md). `make help` lists every target.

---

## Evaluation protocol

* **Splits.** Train on the standard 3,712-frame `train` split, report on the 3,769-frame `val`
  split (Chen et al., 3DOP), both shipped in `perceptnet/data/splits/`. The GT-sampling
  database and the YOLO fine-tune use `train` only. Recipes are chosen on `dev`, a fifth of
  `train`'s drives held out from `train_core`, with two seeds per arm and rules written before
  the runs; each final model is scored once on `val`, and every use of `val` is logged
  ([ADR-009](docs/ADR-009-experiment-protocol.md), [`experiments/`](experiments/)).
* **Metric.** `perceptnet/evaluation/kitti_eval.py` ports the KITTI devkit logic: Easy /
  Moderate / Hard difficulty filters, Van and Person_sitting ignored for Car and Pedestrian,
  too-small detections ignored, DontCare regions for the 2D metric, IoU 0.7 / 0.5 / 0.5, and
  AP at 40 recall points (R40, current leaderboard) and 11 (R11, older papers). The headline
  number is Moderate 3D AP (R40). Boxes are intersected in the camera frame, as the devkit
  does. `scripts/evaluate.py --save-dir` writes KITTI-format result files, and
  `cluster/explorer/kitti_devkit.sh` scores them with KITTI's official C++ devkit, which
  agrees with the port within 0.01 AP (R40 and R11) in every class, difficulty and metric for
  v1.2.0's models, and within 0.02 (0.04 R11) for v1.0.0's
  ([cross-check](results/eval/KITTI_DEVKIT_CROSSCHECK.md)).
* **Field of view.** KITTI labels cover only the front camera's view, so LiDAR points and
  detections outside the image are dropped in training and evaluation.
* **Tracking.** `scripts/track.py` runs on AB3DMOT's 11 validation sequences of the KITTI
  tracking benchmark and scores them with a port of AB3DMOT's KITTI 3D MOT evaluation
  (`perceptnet/evaluation/kitti_mot.py`): 3D IoU >= 0.25 to match, KITTI's ignore rules
  (truncated / unknown-occlusion objects, Van for Car, DontCare regions, boxes under 25 px),
  sAMOTA / AMOTA / AMOTP over 40 recall levels, and MOTA, MOTP, ID switches and
  fragmentations at the best track-score threshold. Tracks are ego-motion compensated with
  the OXTS poses. `--save-dir` writes KITTI tracking-format results for AB3DMOT's own script,
  which agrees with the port ([cross-check](results/v1.0.0/tracking/AB3DMOT_CROSSCHECK.md)).
  Caveat: the tracking sequences come from the same drives as some object-benchmark
  training frames, so detector-based tracking numbers are optimistic.
* **nuScenes, zero-shot.** `perceptnet/data/nuscenes_dataset.py` turns nuScenes-mini keyframes
  into KITTI-style frames (LiDAR in the vehicle's axes, the front camera resized to KITTI's focal
  length, KITTI's classes and difficulty rules), and `scripts/evaluate_nuscenes.py` scores the
  KITTI-trained models on them, unchanged, with the KITTI metric and with nuScenes' own
  center-distance AP and translation / scale / orientation errors
  (`perceptnet/evaluation/nuscenes_metrics.py`; three classes and the front camera only, no NDS)
  ([ADR-008](docs/ADR-008-evaluation-protocol.md)).

---

## Component status

| Component | Runs on | Status |
|---|---|---|
| Data loader, calibration, splits, FOV filter, GT sampling (Module 1) | CPU | ✅ implemented + tested |
| Camera branch — YOLO v8 pixel-aligned FPN features (Module 2) | CPU/MPS/GPU | ✅ YOLO v8m fine-tuned on KITTI 2D boxes (100 epochs, last epoch): 2D AP 95.6 / 69.1 / 50.3 (Car / Ped / Cyc, Moderate) |
| LiDAR branch — PointPillars, direction classifier, rotated NMS (Module 3) | CPU test / GPU train | ✅ trained 80 epochs on KITTI with OpenPCDet's recipe and point dropout: 3D AP 78.8 / 48.3 / 62.8; Car and Cyclist meet the spec's targets, Pedestrian does not (ADR-002, ADR-006) |
| Fusion — ROI fusion head + training loop (Module 4) | CPU test / GPU train | ✅ trained 20 epochs on the frozen branches; refines the LiDAR proposals' boxes and re-scores them by a per-class policy (ADR-001). On val it improves no class over LiDAR-only, so v1.2 passes every class through (3D AP 78.8 / 48.3 / 62.8) and gives the pedestrian tracker the head's re-scoring |
| Camera-only fallback — monocular geometric lifting of YOLO boxes (Module 4) | CPU/GPU | ✅ tested; used when LiDAR is missing (`camera_only`, or automatically by `fusion` on an empty cloud); a simple geometric baseline: 0.4 3D mAP at the official IoU (10.4 with loose matching) |
| Tracker — AB3DMOT + ego-motion compensation + KITTI tracking runner (Module 5) | CPU | ✅ on the 11 KITTI tracking val sequences, `tuned` profile: MOTA 86.3 / 77.8 / 77.7, 0 / 5 / 0 ID switches |
| ONNX / TensorRT (Module 6) | ONNX on CPU / TRT on GPU | ✅ one LiDAR engine from points to detections, with pillarization, decoding and NMS as TensorRT plugins that match the PyTorch code exactly (ADR-010): 2.1 ms per frame in FP16 on an RTX A5000 (TensorRT 11.5), plus a YOLO backbone + neck FP16 engine; FP32 / FP16 / INT8 built and measured, FP16 ships (INT8 loses 1.7 Car and 3.4 Cyclist AP against FP32, ADR-004); full pipeline 5.1 ms, within every per-stage budget |
| ROS 2 node + KITTI player (Module 7) | ROS 2 Humble in Docker / Apptainer | ✅ runs in `docker/Dockerfile.ros2` (arm64 + x86) and, on GPU clusters, `docker/perceptnet_ros2_cuda.def`: player -> fusion -> per-class trackers -> `/perception/{tracked_objects,objects,markers,camera_debug}` (tracked objects with velocity in m/s and a calibrated covariance) and `/diagnostics`; degrades to LiDAR-only without the camera and to the monocular fallback without the LiDAR; fuses each scan with the camera image of its timestamp (ADR-005); keeps up with a 10 Hz bag replay and with 2x on an RTX A5000 with TensorRT (8 ms per scan, 13 with a viewer; v1.0.0 on a V100 with PyTorch, 36 ms); tracks as `scripts/track.py` does and publishes each track live once its mean score reaches a per-class threshold; `make ros2-track` replays a KITTI tracking drive with OXTS odometry for ego-motion-compensated tracking; `camera_only` mode runs on camera frames alone |
| Evaluation — official KITTI protocol, robustness study, KITTI 3D MOT (AB3DMOT protocol), zero-shot nuScenes with nuScenes' metrics | CPU | ✅ implemented + tested; KITTI AP cross-checked against KITTI's devkit, MOT against AB3DMOT's script |

---

## Project structure

```
perceptnet/        data · models · tracking · fusion · evaluation · optimization · visualization · ros2
scripts/           train_lidar · train_fusion · train_camera · create_gt_database · evaluate · evaluate_nuscenes
                   robustness · track · benchmark · build_engines · export_onnx · visualize · plot_training
                   plot_tracks · render_tracks_video · report · collect_results · infer_ros
                   download_weights · prepare_release (release) · make_dev_split · tracking_overlap
                   estimate_road_planes · pillar_stats · convert_openpcdet_weights (experiments, ADR-009)
cluster/explorer/  Slurm jobs: env setup, training, evaluation, tracking, benchmark, nuScenes, KITTI devkit,
                   demo video, ROS 2 replay
configs/           kitti_pointpillars.yaml · fusion.yaml · ros2.yaml · diagnostics/ (reference geometry, not shipped)
experiments/       hypotheses, run registry and val ledger of the experiment protocol (ADR-009)
results/           measured results: the JSON behind the README tables + RESULTS.md (`make results`)
tests/             unit tests + tests/fixtures/mini_kitti (committed, runs with zero download)
docs/              ADR-001 … ADR-012, MODEL_CARD (released weights), architecture, figures
csrc/              TensorRT plugins (C++/CUDA, `make plugins`; ADR-010)
docker/            Dockerfile.cuda (training) · Dockerfile.ros2 (node) · perceptnet_ros2_cuda.def (node on
                   GPU clusters, Apptainer) · ros2_bag.sh (record / replay KITTI drives as ROS 2 bags) ·
                   fastdds_shm.xml (DDS over shared memory for the replay)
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
9. [ADR-009 — Experiment protocol: choose on a held-out dev split, report on val once](docs/ADR-009-experiment-protocol.md)
10. [ADR-010 — Pre- and post-processing as TensorRT plugins](docs/ADR-010-trt-plugins.md)
11. [ADR-011 — Releasing model weights](docs/ADR-011-release.md)
12. [ADR-012 — CenterPillar, a second LiDAR detector for small objects](docs/ADR-012-centerpillar.md)

The released weights are described in the [model card](docs/MODEL_CARD.md); changes per
release are in the [changelog](CHANGELOG.md).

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

For the zero-shot test, download **nuScenes-mini** (free account at
[nuscenes.org](https://www.nuscenes.org/nuscenes#download), non-commercial terms) and unpack it into
`data/nuscenes/{v1.0-mini, samples, sweeps}`. Only its tables, `LIDAR_TOP` and `CAM_FRONT` are read;
the nuScenes devkit is not needed.

The committed `tests/fixtures/mini_kitti/` lets the test suite and demos run **without** downloading
anything.

---

*Built by Vatsal Patel · [github.com/vatsalp2008/PerceptNet](https://github.com/vatsalp2008/PerceptNet)*
