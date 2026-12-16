# Changelog

All notable changes to PerceptNet. Versions follow [Semantic Versioning](https://semver.org);
released weights are listed with the release that ships them.

## [Unreleased]

## [1.4.0] — 2026-12-16

Code only: the weights are v1.2.0's, and `make weights` fetches the same files. The ROS node now
publishes each tracked object's velocity in m/s with a calibrated covariance on a new topic
(`/perception/tracked_objects`; `/perception/objects` is unchanged), reports its health on
`/diagnostics`, falls back to the camera when the LiDAR stops, publishes far fewer false
pedestrians when the camera stops, and passed a 6-hour soak.

### Added

- **Tracked objects with velocity and uncertainty** on `/perception/tracked_objects`
  (`perceptnet_msgs/TrackedObjectArray`, a new message package in `ros2_ws/src`): id, class, score,
  box, velocity and speed in m/s, the 6x6 position-velocity covariance, age, hits and coasting.
  Velocity uses the measured time between processed scans. On val, scored once
  (`scripts/speed_check.py`): median velocity error 0.26 / 0.17 / 0.34 m/s (Car / Pedestrian /
  Cyclist). The published covariance is the tracker's scaled per class (`covariance_scale`, fitted
  on the tuning sequences); on val it holds 93–99% of velocity errors in its 95% ellipse, and 80%
  of cyclist positions.
- **Health on `/diagnostics`** (`perceptnet/ros2/health.py`): input ages, time per scan against the
  100 ms budget, skipped scans, the working mode and GPU memory; lasting changes are logged.
- **A camera fallback when the LiDAR stops:** in `fusion`, after 300 ms without a scan, camera
  images drive detection through the monocular fallback until scans return.
- `perceptnet/ros2/topic_gate.py` drops a topic for a set window, to test outages.
- **Long stability runs:** `scripts/soak.py` replays the tuning sequences back to back for hours,
  and `scripts/soak_report.py` judges latency drift, memory growth, track state and restarts
  (`cluster/explorer/soak.sbatch`). A 6-hour run on a P100 passed: p99 59.8 ms in the first hour,
  59.6 in the last, memory +5.8 MB/h, one restart at each of 526 drive boundaries. PyTorch kept
  11.6 GB of GPU memory reserved for 147 MB in use, flat throughout.
- `scripts/speed_check.py` and `scripts/published_mota.py`: the node's speed error, covariance
  honesty and published MOTA from detection caches.

### Changed

- **Pedestrians published from scans without their camera image need a mean score of 0.35**
  (`publish_camera_off` in `configs/tracking.yaml`), chosen on the tuning sequences: live MOTA
  48.34 there, against −84.11 with the camera's 0.15. On val, scored once: 49.42, against −150.42
  (`scripts/published_mota.py`). Cars and cyclists are unchanged.
- **Tracking restarts when time jumps** back or forward by more than 1 s (a bag looping): new
  trackers, the publisher's state forgotten, ids still counting up.
- Track states carry the Kalman covariance of position and velocity (both backends).

## [1.3.0] — 2026-12-15

Code only: the weights are v1.2.0's, and `make weights` fetches the same files. New: a project page
and a 3D web viewer of a tracking drive, with what-if replays (sensors failing) and the tools behind
them; live publishing rules with hysteresis and minimum hits; and the val MOTA of what the ROS node
publishes. Experiment A7 (the camera for pedestrians only) is recorded: not adopted.

### Added

- **A project page and an 80-second explainer**, published on GitHub Pages
  (https://vatsalp2008.github.io/PerceptNet/), with the 3D viewer at `/viewer/`:
  - the page has the explainer, the steps of one frame, clips of a sensor failing, meters against
    each goal, and the latency split;
  - `scripts/publish_site.sh` publishes `site/` and its KITTI-derived data to the `gh-pages`
    branch only.
- **What-if views**:
  - `scripts/whatif_detections.py` runs the v1.2 detector with 50% / 90% of the laser points
    removed, the camera off or the laser off;
  - the viewer replays each as a track set, and draws predicted (coasting) boxes dashed.
- `scripts/explain_frame.py`: one frame's steps as pictures (YOLO boxes, pillars, the anchor
  head's per-class scores, 3D boxes). `scripts/capture_viewer.py` records the viewer or a timed
  composition (`site/explainer/`) with headless Chrome, then ffmpeg.

- **A 3D web viewer of a tracking drive** (`site/viewer/`, three.js, no build step). It replays a
  KITTI drive in the browser:
  - the 360° LiDAR scan, and the node's tracks with ids, speeds and trails;
  - the camera image with the same boxes projected into it;
  - toggles for ground truth, raw detections, the tracks the live filter still holds back, and
    tracking without ego-motion compensation;
  - chase, orbit, top-down and driver cameras, and a map mode that stitches the whole drive into one
    point cloud with every object's path.

  `scripts/export_web_scene.py` (`make web-scene`, `make site-serve`) writes its data. It replays
  the node's trackers and publishing rule over `scripts/track.py`'s cached detections, and on drive
  0015 its tracks equal `track.py`'s (`--check-results`). The data is derived from KITTI (CC BY-NC-SA
  3.0) and is not committed.
- **Live publishing rules with hysteresis and a minimum number of hits** (experiment A4c,
  [ADR-003](docs/ADR-003-ab3dmot.md)). A `publish` entry in `configs/tracking.yaml` may be
  `{start, keep, min_hits}`: start publishing a track at one mean score, keep it published down to
  a lower one, and only after a number of detections. `scripts/choose_publish_thresholds.py`
  scores these rules with each tuning sequence held out, breaks the gap to AB3DMOT's protocol into
  misses, false positives and ID switches, and draws a fixed-lag curve (what publishing d scans
  late would buy). Not adopted: held out, no rule beat today's thresholds by the 1.0 MOTA asked
  for, so they are unchanged. One scan of delay would buy about 1 MOTA for cars; the node keeps
  none.
- `kitti_mot.prepare_sequences` / `errors_with_rows` score many subsets of the same tracker
  output without recomputing 3D IoUs, equal to `errors_per_sequence` of the filtered output.
- **Experiment A7, the camera for pedestrians only** ([ADR-001](docs/ADR-001-roi-fusion.md)): A6's
  cross-fitted head, using the image for pedestrians and passing cars and cyclists through. Not
  adopted: on two fresh seeds on dev, pedestrians gained 1.56 AP over LiDAR-only, but the interval
  [−1.36, +6.34] is not above zero. The shipped weights are unchanged.
  `compare_arms.py --min-gain Pedestrian=1.0` checks A7's rule: a class named there must also reach
  that gain, with its bootstrap interval above zero.
- Track frames from `scripts/track.py` and the node's track dicts carry each track's `hits`.
- `cluster/explorer/nuscenes_fetch.sh` downloads and unpacks nuScenes v1.0-trainval on the
  cluster's transfer node, resuming and skipping what is done. It reads the signed download links
  from a private file and never prints, logs or passes them as arguments
  (`tests/test_nuscenes_fetch.py`).

### Changed

- **What the node publishes, scored once on val** (logged): MOTA 80.69 / 76.09 / 65.80 (Car /
  Pedestrian / Cyclist) as published live. With the protocol's threshold afterwards, the node's
  tracks score 86.31 / 77.82 / 77.74, the shipped tracking numbers within 0.02.
  `node_tracking_check.py --seqs val` names the 11 val sequences.
- README: the 3D viewer's chase view leads, with links to the page and the viewer; v1.2's
  frame-by-frame steps replace v1.0.0's detection and world-track figures.

## [1.2.1] — 2026-12-12

Code only: the weights are v1.2.0's, and `make weights` fetches the same files. The pipeline is
0.8 ms faster (5.05 ms), the ROS node tracks as tracking was evaluated, and experiment A6
(cross-fitted camera features for the fusion head) is recorded: not adopted.

### Added

- **Cross-fitted camera features for the fusion head** (experiment A6,
  [ADR-001](docs/ADR-001-roi-fusion.md)): `scripts/make_folds.py` splits a split into two
  drive-disjoint folds balanced on Moderate pedestrians and cyclists (`train_core_fold{0,1}`,
  `train_fold{0,1}` committed with provenance), and `train_fusion.py --camera-folds W0 W1
  --fold-splits S0 S1` gives each training frame features from the camera fine-tuned on the other
  fold. The head records the fold cameras by name and SHA-256. Not adopted: on dev the image now
  helps pedestrians (+4.6 AP, interval above zero) but costs cars about 2, and fusion mAP was 1.2
  below the usual recipe. The shipped weights are unchanged.
- **A per-class fusion policy must beat LiDAR-only by more than chance:**
  `select_fusion_policy.py --mapping` keeps a non-passthrough preset only if the drive-level
  bootstrap interval of (preset − LiDAR-only) on dev is above zero, the check that would have
  rejected v1.2's cyclist re-scoring.
- `compare_arms.py --modality-a / --modality-b` compares two modalities of the same runs (fusion
  against LiDAR-only, image on against zeroed), with the same paired drive-level bootstrap.

### Changed

- **The ROS node tracks as tracking was evaluated.** Its tracker takes every detection from 0.1 up
  (`confidence_threshold`, was 0.5), and it publishes a track once its mean score so far reaches a
  per-class threshold chosen on the tuning sequences (`perceptnet/tracking/publish.py`, the
  profile's `publish` map, `scripts/choose_publish_thresholds.py`). `scripts/node_tracking_check.py`
  runs the node's code over tracking sequences: on the tuning sequences its tracks equal
  `scripts/track.py`'s, and the published ones score 5–10 MOTA points below AB3DMOT's post-hoc
  protocol. A bag replay still keeps up at 1x and 2x (8 ms per scan, 11 ms p99).

- **The tracker's rows run in the fusion stage's CUDA graph.** With a tracker input
  (`PerceptNet.tracker_parts`, `fusion_stage.take_detections`), the pedestrians' second decoding
  is captured with the rest of the stage instead of running after it from Python: the stage takes
  0.60 ms instead of 0.94, the pipeline 5.05 ms (5.73 p99) on an RTX A5000, and the ROS node's
  scan 6.66 ms offline instead of 6.91. Outputs are unchanged: the tracks are bit-identical and
  fusion AP is the same.

## [1.2.0] — 2026-12-09

New weights from a recipe chosen on a held-out split, the whole LiDAR stage in one TensorRT engine,
and a 5.8 ms pipeline. 1.1.0, planned as a code-only release, was folded into this one.

### Models (release assets; `make weights`)

Chosen on `dev` (two seeds per arm, [ADR-009](docs/ADR-009-experiment-protocol.md)), retrained on
`train`, last epoch; each scored once on KITTI val (Moderate, R40, Car / Pedestrian / Cyclist):

- **PointPillars:** 78.76 / 48.34 / 62.82 (v1.0.0: 75.33 / 44.91 / 59.22). The recipe bundle that
  matches OpenPCDet's (B1, +5.5 dev mAP) with point dropout that never trains on objects thinned
  away (B3). Car and Cyclist now meet the spec; Pedestrian (> 55) does not.
- **ROI fusion head:** trained on thinned scans (A3's H1). Every class passes through, so the
  fusion model's detections are the LiDAR-only ones: the cyclist re-scoring chosen on dev (+6.05)
  lost 6.16 on val, and the project owner passed cyclists through as well. Pedestrians are tracked
  on the head's plain re-scoring.
- **YOLOv8m fine-tuned on KITTI:** the same fine-tune as v1.0.0, its last epoch instead of the
  epoch Ultralytics picked on val. 2D AP 95.61 / 69.06 / 50.34 (v1.0.0's: 95.82 / 68.86 / 52.93).
- **Tracking** (AB3DMOT val, `tuned` profile): MOTA 86.29 / 77.83 / 77.74 (v1.0.0: 87.16 / 74.90 /
  61.20). The spec's Pedestrian MOTA > 75 is met.

Licenses, data, limitations and checksums: [docs/MODEL_CARD.md](docs/MODEL_CARD.md). v1.0.0's
measurements are kept in `results/v1.0.0/`.

### Added

- **Per-class tracker inputs** (`tracker_input` in `configs/fusion.yaml`, recorded in the fusion
  head): a class's tracker takes the published detections or the head's plain re-scoring of the
  same frame, decoded from the same head pass (`PerceptNet.tracker_detections`), with no extra
  host synchronization. Chosen with `scripts/compare_tracker_inputs.py` on the tuning sequences
  (plan A4b), which also counts each source's errors per sequence
  (`perceptnet.evaluation.kitti_mot.errors_per_sequence`).
- **Per-class tracker settings** (`TrackerConfig`, `configs/tracking.yaml`): two-stage association,
  `min_hits`, coasting and measured Kalman noise, tuned on the ten non-val tracking sequences
  (`scripts/tune_tracker.py`, [ADR-003](docs/ADR-003-ab3dmot.md)).
- **Recording decisions in a head:** `scripts/set_fusion_policy.py --set CLASS=PRESET` and
  `--tracker-input CLASS=SOURCE`, each with a `--reason` kept in the checkpoint next to the dev
  selection's report.

- **TensorRT plugins** ([ADR-010](docs/ADR-010-trt-plugins.md)): `libperceptnet_trt_plugins.so`
  (`make plugins`) with pillarization (`Pillarize`, `PillarFeatureScatter`) and post-processing
  (`AnchorTopK`, `RotatedNMSGather`) as TensorRT plugins.
  - On all 3,769 KITTI val frames they reproduce the PyTorch reference exactly: the same pillars,
    candidates, keep lists and features.
  - On an RTX A5000, in a CUDA graph, they take 0.27 ms per scan for pre-processing and
    0.12–0.14 ms for post-processing. The PyTorch path spends about 3.5 and 4.7 ms on the same
    work.
  - `scripts/plugin_parity.py` checks them against `perceptnet/optimization/plugin_reference.py`.
- **End-to-end LiDAR engine** ([ADR-010](docs/ADR-010-trt-plugins.md)): one TensorRT engine runs the
  whole LiDAR stage, from points to detections and the fusion head's BEV features
  (`perceptnet/optimization/e2e_engine.py`, `TRTLidarE2E`, `PerceptNet.use_lidar_engine`).
  - On an RTX A5000 the stage takes 2.05 ms (2.13 ms p99), against 10.0 ms with the dense FP16
    engine, and synchronizes with the host once.
  - KITTI val AP stays within 0.11 of PyTorch FP32 on every class.
  - `make engines` builds it when the plugin library exists; the ROS node and
    `scripts/benchmark.py` (`trt-e2e-*` backends) recognize it by its sidecar.
- **Batched tracker (opt-in):** `Tracker(backend="batched")` gives the same tracks with each
  frame's work on arrays (`perceptnet/tracking/batched.py`; `scripts/track.py --tracker-backend`,
  the node's `tracker_backend` parameter, `scripts/benchmark.py --node --tracker-backend`).
  - Its KITTI tracking files and MOT summaries are identical to the reference's on all 21 tracking
    sequences.
  - It pays off only with many objects per class, so the reference stays the default. In the ROS
    node on drive 0015 tracking takes 2.26 ms with it and 1.48 ms with the reference; with 20 /
    5 / 2 objects per class it takes 0.69 ms against 0.92.
- **Mixed-precision INT8:** `scripts/benchmark.py --int8-keep-fp16` keeps more layers in FP16.
- **CenterPillar** ([ADR-012](docs/ADR-012-centerpillar.md)): a second LiDAR detector aimed at
  pedestrians and cyclists (`model.type: centerpillar`, `configs/kitti_centerpillar.yaml`). It
  keeps PointPillars' pillars and backbone and adds CenterPoint-style center heads, with
  pedestrians and cyclists on a stride-1 path. `scripts/train_lidar.py`, evaluation and
  `PerceptNet` take either detector. It stopped at its gate C3: on dev it was no better on
  pedestrians (−0.56) and worse on cyclists (−6.07) than PointPillars, so it does not ship.
- **Per-class fusion policies:** per class, a score source and a box source, or passthrough
  (the LiDAR detections unchanged). Chosen on dev with `scripts/cache_fusion_outputs.py` and
  `scripts/select_fusion_policy.py` on the two-seed means, and recorded in the heads they were
  chosen for (`scripts/set_fusion_policy.py`).
  - `build_perceptnet` applies a head's own policy; `class_policy` in `configs/fusion.yaml`
    overrides it, and `{}` forces the plain scoring.
  - v1.0.0's head records none, so its behaviour is unchanged.
- **Fixed-size second stage** (`perceptnet/models/fusion_stage.py`). With the end-to-end engine,
  ROI projection, ROIAlign, the fusion head and decoding run on the engine's 100 padded
  detections, replayed from a CUDA graph per image size. A replay equals the eager stage bit for
  bit, and fusion AP on val is unchanged. The stage takes 0.44 ms, against 1.72 ms.
- **Camera input as bytes** (`perceptnet.models.camera_branch.network_input`). An `(H, W, 3)`
  uint8 image is uploaded as is and converted on the GPU through a table built with the CPU path's
  own expression, giving the network the same input bit for bit. The camera stage takes 2.03 ms,
  against 3.15 ms from float images.
- **Masked point loads:** `TRTLidarE2E(points, keep=mask)` compacts the kept points in the engine's
  buffer, in order, without the host learning their count. The ROS node uses it for the
  camera-view crop.
- **Cluster jobs:**
  - `final_eval.sbatch`: the final models' one logged val evaluation;
  - `fusion_policy.sbatch`: the policy selection;
  - `latency_suite.sbatch`: engine parity, pipeline and node benchmarks;
  - arms `h1p3`, `f3` and `fh` in `experiments.sh`.

  Training logs report peak GPU memory.
- **Comparing runs:** a paired drive-level bootstrap of two arms' dev results
  (`scripts/compare_arms.py`, `perceptnet/evaluation/bootstrap.py`, ADR-009).

### Changed

- **Default configs are v1.2's recipes.** `configs/kitti_pointpillars.yaml` and `configs/fusion.yaml`
  train the shipped models; v1.0.0's LiDAR recipe is in `configs/archive/`, and the experiment
  arms apply their overrides to it. `make gt-database` builds the v2 database and the road
  planes.
- **The ROS node runs the `tuned` tracker** (`tracking_profile`; '' for the spec's settings) and
  feeds each class's tracker its tracker input.
- **The camera's 2D evaluation guards val:** `scripts/train_camera.py evaluate` defaults to dev
  and needs `--final --reason` for val, which is logged (ADR-009).
- **ROS 2 node speed.** On an RTX A5000 a bag replay now takes 10 ms per scan (12 ms p99) with
  the end-to-end LiDAR engine, or 13 ms (18) with a viewer, down from 30 (41) in 1.0.0
  ([ADR-007](docs/ADR-007-ros2.md)). With the network-only engine it took 20 ms (23). Host
  synchronizations per scan went from 17 to 2. The node changes:
  - the second stage at a fixed size, from a CUDA graph;
  - the image passed as bytes and the points uploaded from pinned buffers, without waits;
  - the camera-view crop compacted in the LiDAR engine's buffer;
  - scans cropped to the camera's view on the GPU;
  - the camera network on a second CUDA stream;
  - one copy back of the detections;
  - debug image and markers only for subscribers;
  - a warm-up through the whole scan path.

  - the second stage warmed up on synthetic proposals, so the first real scan does not stall
    with an engine that keeps its own score threshold.

  Each change was verified to leave the tracks bit-identical.
- **Which LiDAR precision ships:** a lower precision now has to stay within 1 AP of FP32 on every
  class, not only on Car (`scripts/benchmark.py`, [ADR-004](docs/ADR-004-tensorrt-int8.md)). In the
  end-to-end engine INT8 is 20% faster than FP16 but loses about 1.5 AP on pedestrians and
  cyclists, so FP16 ships; INT8 engines remain available.
- **Fusion stage on the GPU:** boxes are projected into the image where they are
  (`boxes_lidar_to_image_rois_torch`), so the fusion stage no longer copies them to the host.
  The full pipeline (stages in sequence) takes 5.20 ms per frame (5.99 ms p99) with v1.0.0's
  models, against 8.58 ms; with v1.2's, 5.81 ms (6.77), of which 0.5 ms is the pedestrians'
  second decode for the tracker. `scripts/benchmark.py` now times the path `predict()` runs.
- **Val tracking is logged:** `scripts/track.py` needs `--final --reason` to score AB3DMOT's
  validation sequences, as `evaluate.py` and `robustness.py` do for val frames (ADR-009).
- **Cluster placement:** `launch.sh` tries `sharing`'s H200 and H100 first, and counts every job
  already queued for a GPU type before calling it free.
- **Deterministic reference.** Stable sorts in decoding and NMS, pillar-cap ties broken by cell,
  and explicit float32 reciprocals where PyTorch's CPU and CUDA kernels divided differently. The
  GPU outputs, and so every published number, are unchanged.

### Fixed

- **Release golden outputs.** The CPU pillar indices now multiply by the float32 reciprocal, as
  the GPU always did. That moved one point of the fixture scans, which sat exactly on a cell
  boundary, into the neighbouring pillar, and shifted one low-score Cyclist box by 2 cm. The
  goldens are re-recorded. The release check still reproduces the published val AP exactly.
- **User names in val-use records.** A data root directly in the user's directory
  (`/scratch/<user>/kitti`) was recorded with the user name. It is now replaced with `<user>`.
- **Sync counting.** `profiling.count_syncs` counted PyTorch's one-time notice that sync debugging
  is a prototype as a synchronization.

## [1.0.0] — 2026-12-05

First release, with trained weights for KITTI.

### Models (release assets; `make weights`)

- **PointPillars:** LiDAR-only 3D AP (Car / Pedestrian / Cyclist, Moderate, R40, KITTI val)
  75.33 / 44.91 / 59.22.
- **ROI fusion head:** with the camera, 81.25 / 51.25 / 55.92.
- **YOLOv8m fine-tuned on KITTI:** 2D AP 95.82 / 68.86 / 52.93.

Licenses, data, limitations and checksums: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

### Added

- **Weights tooling:**
  - `make weights` downloads and verifies the released weights (`scripts/download_weights.py`,
    `perceptnet/weights_manifest.json`);
  - `make engines` builds TensorRT engines for the local GPU (`scripts/build_engines.py`);
  - `scripts/prepare_release.py` packages the assets;
  - the release smoke test (`pytest -m release`, `.github/workflows/release-smoke.yml`).
- **Experiment protocol** ([ADR-009](docs/ADR-009-experiment-protocol.md)):
  - a held-out `dev` split by drive, plus `train_core` (`perceptnet/data/splits/`);
  - evaluation on `val` requires `--final --reason` and is logged;
  - training randomness is reproducible across resumed jobs, and checkpoints carry a run
    manifest;
  - `--set key=value` config overrides in the training and evaluation scripts.
- **PointPillars recipe options** (off by default, as OpenPCDet does them; ADR-002):
  - GT sampling that always draws its candidates and drops colliding pairs;
  - pasted objects placed on the frame's road plane;
  - GT database v2;
  - PFN BatchNorm over the whole batch;
  - per-frame loss normalization;
  - point shuffling;
  - point dropout that turns over-thinned objects into ignore regions.
- **Diagnostic tools:** `scripts/convert_openpcdet_weights.py`,
  `configs/diagnostics/openpcdet_geometry.yaml`, `scripts/tracking_overlap.py`,
  `scripts/pillar_stats.py`.

### Changed

- **Camera weights for a fusion head.** The head finds the camera weights it was trained with
  by SHA-256 and stops with an error if they are missing. Before, it silently fell back to COCO
  `yolov8m.pt`. Fusion checkpoints record names and hashes instead of absolute paths
  ([ADR-011](docs/ADR-011-release.md)).
- **TensorRT pin:** `requirements-gpu.txt` pins TensorRT 11.5 (`tensorrt-cu12==11.5.0.63`) and
  ModelOpt 0.48, the versions behind the measured results.
- **Docker mounts:** the ROS 2 container mounts `checkpoints/` where the node looks for it.
- **ROS 2 node speed:** the node gives NumPy's BLAS one thread, and it decodes scans in place.
  On an RTX A5000 a bag replay now takes 30 ms per scan (41 ms p99), down from 46 (76), and the
  node keeps up at twice the recorded rate on an A5000 and a V100 ([ADR-007](docs/ADR-007-ros2.md)).
  Its per-scan work lives in `perceptnet/ros2/pipeline.py`, timed offline by
  `scripts/benchmark.py --node` with stage clocks from `perceptnet/profiling.py`.
