# Changelog

All notable changes to PerceptNet. Versions follow [Semantic Versioning](https://semver.org);
released weights are listed with the release that ships them.

## [Unreleased]

### Added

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
- **CenterPillar** ([ADR-012](docs/ADR-012-centerpillar.md), not yet trained): a second LiDAR
  detector aimed at pedestrians and cyclists (`model.type: centerpillar`,
  `configs/kitti_centerpillar.yaml`). It keeps PointPillars' pillars and backbone and adds
  CenterPoint-style center heads, with pedestrians and cyclists on a stride-1 path.
  `scripts/train_lidar.py`, evaluation and `PerceptNet` take either detector.
- **Per-class fusion policies:** `class_policy` in `configs/fusion.yaml`, chosen on dev with
  `scripts/cache_fusion_outputs.py` and `scripts/select_fusion_policy.py`.
- **Comparing runs:** a paired drive-level bootstrap of two arms' dev results
  (`scripts/compare_arms.py`, `perceptnet/evaluation/bootstrap.py`, ADR-009).

### Changed

- **ROS 2 node speed.** On an RTX A5000 a bag replay now takes 13 ms per scan (16 ms p99) with
  the end-to-end LiDAR engine, or 19 ms (23) with a viewer, down from 30 (41) in 1.0.0
  ([ADR-007](docs/ADR-007-ros2.md)). With the network-only engine it takes 20 ms (23). The node
  changes:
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
