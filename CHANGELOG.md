# Changelog

All notable changes to PerceptNet. Versions follow [Semantic Versioning](https://semver.org);
released weights are listed with the release that ships them.

## [1.0.0] — unreleased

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
- **ROS 2 node speed.** On an RTX A5000 a bag replay now takes 20 ms per scan (23 ms p99), or
  25 ms with a viewer, down from 46 (76). The node keeps up at twice the recorded rate on an
  A5000 and a V100 ([ADR-007](docs/ADR-007-ros2.md)). The changes:
  - one BLAS thread;
  - scans decoded in place and cropped to the camera's view on the GPU;
  - the camera network on a second CUDA stream;
  - one copy back of the detections;
  - debug image and markers only for subscribers;
  - a warm-up through the whole scan path.

  Each change was verified to leave the tracks bit-identical. The per-scan work lives in
  `perceptnet/ros2/pipeline.py`, timed offline by `scripts/benchmark.py --node` with stage
  clocks from `perceptnet/profiling.py`.
