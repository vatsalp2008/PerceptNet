# ADR-011: Releasing model weights

**Status:** Accepted (December 2026)

## Context

Before v1.0.0 the trained models lived only on the training cluster, and using them anywhere
else had four problems:

- **Only the cluster had them.** Every result in the README came from those files, but nobody
  could reproduce a number or run the ROS node without retraining (~15 GPU-hours).
- **Machine paths in the files.** The fusion checkpoint recorded where its camera weights were
  as an absolute path on the cluster's scratch disk, along with the user name. The YOLO
  checkpoint's training arguments held the same kind of paths.
- **A silent fallback.** On a machine where the recorded path was missing, the builder warned
  and loaded the generic COCO `yolov8m.pt` in its place. The fusion head then received image
  features it had never seen. Nothing failed, but accuracy dropped: an error the user would
  never connect to its cause.
- **Paths that disagreed.** The Makefile, `configs/ros2.yaml`, `docker-compose.yml` and the
  ROS image each expected checkpoints in a different place.

## Decision

**Weights are GitHub release assets, described by a manifest in the repository.**
`perceptnet/weights_manifest.json` records, for each file:

- its asset name;
- where it goes in a checkout (`checkpoints/pointpillars/pointpillars.pth`,
  `checkpoints/fusion/fusion_head.pth`, `checkpoints/camera/yolov8m_kitti.pt`, the paths every
  entry point already defaults to);
- its size, SHA-256 and license.

`make weights` (`scripts/download_weights.py`, standard library only) works as follows:

- It downloads each file to a temporary file and renames it into place only after its size and
  hash match, so an interrupted download leaves nothing behind.
- Files that are already present and correct are kept, which makes the command a no-op when
  repeated.
- It never replaces a different local file without `--force`.
- `--check` verifies the files without downloading.

**Checkpoints identify what they depend on by hash, not path.**

- **What the fusion head records:**
  - the camera weights' file name and SHA-256;
  - a digest of the LiDAR weights it was trained on top of (`state_dict_digest`: names, shapes,
    dtypes and values, so repackaging a file does not change it);
  - from training, the local paths, kept only as hints.
- **How `resolve_camera_weights` looks for the camera file:**
  1. the explicit argument or `$PERCEPTNET_CAMERA_WEIGHTS`, used as given, with a warning if
     it is not the recorded file;
  2. the recorded hint;
  3. next to the fusion checkpoint;
  4. `checkpoints/camera/`;
  5. the manifest entry with that hash.

  A file counts only if its hash matches. An Ultralytics model name such as `yolov8m.pt` is
  still left to Ultralytics to download.
- **Failures are loud.** If no file is found, the builder stops with an error that says to run
  `make weights`; the silent fallback is gone. If the LiDAR weights don't match the recorded
  digest, the builder warns. A head trained without the camera never gets one.

**`scripts/prepare_release.py` builds the assets from the final checkpoints.** For each model
it:

1. keeps only the weights (no optimizer state);
2. embeds the training config, the release name and the measured val AP;
3. reduces every path in YOLO's training arguments to a file name, and replaces the fusion
   head's path hints with the released files' names and hashes;
4. checks that each packaged model loads the way the pipeline loads it and holds exactly the
   source weights.

The script fails if any asset still contains an absolute path or a user name: it scans the
files' bytes, which works because PyTorch archives store their pickle uncompressed. The same
inputs give byte-identical files.

**Engines are never released.** A TensorRT engine is tied to the GPU and TensorRT version that
built it. `make engines` (`scripts/build_engines.py`) builds them from the weights on the
target machine. Engines are cached and rebuilt when the weights change.

**Release checks.**

- Before publishing, the release files are installed into a clean checkout on the cluster with
  `download_weights.py --base-url file://...`. There they must reproduce
  `results/eval/val.json` to two decimals.
- After publishing, `.github/workflows/release-smoke.yml` runs on every release, weekly and on
  demand. It downloads the assets, verifies them and runs `pytest -m release`: the full model,
  built from the downloaded files on a CPU, must reproduce the detections recorded in
  `tests/fixtures/release_golden_v1.json`.

**Licenses are stated with the weights.** The PointPillars and fusion head weights are
trained on KITTI and released under CC BY-NC-SA 3.0, as KITTI is. The camera weights also
derive from Ultralytics' AGPL-3.0 YOLOv8m. The code stays MIT.
[MODEL_CARD.md](MODEL_CARD.md) states all of this.

## Consequences

- **Getting the models:** `make weights` in a fresh clone gives everything the README's
  results, `make evaluate`, `make visualize` and `make ros2-run` need, with no training.
- **Old checkpoints:** fusion checkpoints from before this change have no hash. They still
  load from their recorded path, and otherwise need `--camera-weights`.
- **Releasing new weights:** each new set of weights is a new release with new asset names
  and a new manifest. The golden outputs are recorded again with
  `PERCEPTNET_WRITE_GOLDEN=1 pytest -m release`.
- **One disclosed exception:** v1.0.0's camera file is Ultralytics' `best.pt`, which was
  selected on `val` during the YOLO fine-tune, and the fusion head was trained on it. The
  model card discloses this. Later camera fine-tunes ship their last epoch
  ([ADR-009](ADR-009-experiment-protocol.md)).
