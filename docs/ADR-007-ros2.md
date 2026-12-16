# ADR-007: ROS 2 (Humble) over ROS 1

**Status:** Accepted

## Context
The perception node must integrate with downstream planning/control on a real platform. ROS 1 is EOL (Noetic ends in 2025), single-master, and has weaker real-time / Python support. ROS 2 (Humble, an LTS on Ubuntu 22.04) uses DDS middleware, lifecycle nodes, and first-class `rclpy`.

## Decision
Target **ROS 2 Humble**. Publish tracked objects as `vision_msgs/Detection3DArray`, RViz cubes as `visualization_msgs/MarkerArray`, and a 2D debug image. Subscribe to `sensor_msgs/Image` and `sensor_msgs/PointCloud2`.

Implementation rules that keep the rest of the project portable:
- **All `rclpy`/`vision_msgs` imports live in `perceptnet/ros2/perceptnet_node.py`** — importing the rest of `perceptnet` never requires ROS.
- **The numpy→message-shaping logic lives in `perceptnet/ros2/conversions.py`, free of any ROS import**, so it is unit-tested on macOS (`tests/test_ros_conversions.py`).
- Run inside `docker/Dockerfile.ros2` (base `ros:humble-perception`, which bundles `vision_msgs`); `rclpy` is **not** pip-installable.

## Consequences
- **+** Industry-current; deployable on real AV/robot stacks.
- **+** The package stays importable and testable off-platform; only the node needs a ROS environment.
- **−** ROS 2 on macOS/Apple Silicon is impractical, so the node is validated in the Docker image, not on the dev laptop.
- **−** `vision_msgs` nesting (`Detection3D.results[].hypothesis`) varies across distros; we pin to the Humble layout.

## Update: bags and throughput (December 2026)
The spec asks to record KITTI data as a ROS 2 bag and play it back at 1x and 2x.
`make ros2-record` (`docker/ros2_bag.sh record`) has the KITTI player publish a tracking drive
once (camera image, Velodyne scan and OXTS odometry, all frames built up front so the bag keeps
the drive's 10 Hz) while `ros2 bag record` captures it. `make ros2-replay RATE=2.0` starts the
perception node, plays the bag into it with `ros2 bag play --rate`, and records the node's
`/perception/objects` next to the bag, so `ros2 bag info` on the two shows scans in and results
out. The node logs its time per scan and per stage, how many scans it skipped while busy (it
always takes the newest), and how many it paired with their camera image (ADR-005).

**On GPUs.** `cluster/explorer/ros2_replay.sbatch` runs the node in an Apptainer image of
`docker/perceptnet_ros2_cuda.def` (ROS 2 Humble, CUDA PyTorch, TensorRT) and replays KITTI
tracking drive 0015 into it: 376 frames over 37.6 s of camera images, Velodyne scans and OXTS
odometry. Final models, fusion, ego-motion compensation and the debug image on:

| GPU, backend | Rate | Scans processed / skipped | Per scan, median / p99 | Input / model / tracking + objects / debug image | Image paired |
|---|---|---|---|---|---|
| V100, PyTorch | 1x | 363 / 12 | 56 / 74 ms | 12 / 35 / 4 / 4 ms | every scan |
| V100, PyTorch | 2x | 286 / 90 | 59 / 90 ms | 13 / 35 / 4 / 4 ms | every scan |
| RTX A5000, TensorRT FP16 (LiDAR and camera) | 1x | 352 / 24 | 46 / 76 ms | 16 / 19 / 5 / 6 ms | every scan |
| RTX A5000, TensorRT FP16 | 2x | 331 / 41 | 51 / 78 ms | 16 / 20 / 5 / 7 ms | every scan |

(Before the thread-pool fix below; the current numbers follow it.)

- At the sensor's 10 Hz both keep up: the skips come at the start, while the first scans run
  slower (all of them before the 50th processed scan). At 2x, a scan every 50 ms, they process
  76–88% of the scans.
- With TensorRT the model takes 19–20 ms and no longer dominates. The rest is Python on the CPU:
  decoding the scan and cropping it to the camera's view, the tracker and the messages, and
  drawing the debug image. Off ROS, the PyTorch model call takes 30 ms on the V100 (camera
  11.9, LiDAR 16.2, fusion 1.4 ms). FP16 leaves the PyTorch camera at 11.9 ms, a sign that its
  time goes to launching kernels rather than to arithmetic.
- The V100 cannot run TensorRT 11 (it needs compute capability 7.5+). The A5000s are on a
  partition that can suspend jobs; the 1x run there shows a stall of about 0.9 s among its
  first 50 scans (where its skips fall) and none after. With the INT8 LiDAR engine instead, the
  node's times were the same within a few milliseconds (50 ms median at 1x).

Getting a trustworthy number took four fixes, none of them in the model:

- **Message construction.** rclpy's generated setter for `uint8[]` fields (`Image.data`,
  `PointCloud2.data`) checks a `bytes` value element by element in Python: 171 ms for one
  1242x375 image, more than the whole model. An `array.array('B')` (`uint8_payload` in
  `conversions.py`) is stored as is, in 1.4 ms.
- **Bag storage.** Played from the cluster's network file system, `ros2 bag play` starved for
  minutes: it reads the bag's SQLite file in small random pieces. Scans then arrived in bursts
  or not at all, which looked like a slow node. On one node not one of 376 scans arrived in
  150 s; from a node-local copy, 372 arrived at a steady 10 Hz. The job plays a local copy.
- **Transport.** Over the loopback network, at 2x, the camera stream fell up to 2.2 s behind
  the scans in the middle of the drive and then caught up, so 27–34% of the scans found no
  image within 50 ms (three runs). Each image and scan travels there as dozens of UDP
  datagrams, and a reliable reader hands messages over in order, so a single lost datagram
  holds back every later image until its resend: the likely cause. Over shared memory
  (`docker/fastdds_shm.xml`, used by the job and `make ros2-replay`) every scan found its image.
- **Node structure.** The node fused each scan with whichever image had arrived last, and its
  warm-up never ran the camera, so the first real scans paid for it (2.4 s p99 over the first
  50). Now the subscription callbacks only store messages, a worker thread takes the newest
  scan and pairs it with the image nearest its stamp (ADR-005), and the warm-up runs every
  stage on that thread.

## Update: where the remaining time went (December 2026)

`perceptnet/ros2/pipeline.py` now holds everything the node does with a scan except building
messages. `scripts/benchmark.py --node` runs that code offline on the same drive, with stage
clocks (`perceptnet/profiling.py`: host time, CUDA events, NVTX ranges). On the A5000 the model
stage took 56 ms per scan offline, yet the model's own stages added up to 18. An Nsight Systems
timeline placed the missing time before the first stage, in a region with no CUDA or OS calls,
where the worker thread was on a CPU for 1–5 ms of 28–35. The job has 6 CPUs, and two thread
pools were each sized to all of them: NumPy's OpenBLAS (used by the camera-view crop's matrix
products) and PyTorch's. After each NumPy product, OpenBLAS's workers keep spinning for a
while, so PyTorch's next parallel region, converting the camera image, waited for cores it
could not get.

- **CPU thread pools.** The node now gives BLAS one thread and PyTorch the rest
  (`perceptnet.utils.limit_cpu_threads`; `OPENBLAS_NUM_THREADS=1` in the images and cluster
  jobs). Offline on the A5000 a scan went from 81 to 33 ms (model stage 56 → 17 ms, now equal
  to the sum of its parts).
- **Decoding in place.** For the player's layout (x, y, z, intensity as float32) the scan is
  read as one view of the message's buffer instead of a structured parse with a copy per field:
  2.7 → 0.1 ms on a laptop for a full 120k-point scan.

With both, the bag replay:

| GPU, backend | Rate | Scans processed / skipped | Per scan, median / p99 | Input / model / tracking + objects / debug image | Image paired |
|---|---|---|---|---|---|
| RTX A5000, TensorRT FP16 | 1x | 366 / 10 | 30 / 41 ms | 7 / 16 / 3 / 4 ms | every scan |
| RTX A5000, TensorRT FP16 | 2x | 355 / 21 | 32 / 40 ms | 8 / 16 / 3 / 4 ms | every scan |
| V100, PyTorch | 1x | 357 / 19 | 48 / 52 ms | 8 / 32 / 3 / 4 ms | every scan |
| V100, PyTorch | 2x | 354 / 22 | 46 / 54 ms | 8 / 30 / 3 / 4 ms | every scan |

Both GPUs now keep up at 2x, and the p99 is within 11 ms of the median: the tail came from the
same contention. The skipped scans fall among the first, while the node warms up.

Then the rest of the host work. Each change was checked for identical output: a digest of every
track on the whole drive, offline, before and after.

- **Camera-view crop on the GPU.** The scan is uploaded whole and cropped there in float64,
  with the same steps as NumPy. On all 224,870,497 points of three drives the two masks agree
  exactly. Offline: 5.8 → 1.1 ms.
- **Camera beside the LiDAR stage.** The camera network needs no proposals, so it starts first on
  a second CUDA stream, and ROI pooling waits for it. Offline it saves only 0.5 ms; the LiDAR
  stage spends most of its time in host synchronizations, not on the GPU.
- **One copy back.** Boxes, scores and labels come back to the host in one transfer, with the
  score filter applied there, instead of a masked selection and three copies.
- **Viewer-only drawing.** The debug image (copy, drawing, a 1.4 MB message) and the RViz markers
  are built only while something subscribes to them; `debug_image_every_n` thins the image
  further.
- **Warm-up through the scan path.** Two synthetic scans go through the whole per-scan path
  before the node reports ready, not only through the model. That brought the first 50 scans'
  p99 down from 343 ms to 51–89 ms.

The replay, without and with a viewer (`VIEWER=1`: two subscribers standing in for RViz):

| GPU, backend | Viewer | Rate | Scans processed / skipped | Per scan, median / p99 | Input / model / tracking + objects / debug image |
|---|---|---|---|---|---|
| RTX A5000, TensorRT FP16 | – | 1x | 368 / 8 | 20 / 23 ms | 3 / 14 / 2 / 0 ms |
| RTX A5000, TensorRT FP16 | – | 2x | 356 / 20 | 20 / 24 ms | 3 / 14 / 2 / 0 ms |
| RTX A5000, TensorRT FP16 | ✓ | 1x | 368 / 8 | 25 / 32 ms | 3 / 15 / 3 / 5 ms |
| RTX A5000, TensorRT FP16 | ✓ | 2x | 355 / 21 | 25 / 31 ms | 3 / 14 / 3 / 5 ms |
| V100, PyTorch | – | 1x | 367 / 9 | 36 / 39 ms | 3 / 31 / 3 / 0 ms |
| V100, PyTorch | – | 2x | 355 / 21 | 35 / 39 ms | 3 / 30 / 3 / 0 ms |
| V100, PyTorch | ✓ | 1x | 366 / 10 | 41 / 47 ms | 2 / 31 / 3 / 5 ms |
| V100, PyTorch | ✓ | 2x | 355 / 21 | 38 / 43 ms | 2 / 28 / 3 / 5 ms |

No scan is skipped after the first 50. At 2x about 21 scans are skipped in every setting, even
when the node takes 20 ms per 50 ms scan period, so they come from the stream's start rather than
from the node. Fourteen of the A5000's 20 ms are the model, mostly decoding and NMS in many small
GPU steps with host synchronizations (17 per scan). That is the next step: pillarization, decode
and NMS as TensorRT plugins (plan P3).

**On a CPU-only Docker host** (Apple Silicon, the final LiDAR-only model, the 60 local frames
of tracking sequence 0001): about 425–460 ms per scan, so the node keeps up with about 2 Hz.
At 1x it processed 15 scans and skipped 45, at 2x 7 and 53.

## Update: one LiDAR engine (December 2026)

The plugins of ADR-010 put pillarization, decoding, NMS and the fusion head's features into one
TensorRT engine; the node uses it when given one (`lidar_engine`, recognized by its sidecar).
Drive 0015, fusion, RTX A5000, FP16 engines for LiDAR and camera:

| LiDAR engine | Viewer | Rate | Scans processed / skipped | Per scan, median / p99 | Input / model / tracking + objects / debug image |
|---|---|---|---|---|---|
| one engine, points to detections | – | 1x | 367 / 9 | 13 / 16 ms | 3 / 8 / 3 / 0 ms |
| one engine, points to detections | – | 2x | 356 / 20 | 12 / 17 ms | 3 / 7 / 3 / 0 ms |
| one engine, points to detections | ✓ | 1x | 366 / 10 | 19 / 23 ms | 3 / 8 / 3 / 5 ms |
| network only (above) | – | 1x | 368 / 8 | 20 / 23 ms | 3 / 14 / 2 / 0 ms |

The model stage fell from 14 to 8 ms, and host synchronizations from 17 to 7 per scan (offline,
`scripts/benchmark.py --node`).

**A warm-up gap.** The first replay with the engine stalled for 25 s on an early scan. It
processed 27 scans and skipped 233. The warm-up lowered the model's score threshold so that an
empty synthetic scan would still produce proposals and reach ROIAlign and the fusion head. An
engine keeps the threshold it was built with, so the warm-up scan gave no proposals, and the first
real scan with detections paid the second stage's one-time GPU set-up. The second process in the
same job stalled only 1.4 s, as a compile cache would explain.
`PerceptNet.warm_up_second_stage()` now runs the second stage on synthetic proposals in front of
the camera during the warm-up, and the replays above show no stall.

**The tracker.** A batched implementation (`tracker_backend: batched`) gives the same tracks. With
the drive's object counts it is slower than the reference, 2.26 against 1.48 ms per scan, so the
reference stays the default.

## Update: a fixed-size second stage, and inputs that never wait (December 2026)

Plan P4. With the LiDAR stage in one engine, the per-scan time went mostly to the host. The
remaining costs were:
- about sixty kernel launches from Python for the second stage;
- a float copy of the image, made on the CPU;
- an upload from pageable memory;
- a camera-view crop that waited for its point count.

Four changes, each checked for identical outputs:

- **The second stage at a fixed size** (`perceptnet/models/fusion_stage.py`). The engine's
  detections arrive padded to 100 rows, with their count on the GPU. ROI projection, ROIAlign,
  the fusion head and the decoding run on all 100 rows, captured once per image size in a CUDA
  graph and replayed; the count is read only when `predict()` returns the rows. A replay equals
  the stage run eagerly, bit for bit, with no host synchronization (`tests/test_fusion_stage.py`,
  on a GPU). Fusion AP on all 3,769 val frames is the same with and without it.
- **The camera takes the image's bytes** (`network_input`). The node passes the decoded image in
  a pinned buffer. The camera converts it on the GPU through a 256-entry table built with the
  CPU path's own expression, so the network gets exactly the float path's input
  (`tests/test_camera_input.py`, on CPU and GPU). The copy is a quarter of the size and does
  not wait.
- **The points are uploaded from a pinned buffer** reused every scan; each scan ends with a
  device synchronization, so a buffer is never overwritten in flight.
- **The camera-view crop happens in the engine's buffer.** `TRTLidarE2E` takes the crop's mask:
  a running count on the GPU gives each kept point its slot, in order, and dropped points go to
  a spare row the engine never reads. The engine sees exactly `points[keep]`, and the count
  stays on the GPU (`scripts/plugin_parity.py e2e`: 41 of 41 scans bit for bit, no host
  synchronization).

Offline, drive 0015, fusion, RTX A5000, both runs profiled (`scripts/benchmark.py --node`):

| Per scan | Before | After |
|---|---|---|
| Input: decode, pairing, image, upload, camera-view crop | 2.68 ms | 1.26 ms |
| Model | 9.82 ms | 4.49 ms |
| Copy back, tracking, objects | 2.93 ms | 1.55 ms |
| Median / p99 | 15.49 / 18.71 ms | 7.39 / 9.39 ms |
| Host synchronizations | 7 | 2 |

The tracker's own code is unchanged; its share also depends on the CPU load of the shared node.

The ROS 2 replay, same drive and engines:

| Viewer | Rate | Scans processed / skipped | Per scan, median / p99 | Input / model / tracking + objects / debug image |
|---|---|---|---|---|
| – | 1x | 368 / 8 | 10 / 12 ms | 2 / 5 / 2 / 0 ms |
| – | 2x | 359 / 17 | 9 / 12 ms | 2 / 4 / 2 / 0 ms |
| ✓ | 1x | 368 / 8 | 13 / 18 ms | 2 / 4 / 3 / 4 ms |

Every skipped scan is among the first 50, while the stream starts. Before these changes the replay
took 13 / 16 ms at 1x, 12 / 17 ms at 2x and 19 / 23 ms with a viewer. The pipeline benchmark (stages in sequence, each
synchronized) went from 8.58 to 5.20 ms per frame (README).

## Update: the tuned tracker and per-class tracker inputs (December 2026)
The node used the spec's tracker settings for every class (`track_iou_threshold`,
`max_track_age`). It now takes per-class settings from a profile in `configs/tracking.yaml`,
by default `tuned` (ADR-003; `tracking_profile: ""` restores the spec's), and each class's
tracker takes the model's tracker input (`PerceptNet.tracker_detections`): with v1.2's head,
pedestrians are tracked on its plain re-scoring and the other classes on the published
detections. The second decode reuses the head's outputs, and the rows of the source a class
does not use get score −1, so the scan's single copy back and its two host synchronizations stay
as they were. It is captured in the fixed-size stage's CUDA graph with the rest of the second
stage: run after the graph from Python it cost the node 0.25 ms per scan (6.91 against 6.66 ms
offline on an RTX A5000, the tracks bit-identical).

## Update: the tracker's input and what the node publishes (December 2026)
The node gave its tracker only detections scoring 0.5 or more and published every reported track,
while tracking was evaluated on detections from 0.1 with AB3DMOT keeping tracks by their mean
score. It now feeds the tracker from 0.1 (`confidence_threshold`) and publishes through
`TrackPublisher` with the profile's per-class thresholds (ADR-003). The replay of drive 0015 on an
RTX A5000 with the one-engine path: 8 ms per scan (11 ms p99) at 1x and 2x, 13 ms (17) with a
viewer, every skipped scan among the first 50; offline 7.2 ms (9.0 p99), tracking 1.9 ms, still two
host synchronizations per scan.


## Update: tracked objects with velocity and covariance, health, restarts (December 2026)
- **`/perception/tracked_objects`** (`perceptnet_msgs/TrackedObjectArray`, built from
  `ros2_ws/src/perceptnet_msgs`): per track the id, class, score, pose, size, velocity and speed in
  m/s, the 6x6 covariance of position and velocity, age, hits and scans since the last detection.
  `/perception/objects` (`vision_msgs/Detection3DArray`) is unchanged for existing subscribers.
  The package builds into an overlay before the image's pip installs: a pip-installed setuptools
  with Ubuntu's `packaging` breaks ament's Python build.
- **Velocity in m/s from real stamps.** The Kalman filter steps once per processed scan, so its
  velocity is in metres per scan; a `ScanClock` divides by the median time between processed
  scans. On a host that keeps up that is 0.1 s; a CPU replay that processed every fourth scan
  measured 0.40 s, as it should.
- **Covariance that means what it says.** The filter's covariance serves association, and as a
  statement of uncertainty it was far off: on the tuning sequences 100% of car and cyclist velocity
  errors fell inside the 95% ellipse, and only 75% of pedestrian positions. The profile's
  `covariance_scale` (per class, position and velocity) rescales what is published, fitted on the
  tuning sequences by `scripts/speed_check.py`.
- **Tracking restarts when time jumps.** A scan stamped before the last one (a bag looping) or
  more than 1 s after it restarts the trackers and the publisher, without an ego-motion step
  across the jump; ids keep counting, so none is reused.
- **`/diagnostics`** once a second: input ages, per-scan time against the 100 ms budget, skipped
  scans, the working mode and GPU memory. A status that changes level and holds it for 2 s is
  also logged, so a loaded host's late callbacks do not flood the log.
