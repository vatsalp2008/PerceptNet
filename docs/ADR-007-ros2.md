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

**On a CPU-only Docker host** (Apple Silicon, the final LiDAR-only model, the 60 local frames
of tracking sequence 0001): about 425–460 ms per scan, so the node keeps up with about 2 Hz.
At 1x it processed 15 scans and skipped 45, at 2x 7 and 53.
