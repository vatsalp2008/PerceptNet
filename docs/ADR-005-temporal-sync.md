# ADR-005: Temporal synchronization of camera and LiDAR

**Status:** Accepted

## Context
Fusion assumes the camera frame and LiDAR sweep describe the same instant. KITTI ships pre-synchronized data, so the offline pipeline can pair files by index. A real vehicle does not: the camera (~10–30 Hz, global/rolling shutter) and a spinning LiDAR (10 Hz, points stamped *across* the ~100 ms sweep) arrive on independent clocks, and a 50 ms skew at 15 m/s is ~0.75 m of misalignment — enough to push ROIs off their objects.

## Decision
- **Offline (KITTI):** rely on the dataset's index-level synchronization; pair `image_2/<id>` with `velodyne/<id>`.
- **Online (ROS 2):** synchronize by timestamp. Buffer the most recent images and, on each LiDAR sweep, fuse against the image whose stamp is nearest the sweep's reference time. Reject pairs whose stamp gap exceeds a threshold (default 50 ms). Motion-compensate the sweep to a single reference time before projection when ego-motion is available.

## Implementation (December 2026)
`perceptnet_node`'s subscription callbacks only store messages: the last ten images and the
last 50 odometry poses go into a `StampBuffer` each, and each scan into a one-slot `Mailbox`
(both in `perceptnet/ros2/conversions.py`, ROS-free and unit-tested). A worker thread takes
the newest scan from the mailbox and fuses it with the image nearest its stamp if that is
within `max_sync_skew_ms` (50); without one, the scan runs through the fusion head with no
camera features, the same path as a camera dropout (ADR-006). Messages stamped together can
arrive in either order, so a scan that arrives before its own image (or pose) waits up to
`sync_wait_ms` (20) for it, but only while that stream is live: with the camera down, scans
do not wait. A node slower than the LiDAR therefore skips scans instead of working through
a queue of stale ones, and the callbacks keep the middleware's queues empty. The node logs
how many scans it skipped and paired, and the largest skew. Before this, the node fused each
scan with whichever image had arrived last.

`message_filters.ApproximateTimeSynchronizer` would pair the streams too, but it calls back
for every matched pair as the messages are taken, so a slow node still works through old
pairs, and it needs `rclpy`, so its use could not be unit-tested off-platform like the rest of
the node's logic (ADR-007).

## Consequences
- **+** Clean separation: the model is sync-agnostic; only the ROS node owns timing.
- **+** Explicit max-skew gate prevents silently fusing stale frames.
- **−** Approximate sync adds latency (waiting for the matching image) and drops frames under large skew.
- **−** Per-point motion compensation (de-skewing each sweep) is not implemented: the KITTI object benchmark has no ego-motion source. The tracking path now has one (OXTS poses offline, `nav_msgs/Odometry` in ROS 2) and uses it for track-level compensation (ADR-003); de-skewing would use the same input.
