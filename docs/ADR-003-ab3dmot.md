# ADR-003: AB3DMOT (3D Kalman + Hungarian) over DeepSORT

**Status:** Accepted

## Context
Detections must be linked across frames into tracks with stable IDs and velocities. Candidates:
- **DeepSORT** — Kalman in 2D image space + a learned appearance (re-ID) embedding for association. Designed for 2D image tracking.
- **AB3DMOT** — a 3D Kalman filter with a constant-velocity model over the full 3D box state, associated by 3D IoU via the Hungarian algorithm. No appearance network.

## Decision
Use **AB3DMOT**. Our detections are already 3D boxes; a 3D-native state vector `[x, y, z, dx, dy, dz, heading, vx, vy, vz]` tracks position *and* velocity directly, and 3D-IoU association needs no re-ID embedding.

## Consequences
- **+** No appearance model → lower latency, no extra training, no camera dependency for tracking.
- **+** Velocity vectors fall out of the Kalman state, which downstream planning needs.
- **+** Pure NumPy/SciPy → runs anywhere, fully unit-tested (`tests/test_tracker.py`).
- **+** Heading handled with explicit orientation correction so a π-flipped detection never snaps the track 180°.
- **−** Pure-motion association struggles with long occlusions / crossing objects where appearance would disambiguate (acceptable for the AV baseline; re-ID is a stretch goal).

## Update: ego-motion compensation (December 2026)
On the KITTI tracking validation sequences, feeding the tracker *ground-truth* boxes still
produced 272 / 942 / 142 ID switches (Car / Pedestrian / Cyclist). Tracking ran in the sensor
frame, so with the car moving every object appears to move, and a track one frame old has zero
velocity: its prediction misses the next detection by the ego displacement (median 3.2 m for
cars, 0.7 m for pedestrians at the switches), the 3D IoU falls under the 0.1 gate, a new track
is born, and the cycle repeats every frame.

Fix: before predicting, every track is moved into the current sensor frame with the ego
transform since the previous frame (`KalmanFilter3D.transform`, `Tracker.update(...,
ego_transform=T)`), from KITTI's OXTS GPS/IMU poses (`KittiTrackingSequence.ego_motion`), as
AB3DMOT's later release does. The filters then model motion relative to the world, so static
objects predict perfectly from the first frame. The oracle run then has 0 / 7 / 0 ID switches
and MOTA 99.95 / 99.93 / 100. The spec's association rule (3D IoU > 0.1) is unchanged. The ROS 2
node takes the same transform from a `nav_msgs/Odometry` topic (`odom_topic`, matched to each
cloud by timestamp); the KITTI player publishes the OXTS poses on it (`make ros2-track`).


## Update: tracking real detections (December 2026)
The 11 KITTI tracking val sequences with detections from the trained models (score threshold
picked per class by the protocol; ego-motion compensation on unless noted):

| Detections | Car MOTA / IDS | Pedestrian MOTA / IDS | Cyclist MOTA / IDS |
|---|---|---|---|
| Fusion | 87.16 / 1 | 74.90 / 3 | 61.20 / 0 |
| LiDAR only | 85.46 / 0 | 63.00 / 4 | 64.91 / 0 |
| LiDAR only, no ego-motion compensation | 84.12 / 80 | 62.32 / 164 | 55.93 / 69 |
| Ground-truth boxes | 99.95 / 0 | 99.93 / 7 | 100.00 / 0 |

- With real detections the tracker still holds identities: 0–4 ID switches per class against
  69–164 without ego-motion compensation.
- The detector decides the rest. Fused detections are more precise on pedestrians (precision
  94.3% vs 81.3%, MOTA +11.9) and find fewer cyclists (recall 62.9% vs 70.5%, MOTA −3.7), the
  same pattern as in detection (ADR-001). They also fragment tracks more (FRAG 61 / 302 / 8
  vs 31 / 223 / 5).
- These are the final models' numbers. The first LiDAR model tracked cyclists better
  (MOTA 75.52 at 94.9% recall) with a lower Cyclist detection AP (58.10 vs 59.22): AP on the
  object benchmark and MOTA on the tracking drives do not rank the two models the same way.
- Caveat: the tracking sequences come from drives that also appear among the object
  benchmark's training frames, so detector-based numbers are optimistic.
- Cross-check: AB3DMOT's own `evaluate.py`, run unmodified on the same result files, matches our
  port (`perceptnet/evaluation/kitti_mot.py`) within 0.03 sAMOTA / AMOTA points and 0.15 MOTA
  points on Python 3.12+. On Python 3.11 it reports up to 6.4 sAMOTA points less. It re-averages
  already-averaged track scores in every pass; without compensated summation the track that
  defines a threshold can land a hair below it and be dropped
  (`results/tracking/AB3DMOT_CROSSCHECK.md`).
