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
node does not use odometry yet (`ego_transform=None`); with a live vehicle it should pass the
odometry delta between frames.

