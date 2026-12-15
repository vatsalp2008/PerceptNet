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
  (`results/v1.0.0/tracking/AB3DMOT_CROSSCHECK.md`).

## Update: per-class settings, and what each class is fed (December 2026)
- **Settings per class** (`TrackerConfig`, `configs/tracking.yaml`): two-stage association by
  score, `min_hits`, coasting with decayed scores, and Kalman noise measured on data. The `tuned`
  profile was chosen on the ten tracking sequences outside AB3DMOT's val (`scripts/tune_tracker.py`,
  the spec's gate and maximum age kept): Car associates above score 0.3 first; Pedestrian coasts
  one frame with measured noise; Cyclist keeps the spec's settings. The ROS node runs this
  profile (`tracking_profile`, '' for the spec's).
- **Inputs per class** (`tracker_input` in `configs/fusion.yaml`, recorded in the fusion head):
  a class's tracker takes the published detections or the fusion head's plain re-scoring of the
  same frame, decoded from the same head pass (`PerceptNet.tracker_detections`). At the
  tracker's fixed score threshold the head trades recall for precision, which helps pedestrians
  and not AP: the fusion policy was chosen for AP (ADR-001).
- **How the input was chosen** (plan A4b, `scripts/compare_tracker_inputs.py`). On the tuning
  sequences the head's pedestrian scores gave +10.6 MOTA pooled, but the registered check — the
  mean of per-sequence MOTA, each at its own best threshold — never picked them. AB3DMOT's MOTA
  pools sequences at one threshold, and the LiDAR pedestrian scores need a different one per
  sequence; with the threshold chosen without the held-out sequence the gain stays (76.48 against
  64.37). The project owner adopted the head's scores for pedestrians and had val scored once
  more.
- **v1.2 on val** (11 sequences, `tuned`): MOTA 86.29 / 77.83 / 77.74 (Car / Pedestrian /
  Cyclist), ID switches 0 / 5 / 0, against 87.16 / 74.90 / 61.20 for v1.0.0. The spec's > 75
  for pedestrians is met. Car is 0.87 lower than v1.0.0, whose head re-scored cars too.

## Update: what a live node can publish (December 2026)
AB3DMOT's MOTA keeps or drops a whole track by its mean score, against a threshold picked
afterwards on the evaluated set. That is a protocol, not something a running system can do: a
node decides in every frame, before a track's future is known.

- **The node tracks as evaluated.** Its tracker gets every detection from 0.1 up (it got 0.5 and
  up before) and runs the `tuned` profile. `scripts/node_tracking_check.py` runs the node's code
  (`ScanProcessor`, fed by the KITTI player's messages) over the ten tuning sequences: its tracks
  equal `scripts/track.py`'s, MOTA 84.77 / 81.16 / 52.25 (Car / Pedestrian / Cyclist, the final
  models, which trained on most of those drives).
- **It publishes by a running mean.** `TrackPublisher` publishes a track in frames where its mean
  score so far reaches a per-class threshold. The thresholds maximize the live MOTA on the tuning
  sequences with the train_core pair's detections (`scripts/choose_publish_thresholds.py`): Car 0.4,
  Pedestrian 0.15, Cyclist 0.55, live 78.96 / 76.10 / 40.51 against the protocol's 84.24 / 78.29 /
  50.29. AB3DMOT's own thresholds applied live gave 76.63 / 71.33 / 37.38; the current score instead
  of the mean, or keeping a track published once it qualified, did no better overall.
- With the final models, the node's published tracks score 79.65 / 76.32 / 42.66 on the tuning
  sequences. The README's tracking numbers stay the protocol's; the live cost is stated next to them.
- On val, scored once (2026-12-15): the node's tracks score 86.31 / 77.82 / 77.74 with AB3DMOT's
  threshold afterwards, equal to `track.py`'s v1.2 numbers within 0.02, and 80.69 / 76.09 / 65.80
  as published live.


## Update: richer live rules, and what hindsight is worth (plan A4c, December 2026)
Two common ways to publish tracks more like AB3DMOT's protocol were tested on the tuning
sequences, written down before the sweep (`experiments/hypotheses.md`, A4c):
- **hysteresis:** a higher mean score to start publishing a track than to keep publishing it;
- **a minimum number of hits** before a track is published at all.

**Neither is adopted.** Each setting was scored on sequences it was not fitted to, holding each
of the ten out in turn:
- **Car:** the best setting lost 1.0 point held out.
- **Pedestrian:** +0.45, short of the +1.0 the rule asked for.
- **Cyclist:** no gain.

Fitted to all ten sequences, the same settings looked 0.7–6.5 points better. With ten sequences, a
two- or three-parameter rule mostly fits noise.

- **Where the gap is.** For cars and cyclists the live rule mainly misses the start of real tracks
  (714 and 60 more misses than the protocol). It waits until a track's mean reaches the threshold,
  while the protocol keeps the whole track, weak first frames included. For pedestrians it keeps
  false tracks a little longer (51 more false positives).
- **What a delay would buy.** Publishing each scan's tracks d scans late, decided with the scores
  up to now, costs d × 0.1 s of latency. Gains over the live rule:
  - one scan: Car +1.0, Pedestrian +0.75, Cyclist +0.6 MOTA;
  - ten scans (a full second): Car +3.2 of its 5.3-point gap, Pedestrian +0.7, Cyclist +3.1.

  Even full hindsight over the next second leaves most of the cyclist gap. The project owner
  chose no delay (December 2026): knowing about an object 0.1 s sooner (1.4 m at 50 km/h)
  matters more than about one point of MOTA. The node publishes each scan's tracks at once,
  and no delay option is implemented.
- `TrackPublisher` and the `publish` map accept both rules (`{start, keep, min_hits}`, not
  `on`/`off`, which YAML reads as booleans). The shipped thresholds are unchanged.
