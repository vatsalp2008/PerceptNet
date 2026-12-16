# ADR-006: Modality dropout via zero-filled image features

**Status:** Accepted

## Context
A safety-critical perception stack must degrade gracefully when a sensor fails — camera glare/blackout, LiDAR occlusion in rain/fog. The fusion head normally consumes `[LiDAR | image]` features; we need a defined behavior when the image side is missing. Options:
- **Separate inference paths** per available modality — best accuracy per mode, but 2–3× the models to train/maintain/deploy and a branch to switch at runtime.
- **Feature masking** — learn a mask token / attention over present modalities. Flexible, more complex, needs training with masks.
- **Zero-filling** — substitute a zero vector for the missing modality's feature and carry an availability flag.

## Decision
**Zero-fill the projected image feature** (and pass `camera_available=False`) when the camera is unavailable; the same fusion head runs LiDAR-only with no architecture change. Train with random camera dropout so the head learns to lean on LiDAR when the image branch is zero. The robustness study (`perceptnet.evaluation.robustness_study`) quantifies degradation under camera dropout and 50%/90% LiDAR point-drop.

## Consequences
- **+** One model, one code path; trivially testable (`tests/test_fusion.py` asserts the image input is ignored under dropout).
- **+** Matches the LiDAR-primary design (ADR-001): losing the camera degrades to a competent LiDAR-only detector.
- **−** Zero-filling is a blunt signal vs. learned masking; some achievable accuracy under partial failure is left on the table.
- **−** LiDAR-unavailable is the harder case (LiDAR seeds proposals). The fallback is a monocular geometric baseline (`perceptnet/models/mono3d.py`): YOLO 2D boxes lifted to 3D with class size priors, depth from box height, and the dominant road-aligned heading. `predict(modality="fusion")` switches to it on an empty cloud; the robustness study measures it as `lidar_missing`. It keeps classes and coarse positions (enough for tracking through an outage), not IoU-0.7 accuracy.

## Update: KITTI results (December 2026)
Full val split (3,769 frames), Moderate 3D AP R40, mAP over Car / Pedestrian / Cyclist
(`scripts/robustness.py`; corruptions are seeded per frame, so both models see identical clouds):

| Scenario | LiDAR only | Fusion |
|---|---|---|
| Full sensors | 58.56 | 62.41 |
| Camera dropout | 58.56 | 58.96 |
| LiDAR 50% point dropout | 46.79 | 53.02 |
| LiDAR 90% point dropout | 10.67 | 18.19 |
| Camera dropout + LiDAR 50% dropout | 46.79 | 46.97 |
| LiDAR missing | 0.00 | 0.33 |

- **Zero-filling does what it should.** Without the image, the fusion model is level with
  LiDAR-only (58.96 vs 58.56, and 46.97 vs 46.79 with half the points gone): losing the camera
  costs the camera's gain and nothing more.
- **Fusion degrades more slowly under LiDAR corruption**: −15% vs −20% of mAP at 50% point
  dropout, −71% vs −82% at 90%. That misses the spec's hope of < 8% against 31%.
- **The LiDAR-missing fallback** scores 0.33 mAP at the official IoU and 9.9 with loose matching
  (Car 0.5, Pedestrian / Cyclist 0.25): it keeps classes and image positions for tracking
  through an outage, not IoU-0.7 boxes, as designed.

## Update: training on thinned scans (December 2026)
In the study above neither model had seen a thinned scan in training, and with half the points
gone LiDAR-only lost 20% of its mAP and fusion 15% (the spec hopes for under 8%). Training now
thins them too: half of the training scenes lose a random share of their points, drawn uniformly
from 0-60% (`augmentation.point_dropout_prob` / `point_dropout_max` in
`configs/kitti_pointpillars.yaml`). Unlike flips and rotations, dropping points keeps camera and
LiDAR aligned, so the second stage could train on thinned scans too (`scripts/train_fusion.py
--point-dropout`); tried together with class-weighted positives it scored worse on full scans
(ADR-001), so the default second stage trains on full scans, on top of the LiDAR model trained
with dropout.

The same LiDAR model and recipe trained with and without it, scored on 1,000 evenly spaced val
frames (`scripts/robustness.py --max-frames 1000`; Moderate 3D mAP, R40):

| LiDAR only | Full scans | 50% of points dropped | 90% dropped |
|---|---|---|---|
| Trained on full scans | 61.79 | 48.76 (−21%) | 13.01 (−79%) |
| Trained with point dropout | 61.48 | 55.68 (−9%) | 17.32 (−72%) |

The loss at 50% halves, for 0.3 mAP on full scans here (0.4 on the whole val split). It also
seems to carry over to a sparser sensor: zero-shot on nuScenes-mini, whose LiDAR has 32 beams to
KITTI's 64, the model trained with dropout finds more cars (BEV AP 20.5 vs 17.2, and 30.5 vs 24.9
3D AP at IoU 0.5, both models unchanged) and, with the sensor height aligned, more pedestrians
(BEV AP 15.2 vs 11.5); these are single training runs each, on a small sample
([ADR-008](ADR-008-evaluation-protocol.md)).

**Final models, whole val split** (the default second stage on the LiDAR model trained with
dropout; Moderate 3D mAP, R40, change from each model's own full-sensor score):

| Scenario | LiDAR only | Fusion |
|---|---|---|
| Full sensors | 59.82 | 62.81 |
| 50% of points dropped | 53.09 (−11%) | 58.23 (−7%) |
| 90% dropped | 17.72 (−70%) | 27.25 (−57%) |
| Camera dropout | 59.82 | 60.03 (−4%) |
| Camera dropout and 50% of points dropped | 53.09 (−11%) | 52.49 (−16%) |

With half the points gone, fusion now loses 7% of its mAP, inside the spec's 8%; the first
models lost 15% (fusion) and 20% (LiDAR only). One cost shows up: with the camera gone *and*
the scan thinned, fusion ends 0.6 mAP below LiDAR-only, the only case here in which the
zero-filled image features do worse than no second stage.

## Update: degrading at run time, and telling the subscriber (December 2026)
The node now switches between these behaviours by itself, and says which one it is in
(`perceptnet/ros2/health.py`, published on `/diagnostics` once a second):

- **No camera image within the skew gate:** the scan runs through the fusion head with the image
  features zeroed, as above. The mode reads "LiDAR only".
- **No LiDAR scan for 300 ms** (three scan periods, when the LiDAR also counts as stale) while
  images still arrive: images drive detection through the monocular fallback until scans return
  (`camera_fallback`, `lidar_fallback_ms`). The mode reads "camera only". Before this, a node in
  `fusion` published nothing while the LiDAR was out.
- **Neither:** the mode is an error.

A replay of drive 0015 with the LiDAR topic cut from 12 to 24 s (`perceptnet/ros2/topic_gate.py`)
kept publishing tracked objects through the outage, and `/diagnostics` went "camera + LiDAR",
"camera only", "camera + LiDAR" with no gap. Tracking carries on across the switch in the same
trackers. The camera-only boxes keep objects and coarse positions, not the LiDAR's accuracy.
