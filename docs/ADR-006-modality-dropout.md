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
