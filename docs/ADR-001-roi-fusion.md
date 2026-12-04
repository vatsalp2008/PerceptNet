# ADR-001: ROI-based late fusion over early fusion

**Status:** Accepted

## Context
Camera and LiDAR must be combined for 3D detection. Three strategies exist:
- **Early fusion** — paint LiDAR points with image features (or vice-versa) before the backbone. Tightly coupled, but projecting one modality into the other's frame discards information (LiDAR painted onto the image loses 3D structure; image features lifted to 3D are depth-ambiguous), and a single sensor failure breaks the whole input.
- **Late fusion** — run two independent detectors and merge boxes. Robust and simple, but it merges *decisions*, not features, so it misses cross-modal context (e.g. a sparse LiDAR cluster confirmed as a pedestrian by image texture).
- **ROI / middle fusion** — generate proposals in one modality and fuse per-proposal features from both.

## Decision
Use **ROI-based late fusion**: LiDAR (PointPillars) generates 3D proposals; each proposal's box is projected to the image, ROIAlign extracts camera FPN features there, and an MLP fuses `[LiDAR | image]` features into a refined class + box. This is the Frustum/MV3D-style approach used in production stacks.

## Consequences
- **+** Keeps 3D spatial reasoning in the LiDAR branch while adding camera texture exactly where it helps (small/distant Pedestrian/Cyclist).
- **+** Interpretable and modular; supports modality dropout (ADR-006) by zero-filling the image branch.
- **+** Each branch is independently trainable and benchmarkable.
- **−** Proposal-bound: objects the LiDAR branch never proposes can't be recovered by the camera (mitigated by a low proposal score threshold).
- **−** Requires accurate extrinsic calibration to place ROIs correctly (handled in `perceptnet.data.calibration`).

## Update: the second stage refines the first instead of replacing it (December 2026)
The first KITTI test of the head (400 frames, 50 steps) made things *worse*: LiDAR-only 48.9
3D mAP, fusion 4.3. The head took over classification entirely (its sigmoid replaced the
PointPillars scores) and its box layer started random, so an under-trained head both re-ranked
and moved every box. A second stage only sees one BEV feature vector per proposal plus the
image ROI, so throwing away the first stage's strong per-anchor classification is a bad bet.

**Decision.**
- **Score fusion:** per class, the geometric mean of the first stage's probability (at the
  proposal's anchor) and the head's (`fusion.score_fusion: geometric`). An uninformative head
  leaves the LiDAR ranking intact; image evidence re-ranks and can re-label (e.g. pedestrian vs
  cyclist).
- **Identity start:** the box-refinement layer is zero-initialized, so refinement starts as a
  no-op and only moves boxes once it has learned to.

Same checkpoint after 400 steps, 300 val frames, Moderate 3D mAP: geometric 50.88 (LiDAR-only
49.24; Car +3.5, Pedestrian +3.5, Cyclist −2.1), head-only scores 44.00, first-stage scores
with refined boxes 48.05. `scripts/evaluate.py --score-fusion` reproduces the comparison.

## Update: KITTI results (December 2026)
Full val split (3,769 frames), Moderate 3D AP R40. The second stage trained for 20 epochs on
the frozen branches (PointPillars, 80 epochs; YOLO v8m fine-tuned on KITTI 2D boxes):

| Second stage | Car | Pedestrian | Cyclist | mAP |
|---|---|---|---|---|
| none (LiDAR only) | 73.12 | 44.45 | 58.10 | 58.56 |
| trained without images | 73.20 | 45.81 | 58.89 | 59.30 |
| **with images, geometric score fusion (default)** | **81.00** | **50.87** | 55.36 | **62.41** |
| with images, first-stage scores (box refinement only) | 79.84 | 44.65 | 56.30 | 60.26 |
| with images, head scores only | 78.12 | 48.60 | 51.34 | 59.35 |

- **The image is what helps.** Without it the second stage adds 0.7 mAP; with it, 3.9. Against
  the image-free head the camera is worth Car +7.8, Pedestrian +5.1, Cyclist −3.5.
- **Refinement and re-scoring do different jobs.** Box refinement with image features carries
  the Car gain (73.1 → 79.8 with the LiDAR scores kept), which suits Car's strict 0.7 IoU.
  Re-scoring carries the Pedestrian gain (44.7 → 50.9); in tracking, fused pedestrian
  detections are far more precise (94.0% vs 80.9%, ADR-003). The geometric mean, fixed before
  any val run, beats either score alone, as it did on the 300-frame check.
- **Cyclists lose on both counts.** Refined boxes alone cost 1.8 AP and re-scoring another 0.9.
  Fusion also drops cyclists that LiDAR-only finds: at IoU 0.25, where box accuracy barely
  matters, it trails by 9.9 AP, and in tracking it finds 65% of cyclists against 95%. The camera
  is weakest on this class (2D AP 52.9, vs 95.8 for cars), and the train split holds only 734
  cyclists (2,207 pedestrians, 14,351 cars). Keeping the first stage's output for cyclists would recover the loss on val, but a
  per-class choice made on val would be fit to val; it needs a held-out split first.
