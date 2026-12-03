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
