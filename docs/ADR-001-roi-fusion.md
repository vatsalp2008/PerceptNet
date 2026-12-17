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

## Update: KITTI results, first models (December 2026)
Full val split (3,769 frames), Moderate 3D AP R40. The second stage trained for 20 epochs on
the frozen branches (the first PointPillars, 80 epochs; YOLO v8m fine-tuned on KITTI 2D boxes;
the final models are at the end of this ADR):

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

## Update: a class-weighted loss does not bring the cyclists back (December 2026)
On the retrained LiDAR model (ADR-002, trained with point dropout, ADR-006) the second stage
again lifts Car and Pedestrian and costs Cyclist: 81.25 / 51.25 / 55.92 against 75.33 / 44.91 /
59.22 for LiDAR only (training-time validation on the full val split). One explanation is that
the head, which sees few cyclists, is under-confident on them, and the geometric mean then drops
them below the score threshold or behind a pedestrian in class-agnostic NMS. A second stage
trained with each class's positives weighted by the square root of its rarity against cars
(binary cross-entropy `pos_weight` 1 / 2.5 / 4.4, `train.pos_weight` in `configs/fusion.yaml`),
and also on thinned scans (`--point-dropout 0.5 0.6`), did worse on every class:

| Second stage | Car | Pedestrian | Cyclist | mAP |
|---|---|---|---|---|
| default (unweighted) | 81.25 | 51.25 | 55.92 | 62.81 |
| class-weighted positives + thinned scans | 81.10 | 48.28 | 52.29 | 60.56 |

The run changed two things, so it shows only that the two together make things worse, not
which one does. The default stays unweighted (`pos_weight: null`), and the per-class fallback
above still needs a held-out split before it can be tested fairly.

## Update: final models (December 2026)
The default second stage on the final LiDAR model (ADR-002, trained with point dropout,
ADR-006), full val split, Moderate 3D AP R40 (`results/v1.0.0/eval/`):

| Second stage | Car | Pedestrian | Cyclist | mAP |
|---|---|---|---|---|
| none (LiDAR only) | 75.33 | 44.91 | 59.22 | 59.82 |
| trained without images | 74.43 | 47.02 | 60.24 | 60.56 |
| **with images, geometric score fusion (default)** | **81.25** | **51.25** | 55.92 | **62.81** |
| with images, first-stage scores (box refinement only) | 79.98 | 43.79 | 57.76 | 60.51 |
| with images, head scores only | 79.23 | 49.97 | 51.77 | 60.33 |

The pattern of the first models holds: without the image the second stage adds 0.7 mAP, with
it 3.0; box refinement carries Car (75.3 to 80.0 with the LiDAR scores kept), re-scoring carries
Pedestrian, and the geometric mean beats either score alone. Cyclists still lose 3.3 AP, and
10.4 at IoU 0.25, so fusion drops cyclists that LiDAR-only finds, not only loosens their boxes.

## Update: v1.2, a policy per class, and every class passed through (December 2026)
v1.2's fusion head (H1: trained with point dropout, plan A3) sits on a stronger LiDAR model
(ADR-002: 78.76 / 48.34 / 62.82 on val). Its second stage now decodes each class by a policy
chosen on dev: a score source and a box source, or `passthrough`, which keeps the class's LiDAR
detections exactly and lets no other proposal be relabelled into it.

- **On dev** (two seeds, train_core models) the head lowered Car and Pedestrian AP by about 1 in
  every preset, so both passed through. It raised Cyclist AP by 6.05 with the geometric score
  (4.73 without the image).
- **On val** (the final models, scored once) the cyclist re-scoring reversed: 56.66 against 62.82
  for LiDAR-only (−6.16), and −7.7 at loose IoU, so the head ranks real cyclists down. Without
  the image the same head is +1.58. v1.0.0's head had lost cyclists on val too (−3.30).
- **Decision (project owner):** cyclists pass through as well. The shipped fusion model's
  detections are the LiDAR-only ones for every class and in every robustness scenario, except
  when the LiDAR is missing (the camera-only fallback). On KITTI the image now adds nothing to
  detection. v1.0.0's head had added Car +5.9 and Pedestrian +6.3 on val to a weaker LiDAR model
  (its 81.25 Car AP is still above v1.2's 78.76); on dev v1.2's head no longer improved either
  class over the stronger one, and why is not established.
- **The head still serves the tracker.** Pedestrians are tracked on its plain re-scoring
  (`tracker_input`, ADR-003), which is more precise at a fixed threshold: Pedestrian MOTA 77.83
  on val against 65.73 with the passed-through detections.
- The lesson for the protocol: dev's cyclist gain came from few drives with cyclists, and the
  policy was chosen on two-seed means without the drive-level bootstrap the training arms used.
  A per-class choice on a small split needs the interval too.

## Update: cross-fitted camera features (plan A6, December 2026)
One explanation for v1.2's head adding nothing: it learns how far to trust camera features from
images the camera model memorized in its own fine-tune (the train_core YOLO scores 99.1–99.9 2D AP
on its training frames against 67.7–90.2 on dev). A6 trained the head on cross-fitted features
instead: train_core split into two drive-disjoint folds, a YOLOv8m fine-tuned on each, and every
training frame's ROI features taken from the camera that never saw it
(`scripts/make_folds.py`, `train_fusion.py --camera-folds`).

- **Not adopted** (`experiments/hypotheses.md`, A6). On dev, with plain geometric scoring, fusion
  mAP was 1.20 below the head trained the usual way, with a 95% interval of [−3.76, +2.46].
- **What changed:** pedestrians gained from the image in both seeds (+4.60 image on against
  zeroed, interval [+2.76, +7.27]), the first class whose image contribution on dev is clear of
  zero. Cars lost about 2 AP, and cyclists moved 15 AP between seeds.
- Shipping stays as in v1.2: every class passes through. A pedestrian-only use of cross-fitted
  features is a hypothesis dev raised, not one it tested.
- `select_fusion_policy.py` now applies v1.2's lesson: a class takes a non-passthrough preset
  only if the drive-level bootstrap interval of (preset − LiDAR-only) on dev is above zero
  (`--mapping`).

## Update: cross-fitted camera features for pedestrians only (plan A7, December 2026)
A7 tested what A6 suggested: a cross-fitted head that uses the camera for pedestrians only and
passes cars and cyclists through, on two fresh head seeds.

- **Not adopted** (`experiments/hypotheses.md`, A7). On dev, pedestrian fusion was 1.56 AP above
  LiDAR-only. That reaches the +1.0 asked for, but the 95% interval [−1.36, +6.34] is not above
  zero. Cars and cyclists were exactly LiDAR-only's.
- The image does help the head on pedestrians (+2.96 image on against zeroed, [+0.94, +6.33]).
  But the head with the image zeroed is 1.4 AP below LiDAR-only, so the two partly cancel out.
- Shipping stays as in v1.2: every class passes through. The roadmap's next attempt at a camera
  that helps is point painting: camera scores attached to the LiDAR points before the detector
  runs, instead of a second stage after it.

## Update: box painting, early fusion (plan A8, December 2026)
A8 tried the camera before the detector instead of after it. Each LiDAR point carries the
camera's per-class 2D box score at its pixel (three extra point columns), so PointPillars itself
sees the camera's evidence. Training frames are painted by cross-fitted cameras
(`scripts/cache_detections_2d.py`, `perceptnet/data/painting.py`).

- **Not adopted** (`experiments/hypotheses.md`, A8). On dev, pedestrians gained +3.24 AP over
  LiDAR-only P3, with a 95% interval of [+1.88, +4.20]: the first camera gain in detection that
  clears zero. But cyclists fell 5.38 AP and mAP 0.70, and with the paint zeroed (camera off)
  every class was more than 1.0 AP below P3, pedestrians by 7.06.
- Shipping stays as in v1.2: LiDAR-only detection, every class passed through by the head.
- The painting code stays, switched off in `configs/kitti_pointpillars.yaml` (`painting.enabled:
  false`). Dev raised a variant with more paint dropout or a pedestrian channel only. It is not
  tested.

## Update: IoU-aware re-scoring (plan A9, December 2026)
A9 trained the head's score to predict how well each box overlaps its object (a soft target rising
from IoU 0.25 to 0.75, OpenPCDet's `roi_iou`) instead of object or not
(`targets.score_target: iou`).

- **Not adopted** (`experiments/hypotheses.md`, A9). On dev, against LiDAR-only, fusion with the
  IoU head lost 2.03 AP on pedestrians, 5.64 on cyclists and 2.77 on mAP. Against the binary head
  on the same LiDAR models it lost 0.86 on pedestrians and 11.69 on cyclists.
- Shipping stays as in v1.2. The option stays in the code, set to `binary` in
  `configs/fusion.yaml`.
- The second stage has now re-scored the LiDAR's boxes four ways (A3, A6, A7, A9) with no dev gain
  that clears the spread between drives.

## Update: box painting, pedestrians only (plan A10, December 2026)
A10 repeated A8 with one paint column, pedestrians, and half the training frames unpainted
(`painting.channels: Pedestrian`, `model.num_point_features: 5`), on fresh seeds for both arms.

- **Not adopted** (`experiments/hypotheses.md`, A10). On dev the cyclist loss of A8 is gone
  (+1.58 over P3), but the pedestrian gain shrank to +0.63 AP, with an interval of [−1.33, +2.30].
  With the paint zeroed, pedestrians fall 4.37 below P3.
- Shipping stays as in v1.2. The pedestrian-only option stays in the code
  (`painting.channels`), with painting switched off.
- Box painting has had two tries; neither passed both the gain rule and the camera-off check.

