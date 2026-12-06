# Hypotheses and decision rules (ADR-009)

Written before the runs that test them. Dev = Moderate 3D AP R40 on `dev`, models trained on
`train_core`, two seeds per arm unless stated.

## B1 — recipe-parity bundle (PointPillars, spec settings)
- **Arms.** P0: current recipe with point dropout off, plus the reproducibility fix. P1: P0 plus
  the bundle — GT sampling always draws 15 candidates per class and drops both of a colliding
  pair; pasted objects placed on a RANSAC road plane; GT database from full scans; PFN BatchNorm
  over the whole batch; loss normalized per frame; training points shuffled.
- **Hypothesis.** P1 beats P0 by +2 to +4 dev mAP (model A, trained like P0 on the full train
  split, trailed the reference by 2.9 / 4.6 / 4.6 Car / Ped / Cyc on val).
- **Rule.** Adopt the bundle if P1 ≥ P0 + 1.0 dev mAP and no class drops past its threshold
  (Car 0.5, Ped 1.0, Cyc 1.5).
- **Outcome (2026-12-05): adopted.** Two-seed dev means from `evaluate.py`, compared with
  `scripts/compare_arms.py` (paired drive-level bootstrap: 740 frames, 24 drives, 1,000 resamples):

  | | P0 | P1 | P1 − P0 | 95% interval |
  |---|---|---|---|---|
  | Car | 63.14 | 72.63 | +9.49 | [+7.24, +13.43] |
  | Pedestrian | 44.04 | 51.52 | +7.48 | [+4.45, +9.02] |
  | Cyclist | 74.81 | 74.27 | −0.54 | [−1.89, +1.90] |
  | mAP | 60.66 | 66.14 | +5.47 | [+4.05, +7.23] |

  The gain is well above the hypothesis (+2 to +4). P3 and P4 build on P1. The training job's own
  last-epoch evaluation (`experiments/registry.csv`) differs from `evaluate.py` by up to 0.04 AP;
  decisions use `evaluate.py`.

## B2 — parity diagnostic (logged val use)
- The bundle with OpenPCDet's geometry (range, 32 points / 16k / 40k pillars, anchor z, 4096 /
  500 post-processing) on the full train split, scored once on val.
- **Parity** = within 1.0 / 1.5 / 2.0 AP of the reference weights' 78.41 / 51.42 / 62.90.
- If the bundle does not help *and* parity fails: stop GPU work and debug targets and losses
  against OpenPCDet on fixed frames.

## B3 — point dropout (PD-safe), and F1 — 32-beam simulation
- P3 = P1 + point dropout (0.5, 0.6) with boxes thinned below `min_points` ignored; P4 = P3 +
  beam simulation on 25% of frames.
- **Rule (P3).** Among the arms in which fusion loses < 8% of its mAP at 50% point dropout
  (spec) and LiDAR-only ≤ 12%, take the best clean dev mAP.
- **Rule (P4).** Adopt beam simulation if LiDAR-only nuScenes-mini mAP (1 sweep) ≥ P3 + 3.0,
  3-sweep not worse than −1.0, and KITTI dev within the class thresholds; nuScenes-mini used once.
