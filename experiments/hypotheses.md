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
- **Outcome (2026-12-06): parity holds.**
  - Val, last epoch: 78.33 / 51.10 / 66.49 (Car / Ped / Cyc), against the reference weights'
    78.41 / 51.42 / 62.90.
  - Car and Pedestrian are within the band; Cyclist is 3.6 above the reference.
  - With OpenPCDet's geometry the code reaches the reference model, so the spec-geometry model's
    remaining gap comes from the spec's settings (range, caps, post-processing), which stay.
  - The training job also scored val every 10 epochs; only the last epoch is reported.

## B3 — point dropout (PD-safe), and F1 — 32-beam simulation
- P3 = P1 + point dropout (0.5, 0.6) with boxes thinned below `min_points` ignored; P4 = P3 +
  beam simulation on 25% of frames.
- **Rule (P3).** Among the arms in which fusion loses < 8% of its mAP at 50% point dropout
  (spec) and LiDAR-only ≤ 12%, take the best clean dev mAP.
- **Rule (P4).** Adopt beam simulation if LiDAR-only nuScenes-mini mAP (1 sweep) ≥ P3 + 3.0,
  3-sweep not worse than −1.0, and KITTI dev within the class thresholds; nuScenes-mini used once.
- **Outcome (2026-12-06): P3.** Dev, two seeds each (3D AP Car / Ped / Cyc, mAP; LiDAR-only loss at
  50% point dropout):

  | Arm | Car | Ped | Cyc | mAP | Loss at 50% dropout |
  |---|---|---|---|---|---|
  | P1 | 72.63 | 51.52 | 74.27 | 66.14 | 24%, 18% |
  | P3 | 72.66 | 52.94 | 74.72 | 66.77 | 5%, 7% |
  | P4 | 72.64 | 52.31 | 71.00 | 65.32 | 3%, 1% |

  - P1 fails the LiDAR-only limit (12%).
  - P3 − P1, paired drive-level bootstrap: Pedestrian +1.43 [+0.02, +1.95], mAP +0.64
    [−0.16, +0.91].
  - P4 − P3: Cyclist −3.71 [−5.24, +0.85], past its threshold (1.5). P4 fails its own rule
    whatever nuScenes shows; nuScenes-mini is still scored once, for the record.
  - The fusion half of the rule (< 8% at 50% dropout) is checked with the H1 head trained on P3.
  - The seeds disagree widely on Pedestrian (P3: 50.5 and 55.6).
- **Outcome (2026-12-06): P4 is not adopted.** nuScenes-mini, LiDAR-only, scored once; two-seed
  means of the nuScenes mAP, with each seed in brackets:

  | Arm | 1 sweep | 3 sweeps |
  |---|---|---|
  | P3 | 14.87 (14.29, 15.45) | 25.36 (22.86, 27.85) |
  | P4 | 26.29 (27.29, 25.29) | 37.57 (38.96, 36.18) |

  - Both nuScenes criteria pass by a wide margin: +11.42 with 1 sweep, +12.21 with 3.
  - KITTI dev Cyclist drops 3.71 (threshold 1.5), so the rule rejects P4.
  - The plan's nuScenes target ("clearly better, KITTI AP within 0.5") stays open. Beam
    simulation on fewer frames would be a new hypothesis with its own runs.
- **Outcome (2026-12-06): the fusion half passes, narrowly.** H1 heads on P3, two seeds, dev,
  mAP on full scans and at 50% point dropout:

  | Model | Full | 50% dropout | Loss |
  |---|---|---|---|
  | Fusion, per-class policy (A3, below) | 68.82 | 63.36 | 7.9% |
  | Fusion, no policy | 68.09 | 63.04 | 7.4% |
  | LiDAR-only | 66.80 | 62.94 | 5.8% |

  Both fusion variants are under the 8% limit, so P3 stands.

## A3 — the fusion head trained on thinned scans (H0 / H1)
- **Arms.** Two seeds each, on the P1 LiDAR model (train_core) and the YOLO v8m fine-tuned on
  train_core (its last epoch):
  - H0: the current head recipe;
  - H1: H0 plus point dropout in the head's training scans (half the scans, up to 60% of the
    points), with jittered proposals only from boxes that keep at least 5 points.
- **Hypothesis.** H1 keeps clean dev mAP within 0.5 of H0 and loses less at 50% point dropout.
  On val, fusion ends 0.6 mAP below LiDAR-only when the camera is gone and the scan is thinned: the
  head never saw thinned scans.
- **Rule.** Adopt H1 if both hold on its two-seed dev means:
  - clean mAP ≥ H0 − 0.5, with no class past its threshold (Car 0.5, Ped 1.0, Cyc 1.5);
  - higher mAP at 50% point dropout, with and without the camera.

  The per-class fusion policy is then chosen on dev for the adopted head
  (`scripts/select_fusion_policy.py`).
- **Outcome (2026-12-06): H1.** Dev, fusion mAP, two-seed means:

  | Head | Clean | 50% dropout | 50% dropout, no camera |
  |---|---|---|---|
  | H0 | 65.52 | 51.06 | 49.06 |
  | H1 | 66.27 | 51.84 | 49.83 |

  - Clean per class, H1 against H0: Car +0.26, Pedestrian +0.90, Cyclist +1.07.
  - Seeds vary by up to 3 mAP.
  - On dev fusion trails LiDAR-only on Car (69.5 against 72.4) and leads on Cyclist (+3 to +5):
    the case the per-class policy is for.
- **Outcome (2026-12-06): the per-class policy.** Chosen by the rule on the H1 heads trained on
  P3 (two seeds, dev, `scripts/select_fusion_policy.py`):
  - Car: passthrough;
  - Pedestrian: passthrough;
  - Cyclist: geometric score, refined box;
  - no camera: the head on zero-filled image features.

  Two-seed means, Moderate 3D AP (Car / Ped / Cyc):

  | Scenario | LiDAR-only | Fusion, geometric everywhere | Fusion, chosen policy |
  |---|---|---|---|
  | Full | 72.65 / 53.04 / 74.71 | 71.64 / 51.87 / 80.76 | 72.65 / 53.04 / 80.76 |
  | No camera | 72.65 / 53.04 / 74.71 | 72.51 / 51.62 / 79.44 | 72.65 / 53.04 / 79.44 |
  | 50% dropout | 67.74 / 50.04 / 71.03 | 68.21 / 48.62 / 72.27 | 67.74 / 50.04 / 72.29 |
  | No camera + 50% dropout | 67.74 / 50.04 / 71.03 | 67.64 / 50.06 / 72.08 | 67.74 / 50.04 / 72.08 |

  - On full sensors every preset loses on Car (best −1.01) and Pedestrian (best −1.17), past
    the 0.5 tolerance, so both pass through and equal LiDAR-only.
  - Cyclist gains in every scenario: +6.05 on full sensors, +4.73 without the camera. Most of
    the gain is the second stage's re-scoring and refinement; the camera adds about 1.3.
  - With the policy, fusion mAP is at least LiDAR-only in all four cached scenarios: 68.82 /
    68.38 / 63.36 / 63.29, against 66.80 / 66.80 / 62.94 / 62.94.
  - The other two robustness scenarios (90% dropout, LiDAR missing) are checked on dev with
    `scripts/robustness.py` before val.
  - The policy is recorded in the heads' checkpoints (`scripts/set_fusion_policy.py`) and goes
    with the final head, which is trained the same way.
- **Dev acceptance (2026-12-06): passes on the two-seed means, not on every seed.** All six
  robustness scenarios, the heads with their policy (`scripts/robustness.py --split dev`), mAP:

  | Scenario | LiDAR-only (s0 / s1) | Fusion (s0 / s1) | Means: fusion − LiDAR-only |
  |---|---|---|---|
  | Full | 65.49 / 68.11 | 67.34 / 70.30 | +2.02 |
  | No camera | 65.49 / 68.11 | 67.83 / 68.92 | +1.58 |
  | 50% dropout | 62.34 / 63.54 | 63.72 / 63.00 | +0.42 |
  | 90% dropout | 21.56 / 21.32 | 23.99 / 22.16 | +1.64 |
  | No camera + 50% dropout | 62.34 / 63.54 | 62.52 / 64.06 | +0.35 |
  | LiDAR missing | 0.00 / 0.00 | 0.07 / 0.07 | +0.07 |

  - On the means every criterion holds:
    - fusion is at least LiDAR-only in every scenario;
    - every class stays within 0.5 of LiDAR-only (Car and Pedestrian equal it, Cyclist is
      higher everywhere);
    - fusion loses 7.9% at 50% dropout.
  - Seed 1 alone fails at 50% dropout: fusion trails LiDAR-only by 0.54 mAP (Cyclist −1.64),
    and it loses 10.4% of its mAP (seed 0: 5.4%).
  - The final head is one seed, so its val numbers can fall on either side. The logged val
    evaluation reports them as they come.

## A2 — CenterPillar (gates in ADR-012)
- **Hypothesis.** A center-based head with a stride-1 path for small objects gains at least 3.0
  Pedestrian AP on dev over P1. In the literature IoU rescoring alone is worth about +3
  Pedestrian AP, and 52–56 is expected on val.
- **Gates.**
  - C0: LiDAR stage ≤ 13 ms on an RTX A5000 with a TensorRT FP16 network, before training.
  - C2: 20 epochs on train_core; the losses fall and dev AP is well above zero.
  - C3: two seeds × 80 epochs with P1's data recipe. Go if Pedestrian ≥ P1 + 3.0 with Car and
    Cyclist ≥ P1 − 1.0; iterate once at +1.5 to +3.0; stop below +1.5.
- **C0 passed (2026-12-05).** RTX A5000, untrained weights: LiDAR stage 9.22 ms p50 (10.78 p99)
  with the TensorRT FP16 network (3.51 ms of it), against 17.94 ms in PyTorch.
- **C2 passed (2026-12-06).** 20 epochs with P1's data recipe (`c1s`), seed 0:
  - mean loss 19.3 in epoch 1, 4.3 in epoch 20;
  - dev 3D AP 66.76 / 50.13 / 71.04 (Car / Ped / Cyc), mAP 62.64;
  - BEV AP 83.55 / 60.85 / 71.58.

  Car's gap between BEV and 3D (17 points) is the one to watch in C3.
- **Amendment (2026-12-06, before C3 ran).** B3 adopted P3, so C3 runs arm `c3`: P3's data recipe,
  in which objects thinned by point dropout are ignore regions. C3 is compared against P3 with
  the same thresholds:
  - go if Pedestrian ≥ P3 + 3.0 with Car and Cyclist ≥ P3 − 1.0;
  - iterate once at +1.5 to +3.0;
  - stop below +1.5.

  The comparison is `compare_arms`'s two-seed means with the paired drive-level bootstrap, as
  in B1 and B3.
- **Outcome (2026-12-07): stop.** Two seeds × 80 epochs, P3's data recipe, against P3, dev:

  | | P3 | C3 | C3 − P3 | 95% interval |
  |---|---|---|---|---|
  | Car | 72.66 | 71.59 | −1.08 | [−2.40, +1.22] |
  | Pedestrian | 52.94 | 52.38 | −0.56 | [−3.58, +0.99] |
  | Cyclist | 74.72 | 68.65 | −6.07 | [−11.73, −1.84] |
  | mAP | 66.77 | 64.20 | −2.57 | [−4.28, −1.00] |

  - Pedestrian is below the +1.5 that would allow one more iteration, so CenterPillar stops at
    C3.
  - Cyclist is clearly worse: the interval excludes zero.
  - Per seed (Car / Ped / Cyc): s0 71.38 / 52.31 / 66.73, s1 71.80 / 52.25 / 70.49.
  - Pedestrian > 55 goes back to the project owner (ADR-012).

## P3.5 — mixed-precision INT8 (the decision is the project owner's)
- Written while the runs were in progress: the first arm's result (below) was in, B and C were
  not.
- **Arms.** P1 model (train_core), dev, all end-to-end engines:
  - INT8 with the head in FP16 (today's recipe);
  - B: also block1 and up1 in FP16;
  - C: B plus up2 and up3 in FP16.
- **First arm.** Today's recipe on the P1 model: Car −4.5, Pedestrian +0.9, Cyclist +0.2 3D AP
  against FP32. The released model lost 0.65 Car AP on val.
- **What goes back to the owner.** Per-class dev AP against FP32 and the latency of each arm. A
  recipe that keeps every class within 1.0 AP of FP32 and is still at least 10% faster than FP16
  is the candidate to ship.
- **Outcome (2026-12-06): FP16 ships.** No recipe qualified:
  - B (block1 and up1 in FP16): Car −0.12, Ped −1.01, Cyc −1.68, 1.83 ms;
  - C (B plus up2 and up3): Car −0.23, Ped −0.78, Cyc −1.73, 1.84 ms;
  - FP16: 2.06 ms.

  The owner chose FP16, and the deploy rule now bounds every class (ADR-004).

## A4 — tracker settings per class
- **Rule** (the plan's):
  - tune on the 10 non-val tracking sequences within the spec (association 3D IoU 0.1, max age 3);
  - take the simplest setting within 0.5 MOTA of the best;
  - check it with each sequence held out in turn.

  Accept on the 11 val sequences once, with the final models' detections: Pedestrian MOTA > 75,
  Car ≥ spec − 0.5, at most 5 more ID switches per class.
- **First tuning (2026-12-05, v1.0.0's fused detections).** Written after the run.

  | Class | Chosen | MOTA, tuning sequences (chosen / spec) | Held out in turn (chosen / spec) |
  |---|---|---|---|
  | Car | the spec's settings | 87.4 / 87.4 | 88.9 / 88.9 |
  | Pedestrian | coast 2 frames | 81.2 / 77.3 | 60.4 / 66.1 |
  | Cyclist | coast 1 frame | 80.2 / 77.1 | 80.8 / 78.3 |

  Pedestrian's choice fails the held-out check, so it stays at the spec's settings. The `tuned`
  profile in `configs/tracking.yaml` holds the result provisionally until the final models'
  detections are tuned the same way.
- **Final tuning: which detections (2026-12-06, written before the run).** The tuning uses the
  detections of the seed-0 train_core pair chosen on dev: P3's LiDAR model, its H1 head and the
  per-class policy. The final models' detections are not used, because those models trained on
  most of the tuning frames, so their detections there would be cleaner than on new drives.
  `perceptnet/data/splits/tracking_overlap.json` gives the drives:

  | Tuning sequences | Their drives are in | Unseen by the train_core pair | Unseen by the final models |
  |---|---|---|---|
  | 0000, 0003, 0009 | dev | yes | no |
  | 0004, 0007, 0020 | object val | yes | yes |
  | 0002, 0005, 0011, 0017 | train_core | no | no |

  The rule and the search are the first tuning's. The result replaces the provisional `tuned`
  profile. The val sequences are then scored once, with the final models.
- **Final tuning (2026-12-07).** MOTA on the ten tuning sequences, and with each sequence held out
  in turn (chosen / spec):

  | Class | Chosen | Tuning sequences | Held out in turn |
  |---|---|---|---|
  | Car | two-stage association above score 0.3 | 84.23 / 83.64 | 84.99 / 84.70 |
  | Pedestrian | coast 1 frame, Kalman noise measured on these sequences | 67.70 / 65.13 | 64.41 / 63.87 |
  | Cyclist | the spec's (the search chose min_hits 2, coast 2 frames, measured noise) | 76.13 / 70.84 | 73.97 / 75.48 |

  - Cyclist's choice fails the held-out check, so it stays at the spec's settings, as Pedestrian
    did in the first tuning.
  - MOTA is lower than in the first tuning (77–81 for pedestrians and cyclists), as expected with
    detections that are new to the detector on six of the sequences.
  - The `tuned` profile in `configs/tracking.yaml` now holds this result.
- **Acceptance on val (2026-12-07), the final models, scored once.** AB3DMOT's 11 val sequences,
  MOTA (recall / precision, ID switches):

  | Detections, profile | Car | Pedestrian | Cyclist |
  |---|---|---|---|
  | Fusion, tuned | 86.26 (91.7 / 96.1, 0) | 65.73 (85.8 / 81.7, 6) | 63.35 (65.1 / 98.1, 0) |
  | Fusion, spec | 86.01 (91.8 / 95.9, 0) | 64.67 (82.9 / 82.5, 4) | 63.35 (65.1 / 98.1, 0) |
  | LiDAR-only, spec | 86.01 (91.8 / 95.9, 0) | 64.67 (82.9 / 82.5, 4) | 77.74 (95.2 / 84.8, 0) |
  | v1.0.0 fusion, spec | 87.16 (91.1 / 97.5, 1) | 74.90 (80.2 / 94.3, 3) | 61.20 (62.9 / 98.4, 0) |
  | v1.0.0 LiDAR-only, spec | 85.46 (91.7 / 95.5, 0) | 63.00 (82.7 / 81.3, 4) | 64.91 (70.5 / 93.5, 0) |

  - Car ≥ spec − 0.5 and at most 5 more ID switches per class: met.
  - Pedestrian MOTA > 75: missed (65.73), and below v1.0.0's 74.90.
  - **Why: the policy was chosen for AP, and tracking rewards something else.** At the tracker's
    fixed score threshold (0.1), the head's re-scoring mostly trades recall for precision.
    - For pedestrians that was v1.0.0's gain: precision 81 → 94%, MOTA +11.9. The policy passes
      them through, because on dev the head lowered their AP.
    - For cyclists the re-scoring cuts recall from 95 to 65% and costs 14 MOTA against the
      LiDAR-only tracks. On dev the same re-scoring raised their AP by 6.
  - The v1.2 LiDAR model tracks better than v1.0.0's in every class (Cyclist +12.8 MOTA).
  - Per the plan (decision point 3), a tracker that misses Pedestrian > 75 in the spec goes back
    to the project owner. Changing the tracker's inputs after this result would be chosen with
    val in view, so it is a question for them, not a quiet fix.
- **A4b: what the tracker is fed (2026-12-07, written before the runs, after the val result
  above).**
  - **Hypothesis.** Each class's tracker input should be chosen for MOTA, not for AP: at the
    tracker's threshold the head's re-scoring trades recall for precision.
  - **Sources compared, per class:**
    - the fused detections with the dev policy (today's input);
    - the LiDAR-only detections;
    - the fused detections with the head's geometric score for every class (v1.0.0's scoring).
  - **Where and how.** The ten tuning sequences only, with the seed-0 train_core pair and the
    `tuned` profile (`scripts/compare_tracker_inputs.py`).
  - **Rule.** A class's best source replaces today's input if its MOTA is at least 0.5 higher
    and it still wins with each sequence held out in turn. Val is not used.
  - Whether a changed tracker is then scored on val again (a second, logged look, motivated by
    the first) is the project owner's call.
- **A4b outcome (2026-12-07): by the rule, today's input stays for every class.** MOTA on the ten
  tuning sequences with the `tuned` profile (`scripts/compare_tracker_inputs.py`):

  | Class | Fused, dev policy (today's) | LiDAR-only | Fused, geometric score | Rule's held-out check: best / today's |
  |---|---|---|---|---|
  | Car | 84.23 | 84.24 | 84.05 | 86.66 / 84.29 |
  | Pedestrian | 67.70 | 67.70 | 78.29 | 65.56 / 65.56 |
  | Cyclist | 70.84 | 50.29 | 70.84 | 75.48 / 75.48 |

  - **Car.** No source is 0.5 higher.
    - Today's input passes cars through, so it is the LiDAR-only one.
    - The 0.01 between them comes from the GPUs: the two caches were computed on a V100 and an
      A5000. Scores differ by up to 0.001, which moves a detection or two per sequence across the
      score cut-off or NMS.
  - **Cyclist.** Today's input already uses the geometric score.
    - LiDAR-only is 20.6 lower here; on val it is 14.4 higher (77.74 against 63.35).
    - As with AP on dev and val, the head's cyclist re-scoring helps on one set of drives and
      hurts on the other.
  - **Pedestrian: the pooled MOTA and the rule's check disagree.**
    - Pooled, the geometric score makes 140 fewer errors (287 against 427, on 1,322
      pedestrians). Most are misses:
      - fewer in 0017 (770 pedestrians: 195 → 56) and 0011 (195: 94 → 53);
      - more in 0007 (66: 11 → 49) and 0009 (28: 0 → 15).
    - The rule's check averages per-sequence MOTA with equal weight per sequence, each sequence at
      its own best track-score threshold. Today's input wins three small sequences (0004, 0007,
      0009) by 20 to 52 points, so it is picked in every fold.
    - Weighted by pedestrians, those per-sequence results tie: 247 against 251 errors.
    - **So the pooled gain comes from the threshold.** AB3DMOT's MOTA uses one track-score
      threshold for all the sequences it pools.
      - The LiDAR pedestrian scores need a different threshold per sequence: in 0017 today's
        input makes 62 errors at its own threshold and 214 at the pooled one.
      - The head's scores work with one threshold (251 errors at the sequences' own thresholds,
        287 at the pooled one).
    - Sequence 0017 holds 58% of the pedestrians and all of the gain: 142 fewer errors there, 2
      more in the other sequences together.
  - **Diagnostic, added after the run** (`held_out_pooled`, not part of the rule). Each sequence
    is held out in turn; the track-score threshold is chosen on the other nine and the held-out
    sequence is scored at it. Pooled MOTA over the held-out sequences:

    | Class | Today's | LiDAR-only | Geometric | Source picked on the other nine |
    |---|---|---|---|---|
    | Car | 82.72 | 82.72 | 84.05 | 79.87 (geometric when 0020 is held out, else LiDAR-only or today's) |
    | Pedestrian | 64.37 | 64.37 | 76.48 | 65.73 (today's when 0017 is held out, else geometric) |
    | Cyclist | 67.51 | 38.16 | 67.51 | 67.51 (today's in every fold) |

    - Pedestrian: the head's scores keep their gain when the threshold never sees the sequence
      it is scored on (+12.1).
    - Picking the source on the other nine gains only 1.4. Without 0017 the two sources are about
      even, and today's is picked for 0017.
    - Car: the geometric score is 1.3 higher here, but 0.18 lower pooled. The rule keeps today's
      input.
  - **What it means.** The check came from `scripts/tune_tracker.py`, where it guards a search
    over many settings. It measures per-sequence MOTA at per-sequence thresholds, with equal weight
    per sequence, which is not what the acceptance's pooled MOTA measures. The registered verdict
    stands. Whether the tracker takes the head's pedestrian scores, and whether val is then scored
    again (logged), goes to the project owner with decision point 3.

## F1 — the final models, scored once on val
- **Models.**
  - `F1-pp-f3-train-s0`: P3's recipe on the full train split, seed 0, last epoch.
  - `F1-fh-h1-train-s0`: H1's recipe on it, with the full-train YOLO's last epoch and the
    per-class policy chosen on dev, recorded in the checkpoint.
- **Acceptance** (the plan's, fixed before training):
  - PointPillars: Car ≥ 77.4, Cyclist ≥ 61.9, Pedestrian ≥ about 50.
  - Fusion (A3):
    - at least LiDAR-only in every robustness scenario;
    - every class within 0.5 of LiDAR-only;
    - under 8% lost at 50% point dropout.
- **Outcome (2026-12-07): PointPillars meets Car and Cyclist; fusion fails on cyclists.**
  Val, Moderate 3D AP (R40):

  | Model | Car | Pedestrian | Cyclist | mAP |
  |---|---|---|---|---|
  | v1.2 LiDAR-only | 78.76 | 48.34 | 62.82 | 63.31 |
  | v1.2 fusion, its policy | 78.76 | 48.34 | 56.66 | 61.25 |
  | v1.2 fusion, image removed at test time | 78.76 | 48.34 | 64.40 | 63.83 |
  | v1.0.0 LiDAR-only | 75.33 | 44.91 | 59.22 | 59.82 |
  | v1.0.0 fusion | 81.25 | 51.25 | 55.92 | 62.81 |

  - PointPillars gains 3.4–3.6 AP on every class over v1.0.0.
    - It meets the spec's Car > 75 and Cyclist > 60.
    - Pedestrian (48.34) misses both the spec's 55 and the plan's ~50.
    - Against the OpenPCDet reference weights run through this pipeline (78.41 / 51.42 /
      62.90), it is +0.35 on Car and −0.08 on Cyclist.
  - **The fusion head's cyclist re-scoring reverses on val:**
    - −6.16 AP against LiDAR-only, where dev showed +6.05;
    - the same head without the image is +1.58;
    - v1.0.0's head also lost cyclists on val (−3.30).

    One difference from dev: the dev heads used the YOLO fine-tuned on train_core, the final
    head the full-train one. Whether that explains the reversal is untested.
  - Car and Pedestrian pass through, so they equal LiDAR-only exactly.
- **nuScenes-mini, zero-shot, one sweep** (nuScenes mAP): LiDAR-only 18.45 (v1.0.0: 11.3), fusion
  27.44 (16.6). The fusion gain is mostly on cyclists, and there are only 23 of them.
- **Robustness on val:** fusion is at least LiDAR-only in four scenarios of six. The two it
  fails are those where it uses the camera with enough points. mAP, with Cyclist in brackets:

  | Scenario | LiDAR-only | Fusion |
  |---|---|---|
  | Full | 63.31 (62.81) | 61.25 (56.65) |
  | No camera | 63.31 (62.81) | 63.84 (64.41) |
  | 50% dropout | 58.46 (54.28) | 57.97 (52.83) |
  | 90% dropout | 25.80 (9.57) | 28.81 (18.60) |
  | No camera + 50% dropout | 58.46 (54.28) | 58.53 (54.49) |
  | LiDAR missing | 0.00 | 0.43 (the camera-only fallback) |

  - Fusion loses 5.4% of its mAP at 50% dropout, under the 8% limit.
  - It is still below LiDAR-only there, and on full sensors; A3's criteria fail on val.
  - At loose IoU (Car 0.5, others 0.25) fusion still trails LiDAR-only on cyclists by 7.7 AP
    (67.13 against 74.81). The head ranks real cyclists down; this is not about box precision.
  - KITTI's C++ devkit reproduces every number above to within 0.01.
- **Ledger note.** The evaluation was split over faster GPUs after its main pass: the first
  job's loose-IoU step had started (and logged) when it was cancelled, so the val ledger holds
  one extra `evaluate` entry for the same models and reason.

## Project owner's decisions after F1 and A4b (2026-12-07)
Each was asked with the results above in view, so none is a selection made on dev. They are
recorded in the final head's checkpoint (`scripts/set_fusion_policy.py --set ... --tracker-input
... --reason`), which keeps the dev selection's report and lists the changes.
- **Cyclists pass through, like cars and pedestrians.**
  - The shipped fusion model's detections are then the LiDAR-only ones for every class. It
    can never be worse than LiDAR-only, and its val numbers are known: 78.76 / 48.34 / 62.82.
  - A3's criteria now hold on val by construction, not because fusion helps: on KITTI the image
    adds nothing to the detections.
  - The nuScenes one-sweep gain (27.44 against 18.45, mostly 23 cyclists) goes too.
  - The camera still serves the tracker (below) and the camera-only fallback.
- **Pedestrians' tracker takes the head's plain re-scoring** (`tracker_input: {Pedestrian:
  plain}`, A4b's "geometric" source), decoded from the same head pass. The published detections
  do not change.
  - Val is scored once more for it (logged), and the result is reported as it comes.
  - The other classes' trackers take the published detections. So cyclists are tracked on
    LiDAR-only detections, which follows from the decision above; it was not asked separately.
    On the tuning sequences that is the worse input (50.29 against 70.84); on val the better one
    (77.74 against 63.35, seen before the decision).
  - Without an image the tracker takes the published detections: only fused detections were
    compared.
  - **Val, the second look (2026-12-09), as it came.** AB3DMOT's 11 val sequences, final models,
    MOTA (recall / precision, ID switches):

    | Tracker input, profile | Car | Pedestrian | Cyclist |
    |---|---|---|---|
    | Pedestrians on the head's plain scores, tuned | 86.29 (91.7 / 96.1, 0) | **77.83** (85.1 / 92.7, 5) | 77.74 (95.2 / 84.8, 0) |
    | Pedestrians on the head's plain scores, spec | 86.01 (91.8 / 95.9, 0) | 75.77 (80.1 / 95.3, 3) | 77.74 (95.2 / 84.8, 0) |
    | The first look: fusion with the dev policy, tuned | 86.26 (91.7 / 96.1, 0) | 65.73 (85.8 / 81.7, 6) | 63.35 (65.1 / 98.1, 0) |
    | v1.0.0 fusion, spec | 87.16 (91.1 / 97.5, 1) | 74.90 (80.2 / 94.3, 3) | 61.20 (62.9 / 98.4, 0) |

    - A4's acceptance holds: Pedestrian MOTA > 75 (77.83), Car ≥ spec − 0.5 (86.29 against
      86.01), at most 5 more ID switches per class (Pedestrian +2).
    - As on the tuning sequences, the head's scores lift the pedestrians' precision (81.7 → 92.7%)
      at the same recall, +12.1 MOTA against the first look.
    - Against v1.0.0 Pedestrian is +2.9 and Cyclist +16.5. Car is 0.87 lower: v1.0.0's head
      re-scored cars too (precision 97.5%), and v1.2 passes them through.
    - This is val's second tracking look, decided before it ran; the ledger holds its two entries
      (tuned and spec profiles, one reason).
- **Pedestrian > 55 is not met, and that is accepted.**
  - v1.2's PointPillars reaches 48.34 on val.
  - OpenPCDet's PointPillars weights reach 51.42 through this pipeline.
  - CenterPillar, the stronger detector tried, stopped at C3 (Pedestrian −0.56 against P3 on dev).
  - Published detectors above 55 are heavier two-stage designs, outside this project's
    real-time budget and TensorRT path.
- **The ROS node runs the `tuned` tracker profile** that A4 accepted (it ran the spec's settings
  for every class until now). Its confidence threshold (0.5) is the node's own: detections are
  scored for tracking at 0.1 in `scripts/track.py`.

## A6 — cross-fitted camera features for the fusion head (written 2026-12-11, before any run)
- **Hypothesis.** The fusion head learns how far to trust camera features from images the camera
  model memorized during its own fine-tune (YOLOv8m, last of 100 epochs), so in training the
  features are cleaner than on new drives and the head over-trusts the camera. Training the head on
  features from a camera model that never saw the image (cross-fitting) should make the image help
  on new drives. Hint, not evidence: v1.0.0's camera (epoch 60) added Car +6.0 and Pedestrian +5.9
  on val; v1.2's (epoch 100) added nothing on dev and cost cyclists 7.7 on val.
- **B0, a check before training.** The train_core YOLO's (`kitti_yolov8m_core/last.pt`) 2D AP
  (Moderate, R40) on its own training frames (train_core) and on dev.
  - Stop rule: if train_core exceeds dev by less than 2 points on every class, the memorization
    gap is too small to matter; A6 stops there.
  - Also reported: the drive-level bootstrap interval of fusion − LiDAR-only Cyclist AP on dev for
    the H1p3 heads (plain geometric scoring), i.e. how firm dev's +6 was.
- **Arms** (P3 LiDAR `B3-pp-p3-core-s{0,1}`, H1's head recipe, seeds 0 and 1, last epoch):
  - H1 (exists): `A3-fh-h1p3-core-s{0,1}`, the train_core YOLO's features in training.
  - X1: `A6-fh-x1p3-core-s{0,1}`. train_core is split into two drive-disjoint folds balanced on
    Moderate pedestrians and cyclists (`scripts/make_folds.py`, seed 0). A YOLOv8m is fine-tuned on
    each fold as the train_core one was (100 epochs, last epoch, Ultralytics watching dev). A
    training frame gets its ROI features from the other fold's camera. Validation and test use the
    train_core YOLO, as for H1.
- **Rule.** Adopt X1 if, with plain geometric scoring for every class, on two-seed dev means:
  - fusion mAP ≥ H1's + 0.5, with the paired drive-level bootstrap interval of the difference
    excluding zero;
  - no class below H1 by more than ADR-009's thresholds (Car 0.5, Pedestrian 1.0, Cyclist 1.5).

  (`scripts/compare_arms.py --min-gain mAP=0.5`.) Each arm's camera contribution per class
  (image on against image zeroed) is reported either way.
- **If X1 is adopted:**
  - its per-class policy is chosen on dev, where a class takes a non-passthrough preset only if the
    bootstrap interval of (preset − LiDAR-only) also excludes zero;
  - pedestrians' tracker input is re-checked on the tuning sequences: the head's plain scores stay
    if their pooled MOTA is ≥ 0.5 higher and the fixed-source held-out diagnostic agrees;
  - the final head `F2-fh-x1-train-s0` trains on train with two fold cameras on train's folds and
    the shipped camera (v1.2.0's) at test time;
  - val is scored once (AP, loose IoU, robustness, devkit, tracking);
  - shipping rule, the owner's v1.2 principle: any class whose fusion AP on val trails LiDAR-only
    by more than 0.5 passes through in the shipped head, recorded as val-informed.
- **If not:** recorded here and in ADR-001; nothing ships from A6.
- **B0 outcome (2026-12-11): continue.**
  - The train_core YOLO, Moderate 2D AP (Car / Pedestrian / Cyclist): 99.92 / 99.08 / 99.94 on
    its own training frames, 90.22 / 67.74 / 76.17 on dev. It has memorized its training images:
    9.7 to 31.3 points above dev, far past the 2-point stop rule.
  - How firm dev's fusion gain was (H1p3 heads, plain geometric scoring, two seeds, 24 drives,
    paired bootstrap):

    | | LiDAR-only | Fusion | Fusion − LiDAR-only | 95% interval | Image on − image zeroed | 95% interval |
    |---|---|---|---|---|---|---|
    | Car | 72.65 | 71.64 | −1.02 | [−4.05, +0.82] | −0.87 | [−4.07, +0.58] |
    | Pedestrian | 53.04 | 51.87 | −1.17 | [−4.99, +6.12] | +0.25 | [−2.61, +5.48] |
    | Cyclist | 74.71 | 80.76 | +6.05 | [−1.85, +8.48] | +1.32 | [−3.62, +3.26] |
    | mAP | 66.80 | 68.09 | +1.29 | [−3.06, +4.67] | +0.23 | [−3.33, +2.91] |

  - Dev's +6.05 on cyclists, which chose v1.2's policy, was never distinguishable from zero, and
    the image added nothing measurable on dev. With 24 drives the intervals span about ±3–4 AP, so
    A6's rule (interval of the mAP gain above zero) needs a large effect to pass.
- **B1 outcome (2026-12-12): X1 is not adopted; nothing ships from A6.**
  - Fold cameras: `kitti_yolov8m_core_f{0,1}` (YOLOv8m, 100 epochs, last epoch) on
    `train_core_fold{0,1}` (1484 / 1488 frames, 50 / 22 drives). X1's heads trained with each frame's
    features from the other fold's camera, as logged by `train_fusion.py`.
  - The rule, X1 against H1, fusion with plain geometric scoring, two seeds, 24 dev drives, 1000
    paired resamples (`outputs/eval/a6_rule_x1_vs_h1.json`):

    | | H1 | X1 | X1 − H1 | 95% interval | threshold |
    |---|---|---|---|---|---|
    | Car | 71.64 | 70.48 | −1.16 | [−2.88, +0.55] | 0.5 |
    | Pedestrian | 51.87 | 56.35 | +4.48 | [+1.61, +5.55] | 1.0 |
    | Cyclist | 80.76 | 73.85 | −6.91 | [−11.54, +1.93] | 1.5 |
    | mAP | 68.09 | 66.89 | −1.20 | [−3.76, +2.46] | 0.5 |

    The mAP gain is −1.20 (needed ≥ +0.5 with the interval above zero), and Car and Cyclist both
    fall past their thresholds: X1 fails on all three counts.
  - X1's image contribution (image on against zeroed; `a6_x1p3_camera_contribution.json`) and
    fusion against LiDAR-only (`a6_x1p3_fusion_vs_lidar.json`):

    | | Image on − zeroed | 95% interval | Fusion − LiDAR-only | 95% interval |
    |---|---|---|---|---|
    | Car | −2.02 | [−4.66, −0.39] | −2.18 | [−5.03, −0.60] |
    | Pedestrian | +4.60 | [+2.76, +7.27] | +3.31 | [+0.50, +7.78] |
    | Cyclist | −4.85 | [−8.09, +0.64] | −0.86 | [−3.17, +2.63] |
    | mAP | −0.76 | [−1.65, +1.30] | +0.09 | [−1.09, +1.35] |

  - Per seed (fusion, Moderate 3D AP R40, Car / Pedestrian / Cyclist): H1 72.67 / 50.28 / 78.86 and
    70.60 / 53.46 / 82.65; X1 70.93 / 55.31 / 66.39 and 70.03 / 57.38 / 81.30.
  - **Reading.** Cross-fitting changed what the head takes from the image, but not into a net gain.
    For pedestrians the image now helps in both seeds (+6.3 and +2.9 image on against zeroed),
    the first class on dev whose image contribution is clear of zero: consistent with the
    hypothesis that the head had learned to distrust what the memorized camera showed it. For cars
    it costs about 2 AP, and cyclists swing by 15 AP between seeds (66.4 against 81.3), so on 24
    drives with about 110 Moderate cyclists the cyclist result is noise in either direction.
  - **Not tested here, and not to be read as found:** a head that uses the cross-fitted image for
    pedestrians only. Dev suggested it, so dev cannot confirm it; it would need its own
    pre-registration and evidence from data that did not suggest it.

## A7 — cross-fitted camera features for pedestrians only (written 2026-12-13, before any run)
- **Hypothesis.** A6's pedestrian gain is real. An X1 head (cross-fitted camera features)
  decoding with the policy `{Car: passthrough, Cyclist: passthrough, Pedestrian: geometric}`
  beats LiDAR-only on pedestrians, and leaves cars and cyclists exactly as LiDAR-only.
- **Where the idea came from.** A6's X1 heads, seeds 0 and 1, on dev: pedestrian fusion −
  LiDAR-only +3.31 [+0.50, +7.78], image on − zeroed +4.60 [+2.76, +7.27]. Dev suggested it, so
  those two runs are reported with the policy but are not part of the rule.
- **Arms.** Two new head seeds on the existing P3 LiDAR models and A6's fold cameras
  (`kitti_yolov8m_core_f{0,1}`): `A7-fh-x1p3-core-s2` on `B3-pp-p3-core-s0` and
  `A7-fh-x1p3-core-s3` on `B3-pp-p3-core-s1` (`experiments.sh x7 <seed>`). X1's recipe otherwise;
  the train_core YOLO at test.
  - Limitation, stated now: the LiDAR models and the dev drives are the ones that suggested the
    idea, so only the head's randomness is new. Val is the real confirmation.
- **Dev rule.** Two-seed means, lidar_only against fusion of the same runs, paired drive-level
  bootstrap (`compare_arms.py --modality-a lidar_only --modality-b fusion --min-gain mAP=0
  Pedestrian=1.0`). Adopt if:
  - Pedestrian fusion − LiDAR-only ≥ +1.0 AP, with its 95% interval above zero;
  - Car and Cyclist identical to LiDAR-only (difference exactly 0, a check that passthrough works).
- **If adopted:**
  - pedestrians' tracker input, on the tuning sequences with the seed-0 train_core pair: today's
    `plain` stays unless the published (policy) rows are ≥ 0.5 pooled MOTA better and the
    fixed-source held-out diagnostic agrees;
  - the final head `F2-fh-x1-train-s0`: F1's LiDAR model, fold cameras on train's folds,
    v1.2.0's camera at test, with the policy above;
  - val is scored once (AP, loose IoU, robustness, devkit; tracking if it ships);
  - **shipping rule:** pedestrians use the camera in the shipped head only if val Pedestrian
    fusion AP ≥ LiDAR-only + 0.5. Otherwise every class stays passed through and nothing ships
    from A7, recorded as val-informed.
- **If not:** recorded here and in ADR-001; nothing ships from A7. The fold cameras on train
  (started alongside the dev heads to save time) are discarded.
- **A7 outcome (2026-12-15): not adopted; nothing ships from A7.**
  - The rule: fresh seeds 2 and 3, LiDAR-only against fusion of the same runs, 24 dev drives,
    1000 paired resamples (`outputs/eval/a7_rule.json`):

    | | LiDAR-only | Fusion | Fusion − LiDAR-only | 95% interval | threshold |
    |---|---|---|---|---|---|
    | Car | 72.65 | 72.65 | +0.00 | [+0.00, +0.00] | 0.5 |
    | Pedestrian | 53.04 | 54.60 | +1.56 | [−1.36, +6.34] | 1.0 |
    | Cyclist | 74.71 | 74.71 | +0.00 | [+0.00, +0.00] | 1.5 |
    | mAP | 66.80 | 67.32 | +0.52 | [−0.45, +2.11] | 0.5 |

    The pedestrian gain reaches +1.0, but its interval is not above zero, so LiDAR-only stays. Car
    and Cyclist are exactly LiDAR-only's: the passthrough check holds.
  - Per seed (Moderate 3D AP R40, Pedestrian; LiDAR-only / fusion / fusion with the image zeroed):

    | Seed | LiDAR model | LiDAR-only | Fusion | Image zeroed |
    |---|---|---|---|---|
    | 2 (in the rule) | `B3-pp-p3-core-s0` | 50.46 | 52.66 | 48.10 |
    | 3 (in the rule) | `B3-pp-p3-core-s1` | 55.62 | 56.55 | 55.20 |
    | 0 (A6's, reported) | `B3-pp-p3-core-s0` | 50.46 | 55.31 | 49.04 |
    | 1 (A6's, reported) | `B3-pp-p3-core-s1` | 55.62 | 57.38 | 54.46 |

  - Reported, not part of the rule: all four seeds, fusion − LiDAR-only +2.44 [−0.38, +7.03]
    (`a7_four_seeds.json`); the image on the fresh seeds, on − zeroed, +2.96 [+0.94, +6.33]
    (`a7_camera_contribution.json`).
  - **Reading.** The head does use the image for pedestrians. Image on against zeroed is clear of
    zero on the fresh seeds, as it was on A6's. But part of that only makes up for the head's own
    cost: with the image zeroed, the head is 1.4 AP below LiDAR-only (51.65 against 53.04). What
    is left over LiDAR-only is small next to the spread between drives. The fresh seeds gained
    less than the two that suggested the idea (+1.56 against +3.31), as expected once those seeds
    are set aside. With 24 drives, the interval needs an effect of about 3 AP to clear zero.
  - **A change from the plan above:** the train-fold cameras (`kitti_yolov8m_f{0,1}`, 2D mAP
    89.55 and 82.76 on dev) are kept on cluster storage instead of discarded. The roadmap's next
    camera experiment, point painting, needs cameras cross-fitted on train's folds. These were
    trained before A7's result existed, and nothing A7 found chose or tuned them.

## A4c — a live publishing rule closer to the offline protocol (written 2026-12-13, before the sweep)
- **The gap.** On the tuning sequences the node's published tracks score 79.65 / 76.32 / 42.66
  MOTA against 84.77 / 81.16 / 52.25 for AB3DMOT's protocol on the same tracks. That protocol
  judges each track by its mean score over its whole life, afterwards. The node publishes a track
  in frames where its mean so far reaches a per-class threshold.
- **Diagnostic, chooses nothing:** FN / FP / ID switches per class (unfiltered, offline, live),
  and a fixed-lag curve: frame t − d published using the mean up to frame t, d ∈ {0, 1, 2, 3, 5,
  10}, thresholds re-swept per d. A lag delays every published track by d × 0.1 s, a product
  decision for the owner; the node keeps d = 0 unless the owner chooses otherwise.
- **Rule family** (causal, per class), which contains today's rule:
  - hysteresis: a track starts being published once its mean so far ≥ `on`, and stops once it
    falls below `off` (`off` ≤ `on`; `off = on` is today's rule);
  - minimum hits: a track is published only once it has ≥ `min_hits` associated detections;
  - grid: `on` 0.05–0.95 in steps of 0.05; `off` ∈ {on, on − 0.1, on − 0.2, on − 0.3, 0};
    `min_hits` ∈ {1, 2, 3}.
- **Where and how.** The ten tuning sequences, the `tuned` profile, the train_core pair's caches
  as each tracker is fed (`scripts/choose_publish_thresholds.py`). Val is not used to choose.
- **Rule.** Leave one sequence out: for each sequence, the family's best parameters on the other
  nine score the held-out one, errors summed over the ten. The same for today's rule (threshold
  re-picked without the held-out sequence). The extended family replaces today's rule for a class
  if its held-out MOTA is ≥ 1.0 higher. The shipped parameters are the best on all ten sequences.
- **Reported once on val, whatever it shows:** the MOTA of what the node publishes, with the
  shipped models and rule (`scripts/node_tracking_check.py --seqs val --final`, logged).
- **A4c outcome (2026-12-13): today's rule stays for every class.** Tuning sequences, `tuned`
  profile, the train_core pair's caches (Car and Cyclist LiDAR-only, Pedestrian the head's
  geometric score). Each live column is fitted to all ten sequences, then with each sequence held
  out in turn (`scripts/choose_publish_thresholds.py`):

  | Class | AB3DMOT afterwards | Today's rule | held out | Best of the family | held out |
  |---|---|---|---|---|---|
  | Car | 84.24 | 78.96 (0.4) | 78.96 | 79.64 (start 0.4, min_hits 2) | 77.97 |
  | Pedestrian | 78.29 | 76.10 (0.15) | 74.36 | 76.78 (start 0.2, keep 0.1) | 74.81 |
  | Cyclist | 50.29 | 40.51 (0.55) | 35.03 | 46.97 (start 0.45, min_hits 3) | 35.03 |

  - Fitted to all ten sequences, the family gains 0.7 / 0.7 / 6.5. Held out, the gains are
    −0.99 / +0.45 / 0.00, so no class reaches +1.0. Today's own held-out MOTA is lower than its
    fitted one for pedestrians and cyclists (−1.7, −5.5): the tuning-sequence live numbers are
    somewhat optimistic.
  - Errors (FN / FP / IDS), AB3DMOT afterwards against today's live rule:
    - Car: 1537 / 935 / 1 against 2251 / 1048 / 2;
    - Pedestrian: 223 / 64 / 0 against 201 / 115 / 0;
    - Cyclist: 190 / 64 / 0 against 250 / 54 / 0.

    Cars and cyclists lose the starts of real tracks; pedestrians keep false tracks longer.
  - Fixed-lag curve (today's rule, threshold re-swept per lag; MOTA at a lag of 0 / 1 / 2 / 3 / 5 /
    10 scans):
    - Car: 78.96 / 79.94 / 80.52 / 81.01 / 81.65 / 82.16;
    - Pedestrian: 76.10 / 76.85 / 76.85 / 76.93 / 77.23 / 76.78;
    - Cyclist: 40.51 / 41.10 / 41.68 / 42.27 / 42.66 / 43.64.

    The node keeps no lag. The project owner chose no delay (2026-12-14): a track published a
    scan later reaches the planner 0.1 s (1.4 m at 50 km/h) later, which outweighs about one
    point of MOTA. No delay option is implemented.
  - Rule keys in the config are `start` and `keep`: YAML reads `on` and `off` as booleans.
- **Reported once on val (2026-12-15),** the shipped v1.2 models and `tuned` profile, the node's
  code over AB3DMOT's 11 val sequences (`scripts/node_tracking_check.py --seqs val --final`,
  logged in `experiments/val_ledger.csv`; `outputs/tracking/node_check_val.json`):

  | Class | Node's tracks, AB3DMOT's threshold afterwards | As published live (threshold) | Live cost |
  |---|---|---|---|
  | Car | 86.31 | 80.69 (0.40) | −5.62 |
  | Pedestrian | 77.82 | 76.09 (0.15) | −1.73 |
  | Cyclist | 77.74 | 65.80 (0.55) | −11.94 |

  The first column equals the README's v1.2 tracking numbers (86.29 / 77.83 / 77.74, from
  `scripts/track.py`) within 0.02: the node's trackers run as tracking was evaluated, on val as on
  the tuning sequences. The live cost is the same shape as on the tuning sequences (−5.12 / −4.84 /
  −9.59): cars and cyclists pay most, because the live rule misses the starts of real tracks.

## Observation: with the camera off, the node publishes false pedestrians (2026-12-15)

Seen while making the 3D viewer's what-if views (`scripts/whatif_detections.py`,
`scripts/export_web_scene.py`) on tracking drive 0015. Drive 0015 is one of AB3DMOT's val
sequences, so no number below is a score, and nothing here is chosen from it.

- **What happens.** With no image, the pedestrian tracker's input falls back from the head's
  plain re-scoring to the published (LiDAR) detections. The live threshold for pedestrians (0.15,
  `configs/tracking.yaml`) was chosen for the re-scoring's scores. On the LiDAR scores it lets many
  more tracks through: the node published 8.9 pedestrian tracks a frame, against 1.4 with the
  camera and 2.0 labeled pedestrians. Cars and cyclists published the same as with the camera.
- **Pedestrian detections from 0.1 up on this drive:** 477 with the camera, 5,326 without.
- **What to do (roadmap phase 2, health and degradation).** Give camera-off pedestrian publishing
  its own threshold, chosen on the ten tuning sequences with camera-off detection caches
  (`scripts/choose_publish_thresholds.py`). Have the health monitor report the camera-off mode.
  Only then look at val, once, as for any final model.
- **Fixed (2026-12-16): a camera-off threshold for pedestrians, 0.35.**
  - Chosen as A4c chose today's thresholds: `scripts/choose_publish_thresholds.py` on the ten
    tuning sequences, the train_core pair (`B3-pp-p3-core-s0` + `A3-fh-h1p3-core-s0`, the
    train_core camera), detections from `scripts/whatif_detections.py`. Its camera-on detections
    reproduce A4c's cache on all ten sequences (same counts and scores), and the chooser returns
    A4c's 0.15 (live MOTA 76.10, held out 74.36) from them.
  - Camera off, pedestrians (1,322 labelled objects):

    | Rule | Live MOTA | Held out | FN / FP |
    |---|---|---|---|
    | today's 0.15 | −84.11 | | |
    | best single threshold, 0.35 | 48.34 | 48.34 | 549 / 134 |
    | best of the family ({start 0.35, keep 0.35, min_hits 3}) | 52.87 | 47.73 | 563 / 60 |
    | AB3DMOT's threshold afterwards (not live) | 71.48 | | 293 / 84 |

    The family does not beat the single threshold held out, so the single threshold ships:
    `publish_camera_off: {Pedestrian: 0.35}` in `configs/tracking.yaml`. The node applies it to
    scans published without their image; the health monitor reports that mode ("LiDAR only").
  - On drive 0015 (not a score), the camera-off replay now publishes 3.2 pedestrian tracks a
    frame, against 8.9 before, 1.4 with the camera and 2.0 labelled.
  - **On val, scored once (2026-12-16;** v1.2's shipped models and fusion config, camera-off
    detections of the 11 val sequences, `scripts/published_mota.py`,
    `results/node/published_mota_camera_off_val.json`): pedestrians published without the camera
    score live MOTA **49.42** with 0.35 (FN 1,228, FP 3,716, IDS 6; 9,787 objects), against −150.42
    with the camera's 0.15 (23,906 false positives) and 65.73 with AB3DMOT's threshold afterwards.
    With the camera they score 76.09 as published.

## A8 — box painting: the camera's 2D boxes on the LiDAR points (written 2026-12-16, before any run)
- **Hypothesis.** Late fusion re-scores boxes the LiDAR has already found, so it cannot add a
  pedestrian the LiDAR missed; on dev it never gained clearly (A3, A6, A7). Early fusion can. Each
  LiDAR point gets the camera's per-class score at its pixel before PointPillars sees it. The
  pillar network can then find pedestrians that have few points (far away, partly hidden) where
  the camera is sure. Expected: pedestrians gain a few AP; cars barely change; cyclists uncertain
  (about 110 Moderate cyclists on dev). PointPainting (Vora et al., CVPR 2020) reported its
  largest gains on pedestrians with PointPillars, using segmentation masks instead of boxes.
- **Fixed before the runs:**
  - Paint: three channels (Car, Pedestrian, Cyclist). A point's value for a class is the highest
    score among that class's 2D boxes containing its pixel, 0 if none; boxes below 0.1 are
    ignored. Points become x, y, z, intensity, car, pedestrian, cyclist
    (`model.num_point_features: 7`).
  - 2D boxes: the camera network's own pass on the image padded at the bottom and right, the pass
    that already gives the fusion head its features. Per-class NMS at IoU 0.45; boxes kept from
    0.05 in the cache (`scripts/cache_detections_2d.py`).
  - Cross-fitting: each training frame is painted by the fold camera that never saw it (A6's
    `kitti_yolov8m_core_f{0,1}` on `train_core_fold{0,1}`). Dev is painted by the train_core camera
    (`kitti_yolov8m_core`), as A6 and A7 used it.
  - Pasted objects (GT sampling) carry the paint of their own source frame, from the same
    cross-fitted detections.
  - Paint dropout: 20% of training frames have all paint set to zero (ADR-006's camera dropout
    rate), so the model also learns to detect without the camera.
  - Everything else is P3's recipe (`experiments.sh p3`): seeds 0 and 1, 80 epochs, trained on
    train_core and validated on dev while training (progress only).
- **Arms.** A: P3, `B3-pp-p3-core-s{0,1}` (exist). B: `A8-pp-paint-core-s{0,1}`
  (`experiments.sh a8 <seed>`). Both are scored LiDAR-only on dev, B with its painted points.
- **Dev rule.** Two-seed means, paired drive-level bootstrap (24 dev drives, 1000 resamples,
  `compare_arms.py --min-gain mAP=0 Pedestrian=1.5 --max-drop Car=1.0 Pedestrian=1.0 Cyclist=1.0
  --no-map-interval`). Adopt B if all hold:
  1. Pedestrian B − A ≥ +1.5 AP, with its 95% interval above zero;
  2. mAP B − A ≥ 0;
  3. no class below A by more than 1.0 AP;
  4. robustness, F1's acceptance applied to the new model:
     - at 50% point dropout (camera on), B loses less than 8% of its mAP
       (`robustness.py --split dev`);
     - with the camera off (all paint zero, `evaluate.py --no-paint`), every class is within
       1.0 AP of A. The node runs one LiDAR model, so the painted model must also stand in for
       P3 when the camera fails.
- **If adopted:**
  - the final model `F2-pp-paint-train-s0`: P3 with painting on the full train split, seed 0.
    Train frames are painted by the train-fold cameras (`kitti_yolov8m_f{0,1}`, kept from A7 for
    this), val by v1.2.0's camera (the full-train YOLO, which never saw val);
  - the fusion head is retrained on it with v1.2's recipe and camera (`F2-fh-h1-paint-train-s0`),
    every class passed through (the owner's v1.2 decision). Pedestrians' tracker input is
    re-chosen on the tuning sequences with a train_core pair (`A8-pp-paint-core-s0` and a head on
    it). The head's plain re-scoring stays unless the painted detections are ≥ 0.5 pooled MOTA
    better and the held-out diagnostic agrees;
  - val is scored once: AP, loose IoU, the six robustness scenarios, the devkit check, and
    tracking if it ships;
  - **shipping rule:** it ships if, on val, mAP ≥ v1.2's LiDAR-only 63.31; with the camera off,
    every class is within 1.0 AP of v1.2's LiDAR-only; and less than 8% is lost at 50% point
    dropout. Otherwise nothing ships, recorded as val-informed;
  - run time: the camera runs before the LiDAR stage, and one camera pass gives both the boxes
    and the head's features. Painting runs on the GPU. The TensorRT pillar plugin gets a
    point-width parameter (checked with `scripts/plugin_parity.py`). Without an image the node
    paints zeros.
- **If not adopted:** recorded here and in ADR-001; nothing ships. Phase 3 moves on to IoU-aware
  re-scoring.
- **Limitations, stated now:**
  - Box painting paints everything inside a box, including background behind a pedestrian;
    segmentation would be sharper.
  - The train_core camera that paints dev saw twice as many frames as the fold cameras that
    painted training, so test-time paint is somewhat better than training paint. The final model
    has the same gap.
  - With 24 dev drives an effect needs to be about 3 AP for its interval to clear zero (A7), so
    a real gain of 1.5 to 3 AP can fail rule 1.
- **Outcome (2026-12-16): not adopted.** Rule 1 and the 50% dropout check hold. Rule 2, rule 3
  and the camera-off check fail. Nothing ships.
  - The rule (`outputs/eval/compare_A8-pp-paint-core.json`; Moderate 3D AP R40, two-seed means,
    740 dev frames, 24 drives):

    | | P3 | Painted | Painted − P3 | 95% interval | Most a class may drop |
    |---|---|---|---|---|---|
    | Car | 72.66 | 72.69 | +0.03 | [−0.57, +1.97] | 1.0 |
    | Pedestrian | 52.94 | 56.18 | +3.24 | [+1.88, +4.20] | 1.0 |
    | Cyclist | 74.72 | 69.34 | −5.38 | [−6.97, +1.84] | 1.0 |
    | mAP | 66.77 | 66.07 | −0.70 | [−1.40, +2.02] | — |

    1. Pedestrian +3.24 ≥ +1.5, with its interval above zero: holds.
    2. mAP −0.70 < 0: fails.
    3. Cyclist −5.38 < −1.0: fails.
    4. 50% point dropout costs 5% and 6% of mAP (< 8%): holds. Camera off
       (`compare_A8-pp-paint-core_camoff.json`, painted model with all paint zeroed − P3): Car
       −1.40 [−2.13, +0.07], Pedestrian −7.06 [−8.26, −6.21], Cyclist −2.03 [−5.12, +4.09],
       mAP −3.50 [−4.76, −1.13]. Every class is more than 1.0 below P3: fails.
  - Per seed (Car / Pedestrian / Cyclist / mAP):

    | Seed | P3 | Painted | Painted, camera off | Painted, 50% of points dropped |
    |---|---|---|---|---|
    | 0 | 72.69 / 50.46 / 73.31 / 65.49 | 72.31 / 55.66 / 64.87 / 64.28 | 70.71 / 48.87 / 68.48 / 62.69 | 68.25 / 49.96 / 64.95 / 61.05 (−5%) |
    | 1 | 72.62 / 55.62 / 76.10 / 68.11 | 73.07 / 56.70 / 73.81 / 67.86 | 71.81 / 42.90 / 76.90 / 63.87 | 67.68 / 53.42 / 70.08 / 63.73 (−6%) |

    The runs' own last evaluation while training differs from the scoring job's by up to 0.26 AP
    (seed 0's pedestrians, 55.92). The rule uses the scoring job's numbers.
  - **Reading.**
    - Painting helps pedestrians, in both seeds (+5.20 and +1.08). It is the first camera result
      on dev whose detection gain over LiDAR-only clears zero. A3, A6 and A7 found only gains
      within the drive-to-drive spread.
    - It cost cyclists: −8.44 in seed 0 and −2.29 in seed 1. The interval spans zero, so part of
      the drop may be seed noise on about 110 cyclists. The rule used the point estimate, as
      written.
    - The painted model relies on the paint for pedestrians. With the paint zeroed, pedestrians
      fall 7.06 below P3 (−1.59 and −12.72 by seed). Leaving 20% of training frames unpainted
      did not teach it to do without the camera. The node runs one LiDAR model, so a camera
      outage would cost more than running today's LiDAR-only model.
  - **Raised by dev, not tested.** More paint dropout (for example half the frames), or a
    pedestrian channel only, might keep the pedestrian gain and cost less on cyclists and with
    the camera off. Such a variant needs its own pre-registration. Fresh seeds for both arms would
    mean training two more P3 models, because these two seeds suggested the variant.
  - Phase 3 moves on to IoU-aware re-scoring, as planned.

## A9 — IoU-aware re-scoring in the second stage (written 2026-12-16, before any run)
- **Hypothesis.** The fusion head's score answers "is this an object?". It is trained to 1 above
  `fg_iou` (0.6 / 0.5 / 0.5), to 0 below `bg_iou`, and ignored in between. KITTI's AP asks for
  more: a box with IoU 0.45 against a pedestrian counts as a false positive at the 0.5 threshold,
  yet it can score as high as a well-placed box. If the head's score is trained to predict the
  box's overlap with the object instead, a soft target rising with IoU, then well-placed boxes
  rank above poorly placed ones. OpenPCDet's KITTI model zoo reports an IoU-trained second stage
  adding about 3–4 Moderate pedestrian AP to SECOND and to PointRCNN. Expected here: pedestrians
  gain; cars change little; cyclists uncertain (about 110 Moderate cyclists on dev).
- **Fixed before the runs:**
  - Score target: each proposal takes the GT with the highest 3D IoU q, as today. That GT's class
    gets the target clamp((q − 0.25) / 0.5, 0, 1); the other classes get 0. There is no ignore
    band: every proposal counts. The ramp from 0.25 to 0.75 is OpenPCDet's (`roi_iou`,
    `CLS_BG_THRESH` 0.25, `CLS_FG_THRESH` 0.75), the same for every class, not tuned here.
    OpenPCDet matches each proposal only against GT of its own predicted class; here, as in
    today's head, the best GT of any class is used.
  - Box refinement is unchanged: regressed only for proposals above `fg_iou`.
  - Everything else is H1's recipe (`configs/fusion.yaml`, v1.2's head): the train_core YOLO's
    features, 20% camera dropout, point dropout in the head's scans, jittered GT copies, 20
    epochs.
  - Decode: the head's plain re-scoring for every class, i.e. per class the geometric mean of the
    first-stage probability and the head's (now overlap-predicting) score, with the refined box.
    This is the usual IoU-rectified score with equal weights. No per-class policy is chosen on
    dev (`fusion.class_policy={}`).
- **Arms.** Head seeds 0 and 1 on the P3 LiDAR models of the same seed: `A9-fh-iou-core-s{0,1}`
  on `B3-pp-p3-core-s{0,1}` (`experiments.sh a9 <seed>`). Compared: LiDAR-only against fusion of
  the same runs, as in A7. Reported, not part of the rule: A3's H1 heads on the same LiDAR models
  (`A3-fh-h1p3-core-s{0,1}`) with the same plain decode, to show what the target itself changes.
- **Dev rule.** Two-seed means, paired drive-level bootstrap (24 dev drives, 1000 resamples,
  `compare_arms.py --modality-a lidar_only --modality-b fusion --min-gain mAP=0 Pedestrian=1.5
  --max-drop Car=1.0 Pedestrian=1.0 Cyclist=1.0 --no-map-interval`, A8's rule). Adopt if all hold:
  1. Pedestrian fusion − LiDAR-only ≥ +1.5 AP, with its 95% interval above zero;
  2. mAP fusion − LiDAR-only ≥ 0;
  3. no class below LiDAR-only by more than 1.0 AP;
  4. at 50% point dropout, fusion loses less than 8% of its mAP (`robustness.py --split dev`).

  The camera-off case needs no check: without an image the head passes the LiDAR detections
  through (`fusion.no_camera: lidar`), exactly LiDAR-only.
- **If adopted:**
  - each class uses the re-scoring only if its own dev difference has a 95% interval above zero
    (the rule `select_fusion_policy.py` applies since A6). The other classes pass through.
    Pedestrians qualify by rule 1;
  - the final head `F2-fh-iou-train-s0`: A9's recipe on F1's LiDAR model (`F1-pp-f3-train-s0`)
    and v1.2.0's camera, with that policy and `no_camera: lidar`;
  - the tracker: pedestrians already take the head's plain re-scoring (v1.2, A4b), now from the
    new head. Track settings are re-tuned on the tuning sequences with the seed-0 train_core pair
    (`tune_tracker.py`), as A4 tuned them;
  - val is scored once: AP, loose IoU, the six robustness scenarios, the devkit check, tracking;
  - **shipping rule:** a class ships re-scored only if its val fusion AP ≥ its v1.2 LiDAR-only val
    AP (78.76 / 48.34 / 62.82) and val mAP ≥ 63.31. Pedestrian tracking MOTA on val must stay
    within 1.0 of v1.2's 77.83. Otherwise every class stays passed through and nothing ships,
    recorded as val-informed;
  - run time: the head's ONNX and TensorRT engine are exported again. Inputs and outputs are
    unchanged, so the node and the plugins are too.
- **If not adopted:** recorded here and in ADR-001; nothing ships. The roadmap's last Phase 3 step
  is a stronger LiDAR model, only if pedestrians are below 55 on val (v1.2: 48.34). It changes the
  spec, so it is the owner's decision.
- **Limitations, stated now:**
  - With 24 dev drives an effect needs to be about 3 AP for its interval to clear zero (A7).
  - The decoded score is a geometric mean with the first stage, so the head can only partly
    re-rank the LiDAR's boxes.
  - The camera features come from the train_core YOLO, which memorized its training frames (A6).
    The IoU target does not depend on them, but the head still sees them.
- **Outcome (2026-12-16): not adopted.** Rules 1, 2 and 3 fail; rule 4 holds. Nothing ships.
  - The rule (`outputs/eval/compare_A9-fh-iou-core.json`; Moderate 3D AP R40, two-seed means,
    LiDAR-only against fusion of the same runs, 740 dev frames, 24 drives):

    | | LiDAR-only | Fusion (IoU head) | Fusion − LiDAR-only | 95% interval | Most a class may drop |
    |---|---|---|---|---|---|
    | Car | 72.65 | 72.01 | −0.65 | [−2.86, +1.55] | 1.0 |
    | Pedestrian | 53.04 | 51.01 | −2.03 | [−5.96, +5.11] | 1.0 |
    | Cyclist | 74.71 | 69.07 | −5.64 | [−14.33, −3.86] | 1.0 |
    | mAP | 66.80 | 64.03 | −2.77 | [−6.36, +0.14] | — |

    1. Pedestrian −2.03, short of +1.5: fails.
    2. mAP −2.77 < 0: fails.
    3. Pedestrian −2.03 and Cyclist −5.64 below −1.0: fails.
    4. At 50% point dropout fusion loses 5% and 7% of its mAP (< 8%): holds.
  - Per seed (Car / Pedestrian / Cyclist / mAP; the plain decode for both heads):

    | Seed | LiDAR-only | IoU head (A9) | Binary head (A3's H1) |
    |---|---|---|---|
    | 0 | 72.69 / 50.46 / 73.31 / 65.49 | 71.93 / 49.15 / 70.11 / 63.73 | 72.67 / 50.28 / 78.86 / 67.27 |
    | 1 | 72.62 / 55.62 / 76.10 / 68.11 | 72.08 / 52.86 / 68.03 / 64.33 | 70.60 / 53.46 / 82.65 / 68.90 |

  - Reported, not part of the rule: the IoU head against the binary head with the same decode
    (`compare_A9-fh-iou-core_vs_A3-fh-h1p3-core.json`): Car +0.37 [−0.96, +4.23], Pedestrian
    −0.86 [−1.91, −0.36], Cyclist −11.69 [−13.52, −9.27], mAP −4.06 [−5.15, −1.88]. The binary
    head against LiDAR-only (`compare_A3-fh-h1p3-core_plain.json`): Car −1.02, Pedestrian −1.17,
    Cyclist +6.05 [−1.85, +8.48], mAP +1.29, as in A3 (its cyclist gain reversed on val, F1).
  - **Reading.**
    - The overlap target made the head worse than the binary head it replaced: slightly for
      pedestrians, whose interval is below zero, and by about 12 AP for cyclists, in both seeds.
    - Untested explanation: the decode picks each box's class by the largest per-class score, so
      scoring by overlap changes labels as well as ranking. Cyclists, the rarest class, get the
      weakest positive targets.
    - The second stage has now re-scored the LiDAR's boxes four ways (A3, A6, A7, A9) without a
      dev gain clear of the drive-to-drive spread. The camera's only clear pedestrian gain came
      from early fusion (A8), which failed on cyclists and with the camera off.
  - The roadmap's last Phase 3 step, a stronger LiDAR model (pedestrians are 48.34 on val, below
    55), changes the spec, so it is the owner's decision.

## A10 — box painting, second try: pedestrian paint only, half the frames unpainted (written 2026-12-17, before any run)
- **Where the idea came from.** A8 on dev: painting gave pedestrians +3.24 [+1.88, +4.20] over P3.
  It failed because cyclists fell 5.38 and because the model leaned on the paint, so with the
  camera off pedestrians fell 7.06 below P3. Dev suggested this variant, so it is tested on fresh
  seeds for both arms.
- **Hypothesis.** Two changes, each aimed at one of A8's failures:
  - **pedestrian paint only.** Points become x, y, z, intensity, pedestrian
    (`model.num_point_features: 5`). Car paint added nothing in A8 (+0.03), and cyclist paint
    comes from the camera's weakest class. With no cyclist channel, the detector cannot learn to
    trust it;
  - **paint dropout 50%** (A8: 20%). Half the training frames have their paint set to zero, so the
    detector must also learn to find pedestrians without the camera.

  Expected: a smaller pedestrian gain than A8's, cyclists near P3, and with the camera off, every
  class near P3.
- **Fixed before the runs:** everything else is A8's:
  - the same 2D detection caches: train_core cross-fitted by A6's fold cameras, dev by the
    train_core camera;
  - boxes from 0.1, a point's value the highest pedestrian box score at its pixel;
  - pasted objects painted from their source frame;
  - P3's recipe, 80 epochs.
- **Arms.** Fresh seeds 2 and 3 for both arms. A: P3, `B3-pp-p3-core-s{2,3}` (`experiments.sh p3
  <seed>`). B: `A10-pp-paintped-core-s{2,3}` (`experiments.sh a10 <seed>`).
- **Dev rule.** A8's, unchanged: two-seed means, paired drive-level bootstrap (24 dev drives,
  1000 resamples, `compare_arms.py --min-gain mAP=0 Pedestrian=1.5 --max-drop Car=1.0
  Pedestrian=1.0 Cyclist=1.0 --no-map-interval`). Adopt B if all hold:
  1. Pedestrian B − A ≥ +1.5 AP, with its 95% interval above zero;
  2. mAP B − A ≥ 0;
  3. no class below A by more than 1.0 AP;
  4. robustness: at 50% point dropout (camera on), B loses less than 8% of its mAP; with the
     camera off (paint zero, `evaluate.py --no-paint`), every class is within 1.0 AP of A.
- **If adopted:** A8's plan, with one paint channel:
  - the final model `F2-pp-paintped-train-s0` (train cross-fitted by the train-fold cameras, val
    painted by v1.2.0's camera);
  - the head retrained on it, every class passed through; pedestrians' tracker input re-chosen;
  - val scored once, under A8's shipping rule (val mAP ≥ 63.31; camera off, every class within
    1.0 of v1.2's LiDAR-only; < 8% lost at 50% point dropout);
  - at run time the TensorRT pillar plugin reads five floats per point.
- **If not adopted:** recorded here and in ADR-001; nothing ships. The owner may then consider a
  stronger LiDAR model (a spec change, the owner's decision).
- **Limitations, stated now:**
  - The two changes are tested together. If B fails, the result cannot say which change hurt.
  - The LiDAR seeds are fresh, but the dev drives are the ones that suggested the variant. Val is
    the real confirmation.
  - A8's limitations still hold: box paint covers the background inside a box; the camera that
    paints dev saw twice the frames of the fold cameras; and with 24 drives, an effect needs
    about 3 AP for its interval to clear zero.

- **Outcome (2026-12-17): not adopted.** Rules 2 and 3 and the 50% dropout check hold. Rule 1
  and the camera-off check fail. Nothing ships.
  - The rule (`outputs/eval/compare_A10-pp-paintped-core.json`; Moderate 3D AP R40, two-seed means,
    740 dev frames, 24 drives):

    | | P3 | Painted (pedestrian) | Painted − P3 | 95% interval | Most a class may drop |
    |---|---|---|---|---|---|
    | Car | 73.17 | 73.07 | −0.10 | [−1.52, +0.88] | 1.0 |
    | Pedestrian | 56.22 | 56.86 | +0.63 | [−1.33, +2.30] | 1.0 |
    | Cyclist | 74.06 | 75.64 | +1.58 | [+0.15, +2.37] | 1.0 |
    | mAP | 67.82 | 68.52 | +0.70 | [−0.17, +1.25] | — |

    1. Pedestrian +0.63 < +1.5, and its interval includes zero: fails.
    2. mAP +0.70 ≥ 0: holds.
    3. No class more than 1.0 below P3 (Car −0.10): holds.
    4. 50% point dropout costs 7% and 6% of mAP (< 8%): holds. Camera off
       (`compare_A10-pp-paintped-core_camoff.json`, painted model with the paint zeroed − P3): Car
       −0.01 [−1.42, +0.97], Pedestrian −4.37 [−5.49, −2.85], Cyclist +1.79 [+0.44, +2.60], mAP
       −0.86 [−1.57, −0.28]. Pedestrians are more than 1.0 below P3: fails.
  - Per seed (Car / Pedestrian / Cyclist / mAP):

    | Seed | P3 | Painted | Painted, camera off | Painted, 50% of points dropped |
    |---|---|---|---|---|
    | 2 | 73.06 / 57.88 / 76.31 / 69.08 | 72.55 / 56.55 / 76.93 / 68.68 | 72.56 / 52.32 / 76.81 / 67.23 | 67.49 / 53.84 / 70.33 / 63.89 (−7%) |
    | 3 | 73.27 / 54.57 / 71.81 / 66.55 | 73.59 / 57.16 / 74.35 / 68.37 | 73.76 / 51.39 / 74.90 / 66.68 | 66.32 / 53.69 / 72.47 / 64.16 (−6%) |

  - **Reading.**
    - The cyclist loss is gone. Without a cyclist channel, cyclists are 1.58 above P3 (A8: 5.38
      below). Both changes were made together, so this cannot say which one did it.
    - The pedestrian gain mostly went with it: +0.63, −1.33 in seed 2 and +2.59 in seed 3. A8's
      +3.24 was on seeds 0 and 1. P3 alone ranges from 50.46 to 57.88 pedestrian AP over the four
      seeds, so two seeds cannot separate a gain of a point or two from the seed.
    - The model still leans on the paint. With the paint zeroed, pedestrians fall 4.37 below P3
      (A8: 7.06), although half the training frames had none. A camera outage would still cost
      pedestrians more than today's LiDAR-only model.
    - Box painting has now had two tries under the same rule. Neither gives a pedestrian gain that
      survives the camera-off check.
  - **Next (the owner's decision).** As written above, nothing ships. The remaining pedestrian
    option in the roadmap is a stronger LiDAR model, which changes the spec (it names
    PointPillars).

## N1 — the first nuScenes model (written 2026-12-17, before any full run)
- **What.** ADR-013's model exactly as configured (`configs/nuscenes_pointpillars.yaml`, commit
  edb8d5c): PointPillars on ten sweeps with a velocity output, the 10 detection classes, no GT
  sampling, no CBGS, one head, 24 epochs.
- **Done before writing this, not a result.** A 300-step timing run on train_core: 0.45–0.52 s per
  step on an RTX A5000 at batch 4 (about 50 minutes an epoch), 12.5 GiB peak GPU memory, 36 ms per
  keyframe at inference. Validation with nuScenes' metrics ran on 200 dev keyframes.
- **Runs.** Seed 0 for both:
  1. `N1-pp-nus-core-s0`: train_core (630 scenes), validated on dev (70 scenes) every 8 epochs.
  2. `N1-pp-nus-train-s0`: train (700 scenes), the final model. Its in-training validation runs on
     dev, which it trains on (a progress signal only).

  The two may train at the same time, to save calendar time, but run 2's val score is only taken
  if run 1 passes the dev gate.
- **Dev gate** (run 1 at epoch 24, `last_eval.json`). It checks that the pipeline works before val
  is used, and does not compare models:
  - dev NDS ≥ 44 and dev mAP ≥ 28, about five points below the single-head reference on val;
  - every class AP above 0.

  If the gate fails, the problem is found on dev, val stays untouched, and any fix gets its own
  pre-registration.
- **Val, once** (run 2; `evaluate.py --final --reason`, logged in the val ledger): the parity rule
  is val mAP ≥ 34.33 and NDS ≥ 49.1 (mmdetection3d's single-head PointPillars, ADR-013). Reported
  in full either way:
  - AP per class and the five TP errors;
  - night and rain AP;
  - the same detections scored by the official devkit (`scripts/nuscenes_devkit_check.py` checks
    the metric itself beforehand on synthetic detections).
- **If parity:** a v2.0.0 candidate (`perceptnet-nuscenes`). The owner is asked before any release.
- **If not:** recorded here and in ADR-013. The next steps (GT sampling, CBGS, a multi-head) are
  each pre-registered on dev.
- **Limitations, stated now:**
  - One seed.
  - The reference trained with batch 32 on 8 GPUs; ours is batch 4 on one.
  - The model-zoo tables do not state their split. The nuScenes paper's table is on val, and the
    repositories evaluate on val by default.
  - The scratch purge (ADR-013) may force a re-download partway through.
- **Dev gate (2026-12-17): passes.** `N1-pp-nus-core-s0` at epoch 24 (`last_eval.json`, 70 dev
  scenes): NDS 52.15 (≥ 44), mAP 39.33 (≥ 28), every class AP above 0.
  - AP per class: car 80.19, pedestrian 68.69, bus 54.13, truck 45.74, trailer 35.98,
    motorcycle 32.59, barrier 31.27, traffic cone 25.26, construction vehicle 19.37, bicycle 0.10.
  - TP errors: mATE 0.41 m, mASE 0.26, mAOE 0.55 rad, mAVE 0.33 m/s, mAAE 0.20.
  - Night: NDS 48.96, mAP 39.59 (326 keyframes). Rain: mAP 30.68 (567 keyframes).
  - Bicycle clears "above 0" by 0.10 AP on 752 objects: it passes as written, but bicycles are
    barely detected. One head without class balancing (no CBGS, no GT sampling) is the likely cause;
    the nuScenes paper's PointPillars is also near zero on bicycles (1.1 AP, test set, its Table 7). A fix belongs to the next
    model's pre-registration.
  - `N1-pp-nus-train-s0` (finished, epoch 24) is therefore scored once on val
    (`cluster/explorer/nuscenes_final_eval.sbatch`).
- **Val, once (2026-12-18): parity passes.** `N1-pp-nus-train-s0`, 6,019 keyframes of the 150 val
  scenes (`outputs/eval/N1-pp-nus-train-s0_nuscenes_val.json`; logged in the val ledger): **mAP
  39.05 (≥ 34.33), NDS 52.86 (≥ 49.1)**. The official devkit scores the same detections
  identically (every AP and TP error within 0.001).

  | Class | AP | ATE | ASE | AOE | AVE | AAE |
  |---|---|---|---|---|---|---|
  | car | 80.37 | 0.190 | 0.151 | 0.127 | 0.283 | 0.214 |
  | pedestrian | 67.58 | 0.155 | 0.278 | 0.461 | 0.303 | 0.088 |
  | bus | 58.03 | 0.407 | 0.181 | 0.129 | 0.445 | 0.214 |
  | truck | 45.39 | 0.373 | 0.193 | 0.143 | 0.284 | 0.271 |
  | barrier | 38.76 | 0.554 | 0.295 | 0.061 | – | – |
  | trailer | 29.68 | 0.612 | 0.219 | 0.683 | 0.234 | 0.192 |
  | motorcycle | 29.18 | 0.265 | 0.246 | 0.593 | 0.779 | 0.147 |
  | traffic cone | 28.97 | 0.234 | 0.365 | – | – | – |
  | construction vehicle | 11.44 | 0.849 | 0.480 | 1.126 | 0.134 | 0.304 |
  | bicycle | 1.09 | 0.327 | 0.264 | 0.847 | 0.383 | 0.040 |

  - Means: mATE 0.397 m, mASE 0.267, mAOE 0.463 rad, mAVE 0.356 m/s, mAAE 0.184.
  - Night (602 keyframes): mAP 37.45, NDS 50.88. Rain (1,088 keyframes): mAP 36.63, NDS 51.96.
  - Bicycles stay near zero (1.09), as on dev and as in the nuScenes paper's PointPillars.
  - Per the plan, this makes a v2.0.0 candidate (`perceptnet-nuscenes`); the owner is asked
    before any release. Next steps (class-balanced sampling, GT sampling, a multi-head) are each
    pre-registered on dev.
