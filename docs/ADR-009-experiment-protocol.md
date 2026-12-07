# ADR-009: Experiment protocol — choose on a held-out dev split, report on val once

**Status:** Accepted (December 2026)

## Context
Every result so far was chosen and reported on KITTI's val split: training-time validation
picked nothing automatically, but each recipe change (point dropout, gradient accumulation,
class weights, INT8 calibration) was kept or dropped by looking at val AP, and the camera
branch's `best.pt` is the epoch Ultralytics scored best on val. With the next round of work —
a recipe-parity bundle, a second detector, per-class fusion policies, tracker tuning — dozens
of choices would be made the same way, and val would stop measuring generalization. Two
further problems: resumed cluster jobs replayed the first epochs' augmentation exactly
(every segment reseeded with the same seed and checkpoints held no random state), and single
runs cannot separate a 1-point change from seed noise.

## Decision
- **Splits.** `dev` is ~20% of the train split, made of *whole drives* (KITTI's object frames
  are a random permutation of raw-drive frames, so neighbouring frames of a drive are
  near-duplicates). `scripts/make_dev_split.py` picks them from the devkit's drive mapping,
  balancing the share of frames and of each class's objects (weighted towards Pedestrian and
  Cyclist), with every recording date represented and enough Moderate pedestrians and cyclists;
  `dev_provenance.json` records the inputs' hashes, the seed and the result. `train_core` is the
  rest. The drives behind the ten KITTI tracking sequences used for tracker tuning are preferred
  for dev (`scripts/tracking_overlap.py` matches tracking scans to object frames by content).
- **What uses which data.** Everything learned or fitted while choosing — LiDAR model, GT
  database, camera fine-tune, fusion head, fusion policy, tracker noise — trains on `train_core`
  and is compared on `dev`. The tracker is tuned on the ten tracking sequences outside AB3DMOT's
  validation set. Final models are retrained on the full train split with the chosen settings.
- **Val is touched once per final model**, through a logged evaluation job
  (`experiments/val_ledger.csv`), plus explicitly logged diagnostics (e.g. a reference-model
  parity run). Comparisons that check outputs for *equality* (plugin parity, refactors that must
  not change results, a release's assets reproducing its published numbers) may run on val:
  they select nothing. The B2 diagnostic trained on the full train split with `val_split: val`,
  so its periodic training-time evaluations scored val too; those curves were for watching the
  run, never for choosing an epoch or a setting. Final models validate on dev while they train
  instead: dev is part of their training data, so the curve only shows progress, and val is
  scored once, by the logged evaluation job (`cluster/explorer/final_eval.sbatch`). Their
  `config.yaml` names dev as `val_split`, so that job passes `--split val` explicitly. The last
  epoch is always taken.
- **The tracker's val** is AB3DMOT's 11 validation sequences. `scripts/track.py` asks for
  `--final --reason` before scoring them and logs the use, as `evaluate.py` and `robustness.py`
  do for val frames; tuning uses the other ten (`--seqs tune`).
- **Checkpoints.** Always the last epoch. No best-epoch selection anywhere, the camera
  included (`last.pt`, not Ultralytics' `best.pt`).
- **Seeds and decisions.** Two seeds per arm (0 and 1), a third only when a decision is
  ambiguous and matters; final models use seed 0, fixed in advance. A change that adds
  complexity is adopted only if its two-seed dev mean beats the baseline by at least Car 0.5 /
  Pedestrian 1.0 / Cyclist 1.5 / mAP 0.5 (Moderate 3D AP R40) and a paired drive-level
  bootstrap interval of the difference excludes zero; corrections that copy a reference
  implementation stay unless they cost more than those thresholds. Hypotheses and decision
  rules are written down (`experiments/hypotheses.md`) before the runs start.
- **The comparison in practice.** Steps:
  1. `cluster/explorer/dev_eval.sbatch` scores each finished run on dev with its own
     `config.yaml` and keeps every frame's detections (`evaluate.py --save-annos`).
  2. `scripts/compare_arms.py` draws dev's drives with replacement (1,000 draws) and computes both
     arms' AP on the same draws, each arm averaged over its seeds
     (`perceptnet/evaluation/bootstrap.py`).
  3. Each run is matched once per frame at the official score thresholds of the whole split, and
     a draw sums those counts. On the full split this reproduces the official AP exactly.
  4. The script prints every class and mAP with its 95% interval, then applies the rule.
- **Reproducible randomness.** Every random decision for a training sample — augmentation,
  pasted objects, point and camera dropout, box jitter, frame order — comes from a generator
  seeded by `(seed, epoch, frame, stream)` (`perceptnet.utils.sample_rng`,
  `perceptnet.data.kitti_dataset.EpochSampler`). The data a run sees no longer depends on the
  number of workers or on how often it was stopped and resumed. Checkpoints and `run.json`
  record the code version, seed, config hash and split hashes (`perceptnet.training.run_manifest`).
  `cudnn.benchmark` stays on, so runs are reproducible statistically, not bit for bit; seed
  variance is measured instead.
- **Run names** follow `<phase>-<model>-<recipe>-<split>-s<seed>` (e.g. `B1-pp-p0-core-s0`);
  `experiments/registry.csv` lists every run with its dev results.

## Consequences
- **+** Val numbers in the README stay an honest estimate after many decisions.
- **+** A resumed run is the same run; two seeds put a size on the noise before a decision.
- **−** About 20% less training data while choosing, and every choice costs two runs.
- **−** A dev split of ~740 frames holds only ~150 cyclists: Cyclist differences under ~1.5 AP
  cannot be resolved, and the protocol says so instead of pretending.
