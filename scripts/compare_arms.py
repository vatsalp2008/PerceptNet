#!/usr/bin/env python
"""Compare two experiment arms on dev with ADR-009's decision rule.

    python scripts/compare_arms.py --a p0_s0.pkl p0_s1.pkl --b p1_s0.pkl p1_s1.pkl \\
        --mapping /path/to/kitti_devkit/devkit/mapping [--min-gain mAP=1.0]

Inputs are ``scripts/evaluate.py --save-annos`` files, one per run (seed), all on the same dev
frames. For every class and for their mean, the script reports:

* each arm's Moderate 3D AP R40 (the mean over its seeds);
* the difference B - A;
* a 95% interval from a paired bootstrap over drives (perceptnet/evaluation/bootstrap.py), with
  the drives taken from the devkit's mapping.

The rule: B is adopted when its mAP gain is at least the minimum (default ADR-009's 0.5; B1
asks for 1.0), the interval of the mAP difference excludes zero, and no class falls by more
than its threshold (Car 0.5, Pedestrian 1.0, Cyclist 1.5). A class named in ``--min-gain``
(e.g. ``Pedestrian=1.0``, A7's rule) must also gain at least that much, with the interval of its
difference above zero.

``--max-drop`` replaces a class's threshold (A8: 1.0 for every class), and ``--no-map-interval`` drops
the condition on the mAP difference's interval, for rules that only ask the mean not to fall (A8:
mAP gain >= 0).

``--modality-a`` / ``--modality-b`` compare two modalities, e.g. LiDAR-only against fusion of the
same runs (``--a`` and ``--b`` then name the same files): how firm a fusion gain is.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.drive_split import load_frame_drives  # noqa: E402
from perceptnet.data.kitti_dataset import frame_number  # noqa: E402
from perceptnet.evaluation.bootstrap import frame_statistics, paired_bootstrap_classes  # noqa: E402

THRESHOLDS = {"Car": 0.5, "Pedestrian": 1.0, "Cyclist": 1.5, "mAP": 0.5}


def load(paths, modality):
    runs = []
    for p in paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        runs.append((d["frame_ids"], d["classes"], d["modalities"][modality]))
    return runs


def decide(res: dict, classes, gain: dict, thresholds: dict = None, map_interval: bool = True) -> tuple:
    """ADR-009's rule on :func:`paired_bootstrap_classes` results: whether B is adopted, and each
    condition with its outcome. ``gain`` maps ``mAP`` and any class to its minimum gain; a named
    class also needs the interval of its difference above zero. ``thresholds``: how far each class
    may fall (default ADR-009's); ``map_interval``: also require the mAP difference's interval
    above zero."""
    thresholds = THRESHOLDS if thresholds is None else thresholds
    unknown = set(gain) - set(classes) - {"mAP"}
    if unknown:
        raise SystemExit(f"--min-gain names {sorted(unknown)}, not one of {list(classes)} or mAP")
    m = res["mAP"]
    checks = {f"mAP gain >= {gain['mAP']} ({m['diff']:+.2f})": m["diff"] >= gain["mAP"]}
    if map_interval:
        checks[f"interval above zero ({m['ci_low']:+.2f})"] = m["ci_low"] > 0
    for c in (c for c in classes if c in gain):
        r = res[c]
        checks[f"{c} gain >= {gain[c]} ({r['diff']:+.2f}), its interval above zero ({r['ci_low']:+.2f})"] = (
            r["diff"] >= gain[c] and r["ci_low"] > 0)
    checks["no class worse than its threshold"] = all(res[c]["diff"] >= -thresholds.get(c, 0.5) for c in classes)
    return all(checks.values()), checks


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a", nargs="+", required=True, help="baseline arm: one --save-annos file per seed")
    p.add_argument("--b", nargs="+", required=True, help="candidate arm")
    p.add_argument("--mapping", required=True, help="KITTI devkit mapping dir (train_mapping.txt, train_rand.txt)")
    p.add_argument("--modality", default="lidar_only")
    p.add_argument("--modality-a", default=None, help="arm A's modality (default --modality)")
    p.add_argument("--modality-b", default=None, help="arm B's modality (default --modality)")
    p.add_argument("--min-gain", nargs="*", default=[], metavar="CLASS=AP", help="e.g. mAP=1.0 (B1's rule)")
    p.add_argument("--max-drop", nargs="*", default=[], metavar="CLASS=AP",
                   help="how far a class may fall, replacing ADR-009's threshold (A8: Car=1.0 Pedestrian=1.0 "
                        "Cyclist=1.0)")
    p.add_argument("--no-map-interval", action="store_true",
                   help="do not require the mAP difference's interval above zero (A8: only mAP gain >= 0)")
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    a, b = load(args.a, args.modality_a or args.modality), load(args.b, args.modality_b or args.modality)
    frames, classes = a[0][0], tuple(a[0][1])
    if any(r[0] != frames for r in a + b):
        raise SystemExit("all runs must be evaluated on the same frames, in the same order")
    drives = load_frame_drives(args.mapping)
    groups = [drives[frame_number(f)] for f in frames]
    gt = a[0][2]["gt"]

    def stats(runs):
        return {c: [frame_statistics(gt, r[2]["dt"], c) for r in runs] for c in classes}

    res = paired_bootstrap_classes(stats(a), stats(b), groups, n=args.resamples)
    gain = {**{"mAP": THRESHOLDS["mAP"]}, **{k: float(v) for k, v in (s.split("=", 1) for s in args.min_gain)}}
    max_drop = {k: float(v) for k, v in (s.split("=", 1) for s in args.max_drop)}
    thresholds = {**THRESHOLDS, **max_drop}
    unknown = set(max_drop) - set(classes)
    if unknown:
        raise SystemExit(f"--max-drop names {sorted(unknown)}, not one of {list(classes)}")
    print(f"{len(frames)} frames, {len(set(groups))} drives, {args.resamples} paired resamples; "
          f"A: {len(a)} run(s), B: {len(b)} run(s)\n")
    print("| | A | B | B - A | 95% interval | threshold |")
    print("|---|---|---|---|---|---|")
    for c, r in res.items():
        print(f"| {c} | {r['ap_a']:.2f} | {r['ap_b']:.2f} | {r['diff']:+.2f} | [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
              f"| {thresholds.get(c, 0.5)} |")
    adopt, checks = decide(res, classes, gain, thresholds, map_interval=not args.no_map_interval)
    print("\nrule: " + ", ".join(f"{k} ({v})" for k, v in checks.items()) + f" -> {'ADOPT B' if adopt else 'keep A'}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"a": [Path(x).name for x in args.a], "b": [Path(x).name for x in args.b],
                                              "modality_a": args.modality_a or args.modality,
                                              "modality_b": args.modality_b or args.modality,
                                              "frames": len(frames), "drives": len(set(groups)), "results": res,
                                              "rule": {"min_gain": gain, "thresholds": thresholds,
                                                       "map_interval": not args.no_map_interval, "checks": checks},
                                              "adopt": adopt},
                                             indent=2) + "\n")


if __name__ == "__main__":
    main()
