#!/usr/bin/env python
"""Which detections each class's tracker should take (plan A4b): MOTA on the tuning sequences.

    python scripts/compare_tracker_inputs.py --root data/kitti_tracking \\
        --sources policy=<cache> lidar=<cache> geometric=<cache> [--profile tuned]

Each source is a detection cache of ``scripts/track.py --seqs tune --det-cache`` on the same
sequences; the first source is today's input. For each class every source is tracked with the
profile's settings for that class. A source replaces today's if its MOTA on the tuning sequences
is at least 0.5 higher and it still wins when each sequence is held out in turn: the best source
on the other sequences, scored on the held-out one, against today's on it (the check
``scripts/tune_tracker.py`` applies to tracker settings). Val is not used (ADR-009).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from perceptnet.data.kitti_tracking import TUNING_SEQS, KittiTrackingSequence  # noqa: E402
from perceptnet.tracking.tracker import load_tracking_profile  # noqa: E402
from tune_tracker import CLASSES, TOLERANCE, finite_mean, load_track_module, mota  # noqa: E402


def compare(rows: dict, base: str, n_seqs: int) -> dict:
    """``rows``: ``{source: {"mota": pooled, "per_seq": [...]}}``. The chosen source, and the
    held-out check's means for it and for ``base``."""
    best = max(rows, key=lambda n: rows[n]["mota"])
    loso_pick, loso_base = [], []
    for k in range(n_seqs if n_seqs > 1 else 0):      # one sequence: nothing to hold out, nothing changes
        if not np.isfinite(rows[base]["per_seq"][k]):
            continue                                   # no object of this class in the held-out sequence
        pick = max(rows, key=lambda n: finite_mean(v for j, v in enumerate(rows[n]["per_seq"]) if j != k))
        loso_pick.append(rows[pick]["per_seq"][k])
        loso_base.append(rows[base]["per_seq"][k])
    held_pick, held_base = finite_mean(loso_pick), finite_mean(loso_base)
    adopt = (best != base and rows[best]["mota"] >= rows[base]["mota"] + TOLERANCE / 100
             and held_pick > held_base)
    return {"best": best, "chosen": best if adopt else base, "held_out_best": held_pick, "held_out_base": held_base}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=str(REPO / "data" / "kitti_tracking"))
    p.add_argument("--sources", nargs="+", required=True, metavar="NAME=CACHE",
                   help="detection caches of scripts/track.py; the first is today's input")
    p.add_argument("--seqs", nargs="+", default=list(TUNING_SEQS))
    p.add_argument("--classes", nargs="+", default=list(CLASSES))
    p.add_argument("--profile", default="tuned")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--out", default=str(REPO / "outputs" / "tracking" / "tracker_inputs.json"))
    args = p.parse_args(argv)
    track = load_track_module()
    seqs = [KittiTrackingSequence(args.root, s) for s in args.seqs]
    gts = [[s.annotations(f) for f in s.frames] for s in seqs]
    sources = dict(item.split("=", 1) for item in args.sources)
    base = next(iter(sources))
    detectors = {name: [track.cached_detections(Path(cache) / f"{s.seq}.npz", s, None, args.classes) for s in seqs]
                 for name, cache in sources.items()}
    profile = load_tracking_profile(args.tracking_config, args.profile, args.classes)
    report = {"sequences": [s.seq for s in seqs], "profile": args.profile, "today": base,
              "rule": f"replace today's input if MOTA is {TOLERANCE} higher and the held-out check agrees",
              "classes": {}}
    for cls in args.classes:
        cfg = profile[cls].to_dict()
        rows = {}
        for name in sources:
            m = mota(track, seqs, detectors[name], gts, cls, cfg)
            rows[name] = {"mota": m[-1], "per_seq": m[:-1]}
        verdict = compare(rows, base, len(seqs))
        report["classes"][cls] = {"sources": rows, **verdict}
        table = ", ".join(f"{n} {100 * r['mota']:.2f}" for n, r in rows.items())
        print(f"{cls}: {table}; held out: best {100 * verdict['held_out_best']:.2f}, "
              f"{base} {100 * verdict['held_out_base']:.2f} -> {verdict['chosen']}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
