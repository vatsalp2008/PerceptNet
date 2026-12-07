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

The report also counts each source's errors (misses, false positives, ID switches) per sequence
at its pooled score threshold. Sequences without the class have no MOTA of their own, so the
held-out check cannot see their false positives; the counts can.

``held_out_pooled`` is a diagnostic, not part of the rule (added after A4b's run, see
experiments/hypotheses.md): with each sequence held out in turn, each source's track-score
threshold is chosen on the other sequences by pooled MOTA, and the held-out sequence's errors at
that threshold are summed over the folds; ``mota_pick`` does the same for the source picked on the
other sequences. Unlike the rule's check, it weighs sequences by their objects and keeps one
threshold for all of them, as the pooled MOTA does.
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
from perceptnet.evaluation.kitti_mot import errors_per_sequence, eval_kitti_mot  # noqa: E402
from perceptnet.tracking.tracker import load_tracking_profile  # noqa: E402
from tune_tracker import CLASSES, TOLERANCE, finite_mean, load_track_module, run_tracks  # noqa: E402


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


def score(gts, trk, cls: str) -> dict:
    """Pooled MOTA, MOTA per sequence, and the errors per sequence at the pooled threshold."""
    pooled = eval_kitti_mot(gts, trk, cls.lower())
    return {"mota": pooled["MOTA"],
            "per_seq": [eval_kitti_mot([g], [t], cls.lower())["MOTA"] for g, t in zip(gts, trk)],
            "errors": errors_per_sequence(gts, trk, cls, pooled["best_threshold"])}


def held_out_pooled(tracks: dict, gts: list, cls: str, base: str) -> dict:
    """Diagnostic (see the module docstring), MOTA over the held-out sequences: of each source with
    its threshold chosen without the held-out sequence (``mota``), and of the source picked
    without it (``mota_pick``)."""
    n = len(gts)
    if n < 2:
        return {}
    errors, num_gt, picks = {name: 0 for name in tracks}, 0, []
    pick_errors = 0
    for k in range(n):
        rest = [j for j in range(n) if j != k]
        fits = {name: eval_kitti_mot([gts[j] for j in rest], [trk[j] for j in rest], cls.lower())
                for name, trk in tracks.items()}
        pick = max(fits, key=lambda name: fits[name]["MOTA"])
        picks.append(pick)
        for name in tracks:
            e = errors_per_sequence([gts[k]], [tracks[name][k]], cls, fits[name]["best_threshold"])[0]
            errors[name] += e["FN"] + e["FP"] + e["IDS"]
            if name == pick:
                pick_errors += e["FN"] + e["FP"] + e["IDS"]
        num_gt += e["num_gt"]
    if not num_gt:
        return {}
    mota = {name: 1 - err / num_gt for name, err in errors.items()}
    return {"picks": picks, "mota_pick": 1 - pick_errors / num_gt, "mota_base": mota[base], "mota": mota}


def split_errors(errors: list) -> tuple:
    """Misses + false positives + ID switches in the sequences with the class, and in those without."""
    total = [e["FN"] + e["FP"] + e["IDS"] for e in errors]
    return (sum(t for t, e in zip(total, errors) if e["num_gt"]),
            sum(t for t, e in zip(total, errors) if not e["num_gt"]))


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
        tracks = {name: run_tracks(track, seqs, detectors[name], cls, cfg) for name in sources}
        rows = {name: score(gts, trk, cls) for name, trk in tracks.items()}
        verdict = compare(rows, base, len(seqs))
        diagnostic = held_out_pooled(tracks, gts, cls, base)
        report["classes"][cls] = {"sources": rows, **verdict, "held_out_pooled": diagnostic}
        table = ", ".join(f"{n} {100 * r['mota']:.2f}" for n, r in rows.items())
        print(f"{cls}: {table}; held out: best {100 * verdict['held_out_best']:.2f}, "
              f"{base} {100 * verdict['held_out_base']:.2f} -> {verdict['chosen']}", flush=True)
        errs = ", ".join("{} {} / {}".format(n, *split_errors(r["errors"])) for n, r in rows.items())
        print(f"  errors in sequences with / without the class: {errs}", flush=True)
        if diagnostic:
            each = ", ".join(f"{n} {100 * m:.2f}" for n, m in diagnostic["mota"].items())
            print(f"  held out, pooled (diagnostic): {each}; picked {100 * diagnostic['mota_pick']:.2f} "
                  f"({' '.join(diagnostic['picks'])})", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
