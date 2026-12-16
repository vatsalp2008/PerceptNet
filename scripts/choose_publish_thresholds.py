#!/usr/bin/env python
"""Per-class publish rules for the live node, chosen on the tuning sequences (plan A4c).

    python scripts/choose_publish_thresholds.py --root data/kitti_tracking \\
        --sources Car=<cache> Pedestrian=<cache> Cyclist=<cache> [--profile tuned]

AB3DMOT's MOTA keeps a track only if its mean score reaches a threshold, picked afterwards on the
whole evaluated set (``perceptnet/evaluation/kitti_mot.py``). A live node decides in every frame
from the frames so far (:class:`perceptnet.tracking.publish.TrackPublisher`). For each class this
script tracks the class's detections on the ten tuning sequences (never val, ADR-009) with the
profile's settings, the cache matching what its tracker is fed (``tracker_input``), and reports:

* where the errors are (FN / FP / ID switches): every reported track, AB3DMOT's protocol, and
  live publishing;
* **today's rule**, a threshold on the mean so far, and **the extended family** (hysteresis:
  start at ``start``, stop below ``keep``; and a minimum number of hits), each scored with every
  sequence held out in turn (the best setting on the other nine scores the held-out one). A4c's
  rule (``experiments/hypotheses.md``): the family replaces today's rule for a class if its
  held-out MOTA is at least ``--min-gain`` points higher; the shipped setting is then the best on
  all ten sequences;
* a **fixed-lag curve**, a diagnostic that chooses nothing: frame t - d published using the mean
  up to frame t, the threshold re-swept per lag. It shows how much of the gap to AB3DMOT's
  protocol only hindsight closes; a lag delays every published track by d scans.

The YAML for the profile's ``publish`` map in configs/tracking.yaml is printed, the report goes to
``--out``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from perceptnet.data.kitti_tracking import TUNING_SEQS, KittiTrackingSequence  # noqa: E402
from perceptnet.evaluation.kitti_mot import (errors_per_sequence, errors_with_rows, eval_kitti_mot,  # noqa: E402
                                             prepare_sequences)
from perceptnet.tracking.publish import TrackPublisher  # noqa: E402
from perceptnet.tracking.tracker import load_tracking_profile  # noqa: E402
from tune_tracker import CLASSES, load_track_module, run_tracks  # noqa: E402

GRID = tuple(round(x, 3) for x in np.arange(0.05, 0.951, 0.05))
KEEP_STEPS = (0.0, 0.1, 0.2, 0.3)         # keep = start - step, then keep = 0 (a published track stays)
MIN_HITS = (1, 2, 3)
LAGS = (0, 1, 2, 3, 5, 10)


def rule_grid() -> list:
    """A4c's settings ``{start, keep, min_hits}``, simplest first: today's rule (``keep = start``,
    ``min_hits = 1``) leads, so ties go to it."""
    out, seen = [], set()
    for h in MIN_HITS:
        for step in KEEP_STEPS + (None,):
            for start in GRID:
                keep = 0.0 if step is None else round(max(start - step, 0.0), 3)
                if (start, keep, h) not in seen:
                    seen.add((start, keep, h))
                    out.append({"start": start, "keep": keep, "min_hits": h})
    return out


def is_plain(rule: dict) -> bool:
    return rule["keep"] == rule["start"] and rule["min_hits"] == 1


def publish_masks(trk_seqs: list, spec, rule: str = "mean") -> list:
    """Per sequence and frame, which tracker rows a live node publishes: a fresh
    :class:`TrackPublisher` per sequence with ``spec`` (a threshold or ``{start, keep, min_hits}``)."""
    out = []
    for frames in trk_seqs:
        pub = TrackPublisher({0: spec}, rule=rule)
        seq_masks = []
        for fr in frames:
            hits = fr.get("hits")
            rows = [SimpleNamespace(id=int(i), label=0, score=float(s), k=k,
                                    **({"hits": int(hits[k])} if hits is not None else {}))
                    for k, (i, s) in enumerate(zip(fr["ids"], fr["scores"]))]
            mask = np.zeros(len(rows), dtype=bool)
            mask[[r.k for r in pub(rows)]] = True
            seq_masks.append(mask)
        out.append(seq_masks)
    return out


def lag_masks(trk_seqs: list, threshold: float, lag: int) -> list:
    """Per sequence and frame, the rows published ``lag`` frames late: a row of frame t is kept if
    its track's mean score over its reports up to frame t + lag reaches ``threshold``."""
    out = []
    for frames in trk_seqs:
        reports: dict = {}
        for f, fr in enumerate(frames):
            for i, s in zip(fr["ids"], fr["scores"]):
                reports.setdefault(int(i), ([], []))
                reports[int(i)][0].append(f)
                reports[int(i)][1].append(float(s))
        cum = {i: (np.asarray(fs), np.cumsum(ss)) for i, (fs, ss) in reports.items()}
        seq_masks = []
        for f, fr in enumerate(frames):
            mask = np.zeros(len(fr["ids"]), dtype=bool)
            for k, i in enumerate(fr["ids"]):
                fs, cs = cum[int(i)]
                n = int(np.searchsorted(fs, f + lag, side="right"))
                mask[k] = cs[n - 1] / n >= threshold
            seq_masks.append(mask)
        out.append(seq_masks)
    return out


def apply_masks(trk_seqs: list, masks: list) -> list:
    """The tracker output with only the masked rows (row-aligned keys sliced, others kept)."""
    return [[{key: (np.asarray(v)[m] if len(np.asarray(v)) == len(m) else v) for key, v in fr.items()}
             for fr, m in zip(frames, seq_masks)] for frames, seq_masks in zip(trk_seqs, masks)]


def publish_frames(trk_seqs: list, threshold, rule: str = "mean") -> list:
    """The tracker output a live node would publish (:func:`publish_masks` applied)."""
    return apply_masks(trk_seqs, publish_masks(trk_seqs, threshold, rule))


def mota_as_published(gts: list, trk_seqs: list, cls: str) -> float:
    """MOTA of exactly the given tracks, no threshold on top (``errors_per_sequence`` at -inf)."""
    return pooled(errors_per_sequence(gts, trk_seqs, cls, -np.inf))


def pooled(errs: list) -> float:
    gt = sum(e["num_gt"] for e in errs)
    return 1.0 - sum(e["FN"] + e["FP"] + e["IDS"] for e in errs) / gt if gt else float("nan")


def totals(errs: list) -> dict:
    return {k: int(sum(e[k] for e in errs)) for k in ("num_gt", "FN", "FP", "IDS")}


def held_out(per_seq_errors: list, num_gt: np.ndarray, candidates: list) -> dict:
    """MOTA over held-out sequences: for each sequence, the candidate setting with the fewest errors
    on the others (the first on ties) scores it. ``per_seq_errors[s]`` holds setting s's errors
    (FN + FP + IDS) per sequence."""
    E = np.asarray(per_seq_errors, dtype=np.int64)
    total, picks = 0, []
    for k in range(E.shape[1]):
        rest = np.ones(E.shape[1], dtype=bool)
        rest[k] = False
        best = min(candidates, key=lambda s: (E[s, rest].sum(), candidates.index(s)))
        picks.append(best)
        total += int(E[best, k])
    return {"mota": 1.0 - total / num_gt.sum() if num_gt.sum() else float("nan"), "picks": picks}


def choose_class(gts: list, trk: list, cls: str, min_gain: float, lags=LAGS) -> dict:
    """A4c for one class: the report described in the module docstring."""
    c = cls.lower()
    prepared = prepare_sequences(gts, trk, c)
    post = eval_kitti_mot(gts, trk, c)
    everything = errors_with_rows(prepared, [[np.ones(len(fr["ids"]), dtype=bool) for fr in frames]
                                             for frames in trk])
    grid = rule_grid()
    errs = [errors_with_rows(prepared, publish_masks(trk, r)) for r in grid]
    E = [[e["FN"] + e["FP"] + e["IDS"] for e in es] for es in errs]
    num_gt = np.array([e["num_gt"] for e in everything])
    plain = [s for s, r in enumerate(grid) if is_plain(r)]
    all_settings = list(range(len(grid)))
    best_plain = min(plain, key=lambda s: (sum(E[s]), plain.index(s)))
    best_all = min(all_settings, key=lambda s: (sum(E[s]), s))
    ho_plain, ho_all = held_out(E, num_gt, plain), held_out(E, num_gt, all_settings)
    adopt = ho_all["mota"] >= ho_plain["mota"] + min_gain / 100
    chosen = best_all if adopt else best_plain
    curve = {}
    for lag in lags:
        scores = {t: pooled(errors_with_rows(prepared, lag_masks(trk, t, lag))) for t in GRID}
        t = max(GRID, key=lambda x: (scores[x], -x))
        curve[str(lag)] = {"threshold": t, "mota": scores[t]}
    return {
        "post_hoc": {"threshold": post["best_threshold"], "mota": post["MOTA"],
                     "errors": totals(errors_per_sequence(gts, trk, c, post["best_threshold"]))},
        "unfiltered": {"mota": pooled(everything), "errors": totals(everything)},
        "today": {"rule": grid[best_plain], "mota": pooled(errs[best_plain]), "errors": totals(errs[best_plain]),
                  "held_out": ho_plain["mota"], "held_out_picks": [grid[s] for s in ho_plain["picks"]]},
        "extended": {"rule": grid[best_all], "mota": pooled(errs[best_all]), "errors": totals(errs[best_all]),
                     "held_out": ho_all["mota"], "held_out_picks": [grid[s] for s in ho_all["picks"]]},
        "plain_curve": {f"{grid[k]['start']:.2f}": pooled(errs[k]) for k in plain},   # MOTA per threshold
        "adopt_extended": bool(adopt), "min_gain": min_gain,
        "chosen": {"rule": grid[chosen], "mota": pooled(errs[chosen])},
        "lag_curve": curve,
    }


def yaml_entry(rule: dict) -> str:
    if is_plain(rule):
        return f"{rule['start']}"
    return "{" + f"start: {rule['start']}, keep: {rule['keep']}, min_hits: {rule['min_hits']}" + "}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=str(REPO / "data" / "kitti_tracking"))
    p.add_argument("--sources", nargs="+", required=True, metavar="CLASS=CACHE",
                   help="per class, the detection cache matching its tracker input")
    p.add_argument("--seqs", nargs="+", default=list(TUNING_SEQS))
    p.add_argument("--profile", default="tuned")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--min-gain", type=float, default=1.0, help="held-out MOTA points the family must add (A4c)")
    p.add_argument("--lags", nargs="*", type=int, default=list(LAGS))
    p.add_argument("--out", default=str(REPO / "outputs" / "tracking" / "publish_thresholds.json"))
    args = p.parse_args(argv)
    sources = dict(item.split("=", 1) for item in args.sources)
    unknown = set(sources) - set(CLASSES)
    if unknown:
        raise SystemExit(f"unknown classes {sorted(unknown)}")
    track = load_track_module()
    seqs = [KittiTrackingSequence(args.root, s) for s in args.seqs]
    gts = [[s.annotations(f) for f in s.frames] for s in seqs]
    profile = load_tracking_profile(args.tracking_config, args.profile, list(sources))
    report = {"sequences": [s.seq for s in seqs], "profile": args.profile,
              "sources": {c: Path(v).name for c, v in sources.items()}, "classes": {}}
    for cls, cache in sources.items():
        detectors = [track.cached_detections(Path(cache) / f"{s.seq}.npz", s, None, (cls,)) for s in seqs]
        trk = run_tracks(track, seqs, detectors, cls, profile[cls].to_dict())
        r = choose_class(gts, trk, cls, args.min_gain, args.lags)
        report["classes"][cls] = r
        err = lambda e: f"FN {e['FN']}, FP {e['FP']}, IDS {e['IDS']}"   # noqa: E731
        print(f"{cls} ({r['unfiltered']['errors']['num_gt']} objects)\n"
              f"  AB3DMOT afterwards: {100 * r['post_hoc']['mota']:.2f} ({err(r['post_hoc']['errors'])}); "
              f"unfiltered {100 * r['unfiltered']['mota']:.2f} ({err(r['unfiltered']['errors'])})\n"
              f"  live, today's rule {yaml_entry(r['today']['rule'])}: {100 * r['today']['mota']:.2f} "
              f"({err(r['today']['errors'])}), held out {100 * r['today']['held_out']:.2f}\n"
              f"  live, extended {yaml_entry(r['extended']['rule'])}: {100 * r['extended']['mota']:.2f} "
              f"({err(r['extended']['errors'])}), held out {100 * r['extended']['held_out']:.2f}\n"
              f"  rule (held out +{args.min_gain}): {'ADOPT the extended rule' if r['adopt_extended'] else 'keep today'}"
              f"\n  lag curve: " + ", ".join(f"{d}: {100 * v['mota']:.2f} (>= {v['threshold']})"
                                             for d, v in r["lag_curve"].items()), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}\n\n    publish: {{" + ", ".join(
        f"{c}: {yaml_entry(r['chosen']['rule'])}" for c, r in report["classes"].items()) + "}")


if __name__ == "__main__":
    main()
