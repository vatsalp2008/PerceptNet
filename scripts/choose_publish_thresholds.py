#!/usr/bin/env python
"""Per-class publish thresholds for the live node, chosen on the tuning sequences.

    python scripts/choose_publish_thresholds.py --root data/kitti_tracking \\
        --sources Car=<cache> Pedestrian=<cache> Cyclist=<cache> [--profile tuned]

AB3DMOT's MOTA keeps a track only if its mean score reaches a threshold, picked afterwards on the
whole evaluated set (``perceptnet/evaluation/kitti_mot.py``). A live node has to fix that
threshold beforehand: for each class this script tracks the class's detections on the ten tuning
sequences (never val, ADR-009) with the profile's settings and takes AB3DMOT's best-MOTA
threshold there. Each class's source is the detection cache (``scripts/track.py --det-cache``)
matching what its tracker is fed (``tracker_input``).

It also scores the node's way of applying the thresholds
(:class:`perceptnet.tracking.publish.TrackPublisher`: a track's mean over the frames so far, not
over the whole track) at no further threshold, next to AB3DMOT's post-hoc MOTA. The YAML for the
profile's ``publish`` map in configs/tracking.yaml is printed; the report goes to ``--out``.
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
from perceptnet.evaluation.kitti_mot import errors_per_sequence, eval_kitti_mot  # noqa: E402
from perceptnet.tracking.publish import TrackPublisher  # noqa: E402
from perceptnet.tracking.tracker import load_tracking_profile  # noqa: E402
from tune_tracker import CLASSES, load_track_module, run_tracks  # noqa: E402


def publish_frames(trk_seqs: list, threshold: float) -> list:
    """The tracker output a live node would publish: per sequence a fresh
    :class:`TrackPublisher`, each frame's rows kept only while the track's mean so far reaches
    ``threshold``."""
    out = []
    for frames in trk_seqs:
        pub = TrackPublisher({0: threshold})
        kept_seq = []
        for fr in frames:
            rows = [SimpleNamespace(id=int(i), label=0, score=float(s), k=k)
                    for k, (i, s) in enumerate(zip(fr["ids"], fr["scores"]))]
            keep = np.array(sorted(r.k for r in pub(rows)), dtype=np.int64)
            kept_seq.append({key: (np.asarray(v)[keep] if len(np.asarray(v)) == len(rows) else v)
                             for key, v in fr.items()})
        out.append(kept_seq)
    return out


def mota_as_published(gts: list, trk_seqs: list, cls: str) -> float:
    """MOTA of exactly the given tracks, no threshold on top (``errors_per_sequence`` at -inf)."""
    errs = errors_per_sequence(gts, trk_seqs, cls, -np.inf)
    gt = sum(e["num_gt"] for e in errs)
    return 1.0 - sum(e["FN"] + e["FP"] + e["IDS"] for e in errs) / gt if gt else float("nan")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=str(REPO / "data" / "kitti_tracking"))
    p.add_argument("--sources", nargs="+", required=True, metavar="CLASS=CACHE",
                   help="per class, the detection cache matching its tracker input")
    p.add_argument("--seqs", nargs="+", default=list(TUNING_SEQS))
    p.add_argument("--profile", default="tuned")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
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
    report = {"sequences": [s.seq for s in seqs], "profile": args.profile, "sources": {c: Path(v).name for c, v in
                                                                                         sources.items()},
              "classes": {}}
    for cls, cache in sources.items():
        detectors = [track.cached_detections(Path(cache) / f"{s.seq}.npz", s, None, (cls,)) for s in seqs]
        trk = run_tracks(track, seqs, detectors, cls, profile[cls].to_dict())
        pooled = eval_kitti_mot(gts, trk, cls.lower())
        thr = float(pooled["best_threshold"])
        live = mota_as_published(gts, publish_frames(trk, thr), cls.lower())
        report["classes"][cls] = {"threshold": thr, "mota_post_hoc": pooled["MOTA"], "mota_published": live}
        print(f"{cls}: threshold {thr:.4f}; MOTA {100 * pooled['MOTA']:.2f} with AB3DMOT's threshold afterwards, "
              f"{100 * live:.2f} as a live node publishes", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}\n\n    publish: {{" + ", ".join(f"{c}: {r['threshold']:.4f}"
                                                         for c, r in report["classes"].items()) + "}")


if __name__ == "__main__":
    main()
