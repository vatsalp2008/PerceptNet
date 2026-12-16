#!/usr/bin/env python
"""MOTA of what the node publishes, from detection caches, under the profile's publishing rules.

    python scripts/published_mota.py --sources Pedestrian=<cache dir> [Car=... ] --seqs tune \\
        [--keys publish publish_camera_off] [--profile tuned]

Each class's tracker runs over its cached input (``scripts/track.py --det-cache`` files, or
``scripts/whatif_detections.py``'s), then the live publishing rule of each profile key: ``publish``
(scans with their camera image) and ``publish_camera_off`` (scans without; a class it leaves out
keeps its ``publish`` rule). Prints, per class and key, the MOTA of exactly the published tracks
(AB3DMOT's protocol, no threshold on top), next to AB3DMOT's threshold picked afterwards.

It chooses nothing (``scripts/choose_publish_thresholds.py`` does, on the tuning sequences).
Scoring AB3DMOT's val sequences is a final model's evaluation (``--final --reason``, logged;
ADR-009).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from perceptnet.data.kitti_tracking import AB3DMOT_VAL_SEQS, TUNING_SEQS, KittiTrackingSequence  # noqa: E402
from perceptnet.evaluation.protocol import check_val_sequences  # noqa: E402


def main(argv=None):
    from choose_publish_thresholds import errors_per_sequence, mota_as_published, publish_frames, totals
    from perceptnet.evaluation.kitti_mot import eval_kitti_mot
    from perceptnet.tracking.tracker import load_publish_rule, load_publish_thresholds, load_tracking_profile
    from tune_tracker import CLASSES, load_track_module, run_tracks

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=str(REPO / "data" / "kitti_tracking"))
    p.add_argument("--sources", nargs="+", required=True, metavar="CLASS=CACHE")
    p.add_argument("--seqs", nargs="+", default=["tune"], help="sequence ids, or tune or val")
    p.add_argument("--keys", nargs="+", default=["publish", "publish_camera_off"])
    p.add_argument("--profile", default="tuned")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--out", default=str(REPO / "outputs" / "tracking" / "published_mota.json"))
    p.add_argument("--final", action="store_true")
    p.add_argument("--reason", default=None)
    args = p.parse_args(argv)
    ids = [s for name in args.seqs
           for s in (TUNING_SEQS if name == "tune" else AB3DMOT_VAL_SEQS if name == "val" else [name])]
    sources = dict(item.split("=", 1) for item in args.sources)
    if set(sources) - set(CLASSES):
        raise SystemExit(f"unknown classes {sorted(set(sources) - set(CLASSES))}")
    check_val_sequences(ids, AB3DMOT_VAL_SEQS, args.final, args.reason, "published_mota", REPO,
                        record={"sources": {c: Path(v).name for c, v in sources.items()},
                                "tracking_profile": args.profile, "keys": args.keys})
    track = load_track_module()
    seqs = [KittiTrackingSequence(args.root, s) for s in ids]
    gts = [[s.annotations(f) for f in s.frames] for s in seqs]
    profile = load_tracking_profile(args.tracking_config, args.profile, list(sources))
    rule = load_publish_rule(args.tracking_config, args.profile)
    base = load_publish_thresholds(args.tracking_config, args.profile, CLASSES)
    report = {"sequences": ids, "profile": args.profile, "sources": {c: Path(v).name for c, v in sources.items()},
              "classes": {}}
    for cls, cache in sources.items():
        detectors = [track.cached_detections(Path(cache) / f"{s.seq}.npz", s, None, (cls,)) for s in seqs]
        trk = run_tracks(track, seqs, detectors, cls, profile[cls].to_dict())
        post = eval_kitti_mot(gts, trk, cls.lower())
        r = {"post_hoc": {"threshold": post["best_threshold"], "mota": post["MOTA"]}, "published": {}}
        print(f"{cls}: AB3DMOT's threshold afterwards {post['best_threshold']:.3f}: MOTA {100 * post['MOTA']:.2f}")
        for key in args.keys:
            thr = load_publish_thresholds(args.tracking_config, args.profile, CLASSES, key=key).get(cls, base.get(cls))
            frames = publish_frames(trk, thr, rule) if thr is not None else trk
            mota = mota_as_published(gts, frames, cls.lower())
            err = totals(errors_per_sequence(gts, frames, cls.lower(), -float("inf")))
            r["published"][key] = {"threshold": thr, "mota": mota, "errors": err}
            print(f"  as published, {key} ({thr}): MOTA {100 * mota:.2f} "
                  f"(FN {err['FN']}, FP {err['FP']}, IDS {err['IDS']}; {err['num_gt']} objects)")
        report["classes"][cls] = r
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
