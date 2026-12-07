#!/usr/bin/env python
"""Choose per-class tracker settings on the ten tuning sequences (plan A4, ADR-009).

    python scripts/track.py --seqs tune --det-cache outputs/tracking/det_tune ... # GPU, once
    python scripts/tune_tracker.py --det-cache outputs/tracking/det_tune [--write]  # CPU

Settings are tried on the tuning sequences only: the ten KITTI tracking training sequences
outside AB3DMOT's validation set. The spec's association gate (3D IoU 0.1) and maximum age
(3) stay fixed. The options searched are:

* **coasting** (0–2 frames, two score decays);
* **two-stage association** (off, or a high-score threshold of 0.3 / 0.5);
* **min_hits** (1 or 2);
* **Kalman noise:** the spec's, or measured on these sequences. The measured noise is the
  variance of matched detection-minus-truth boxes for R, and of the truth tracks' frame-to-frame
  velocity change for Q.

For each class the search keeps the simplest setting within 0.5 MOTA of the best, counting
each option switched away from the spec as one step of complexity. A leave-one-sequence-out
check reports how the choice holds up on sequences it was not chosen on. ``--write`` stores
the result as the ``tuned`` profile in configs/tracking.yaml.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_tracking import TUNING_SEQS, KittiTrackingSequence  # noqa: E402
from perceptnet.evaluation.kitti_mot import eval_kitti_mot  # noqa: E402
from perceptnet.geometry.heading import normalize_angle  # noqa: E402
from perceptnet.geometry.iou import iou_3d  # noqa: E402
from perceptnet.tracking.tracker import TrackerConfig  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")
TOLERANCE = 0.5                     # MOTA points: the simplest setting within this of the best wins


def load_track_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("track", REPO / "scripts" / "track.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measured_noise(seqs, detectors, cls: str) -> dict:
    """Kalman noise of ``cls`` from the data: R from detection-minus-truth residuals of matched
    pairs (3D IoU >= 0.5), Q from the truth tracks' frame-to-frame velocity changes."""
    resid, accel = [], []
    for seq, detect in zip(seqs, detectors):
        prev = {}
        last_vel = {}
        for f in seq.frames:
            g = seq.gt(f, (cls,))
            if seq.has_points(f) and len(g["ids"]):
                d = detect(seq, f)
                m = d["names"] == cls
                if m.any():
                    iou = iou_3d(d["boxes"][m], g["boxes"])
                    best = iou.argmax(1)
                    for k in np.nonzero(iou.max(1) >= 0.5)[0]:
                        r = d["boxes"][m][k] - g["boxes"][best[k]]
                        r[6] = normalize_angle(r[6])
                        if abs(r[6]) > np.pi / 2:              # a flipped heading is not noise
                            r[6] = normalize_angle(r[6] - np.pi)
                        resid.append(r)
            for tid, box in zip(g["ids"], g["boxes"]):
                if tid in prev:
                    v = box[:3] - prev[tid]
                    if tid in last_vel:
                        accel.append(v - last_vel[tid])
                    last_vel[tid] = v
                prev[tid] = box[:3]
    r_var = np.var(np.asarray(resid), axis=0) if len(resid) > 10 else np.ones(7)
    a_var = np.var(np.asarray(accel), axis=0) if len(accel) > 10 else np.full(3, 0.01)
    return {"r": [float(max(v, 1e-4)) for v in r_var],
            "q": [1e-4] * 7 + [float(max(v, 1e-4)) for v in a_var],
            "p0": [float(max(v, 1e-4)) for v in r_var] + [10.0, 10.0, 10.0],
            "matched": len(resid)}


def candidates(noise: dict):
    """(setting, complexity) pairs: every combination of the searched options."""
    for coast, decay, high, hits, kal in itertools.product((0, 1, 2), (0.5, 0.8), (None, 0.3, 0.5), (1, 2),
                                                           ("spec", "measured")):
        if coast == 0 and decay != 0.5:
            continue                                  # decay only matters when coasting
        cfg = {"iou_threshold": 0.1, "max_age": 3, "min_hits": hits, "coast_frames": coast, "coast_decay": decay,
               "score_high": high}
        if kal == "measured":
            cfg.update({k: noise[k] for k in ("p0", "q", "r")})
        complexity = (coast > 0) + (high is not None) + (hits != 1) + (kal != "spec")
        yield cfg, complexity


def run_tracks(track, seqs, detectors, cls, cfg) -> list:
    """The tracker's output for ``cls`` with ``cfg``, per sequence."""
    config = {cls: TrackerConfig.from_dict(cfg)}
    return [track.run_sequence(s, d, (cls,), config, ego_motion=s.poses is not None) for s, d in zip(seqs, detectors)]


def mota(track, seqs, detectors, gts, cls, cfg) -> list:
    """Per-sequence MOTA of ``cls`` with ``cfg`` (for leave-one-out), and the pooled one last."""
    trk = run_tracks(track, seqs, detectors, cls, cfg)
    per_seq = [eval_kitti_mot([g], [t], cls.lower())["MOTA"] for g, t in zip(gts, trk)]
    return per_seq + [eval_kitti_mot(gts, trk, cls.lower())["MOTA"]]


def finite_mean(values) -> float:
    """Mean over the sequences where the class appears (MOTA is undefined without its objects)."""
    v = [x for x in values if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def choose(results: list) -> int:
    """Index of the simplest setting within TOLERANCE MOTA points of the best (pooled MOTA)."""
    best = max(r["mota"] for r in results)
    ok = [i for i, r in enumerate(results) if r["mota"] >= best - TOLERANCE / 100]
    return min(ok, key=lambda i: (results[i]["complexity"], -results[i]["mota"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=str(REPO / "data" / "kitti_tracking"))
    p.add_argument("--det-cache", required=True, help="detections of the tuning sequences (scripts/track.py)")
    p.add_argument("--seqs", nargs="+", default=list(TUNING_SEQS))
    p.add_argument("--classes", nargs="+", default=list(CLASSES))
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--write", action="store_true", help="store the result as the 'tuned' profile")
    p.add_argument("--out", default=str(REPO / "outputs" / "tracking" / "tune.json"))
    args = p.parse_args(argv)
    track = load_track_module()
    seqs = [KittiTrackingSequence(args.root, s) for s in args.seqs]
    detectors = [track.cached_detections(Path(args.det_cache) / f"{s.seq}.npz", s, None, args.classes) for s in seqs]
    gts = [[s.annotations(f) for f in s.frames] for s in seqs]
    report, tuned = {}, {}
    for cls in args.classes:
        noise = measured_noise(seqs, detectors, cls)
        results = []
        for cfg, complexity in candidates(noise):
            m = mota(track, seqs, detectors, gts, cls, cfg)
            results.append({"config": cfg, "complexity": complexity, "mota": m[-1], "per_seq": m[:-1]})
        i = choose(results)
        spec = next(r for r in results if r["complexity"] == 0)
        # leave one sequence out: choose on the other sequences, score on the held-out one
        loso, loso_spec = [], []
        for k in range(len(seqs) if len(seqs) > 1 else 0):
            if not np.isfinite(spec["per_seq"][k]):
                continue                               # no object of this class in the held-out sequence
            held = [{**r, "mota": finite_mean(v for j, v in enumerate(r["per_seq"]) if j != k)} for r in results]
            loso.append(results[choose(held)]["per_seq"][k])
            loso_spec.append(spec["per_seq"][k])
        chosen = results[i]
        tuned[cls] = {k: v for k, v in chosen["config"].items() if v != TrackerConfig().to_dict().get(k)}
        report[cls] = {"chosen": chosen["config"], "mota": chosen["mota"], "spec_mota": spec["mota"],
                       "loso_mota": finite_mean(loso) if loso else None,
                       "loso_spec_mota": finite_mean(loso_spec) if loso else None,
                       "candidates": [{k: r[k] for k in ("config", "complexity", "mota", "per_seq")} for r in results],
                       "matched_detections_for_noise": noise["matched"], "tried": len(results)}
        loso_text = (f"; leave-one-sequence-out {100 * finite_mean(loso):.2f} (spec {100 * finite_mean(loso_spec):.2f})"
                     if loso else "")
        print(f"{cls}: MOTA {100 * chosen['mota']:.2f} (spec {100 * spec['mota']:.2f}){loso_text}; "
              f"chosen {tuned[cls] or 'the spec'}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"sequences": args.seqs, "classes": report}, indent=2) + "\n")
    if args.write:
        path = Path(args.tracking_config)
        doc = yaml.safe_load(path.read_text())
        doc["profiles"]["tuned"] = {"default": {"iou_threshold": 0.1, "max_age": 3, "min_hits": 1},
                                    "classes": {c: v for c, v in tuned.items() if v}}
        header = "".join(line + "\n" for line in path.read_text().splitlines() if line.startswith("#"))
        path.write_text(header + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=110))
        print(f"wrote the tuned profile to {path}")


if __name__ == "__main__":
    main()
