#!/usr/bin/env python
"""How right are the speeds the node publishes? Track velocity against KITTI ground truth.

    python scripts/speed_check.py --tracking-root data/kitti_tracking --seqs tune \\
        --det-cache <dir of track.py --det-cache npz files> [--profile tuned] [--out ...]

Replays the node's trackers and publishing rule over ``scripts/track.py``'s cached detections
(:func:`export_web_scene.replay_tracks`, which mirrors ``ScanProcessor._track``; ego-motion
compensated with the OXTS poses) and matches each frame's tracks to the labelled objects of their
class by centre distance on the ground plane (Hungarian, within ``--gate`` m).

The reference velocity of a labelled object is the least-squares slope of its centre in world
coordinates over the frames within ``--half-window`` of the current one in which it is labelled
(at least three), turned into the current LiDAR frame, as the tracks' velocities are. KITTI's
label centres jitter by about 0.1 m, so a slope over 7 frames (0.6 s) leaves about 0.2 m/s of
noise in the reference; a two-frame difference would leave about 0.7. The velocity error is the
length of (track velocity - reference velocity) on the ground plane, in m/s.

Reported per class, for the published tracks (what a subscriber receives) and for every reported
track: the median, mean and 90th percentile of the error, split by the object's speed (standing:
reference below ``--moving`` m/s) and by the track's number of detections (its filter starts at
zero velocity). ``in_95`` is how often the error falls inside the track's own 95% velocity
ellipse (the ground-plane block of the covariance the node publishes, chi-square with 2 degrees of
freedom): 0.95 if that covariance is honest, less if it is overconfident, more if it is too
cautious; ``pos_in_95`` the same for the centre. ``scale`` is, per class, the factor on each block
that would make 95% of all pairs fall inside (the 95th percentile of the squared Mahalanobis
distance over 5.991): what ``configs/tracking.yaml``'s ``covariance_scale`` takes, chosen on the
tuning sequences. ``--apply-cov-scale`` scores the covariance with the profile's factors applied,
as the node publishes it. Scoring AB3DMOT's val sequences is a final model's evaluation (``--final
--reason``, logged; ADR-009); develop on ``--seqs tune``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from perceptnet.data.kitti_tracking import AB3DMOT_VAL_SEQS, TUNING_SEQS, KittiTrackingSequence  # noqa: E402
from perceptnet.evaluation.protocol import check_val_sequences  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")
CHI2_95_2DOF = 5.991
FPS = 10.0
HITS_BINS = ((1, 2), (3, 5), (6, None))            # a track's detections so far: 1-2, 3-5, 6 or more


def world_tracks(seq) -> Dict[int, Dict[int, np.ndarray]]:
    """Per labelled object id, per frame, its centre in world coordinates (OXTS poses)."""
    out: Dict[int, Dict[int, np.ndarray]] = {}
    for f in seq.frames:
        if f >= len(seq.poses):
            break
        gt = seq.gt(f, CLASSES)
        for tid, box in zip(gt["ids"], gt["boxes"]):
            out.setdefault(int(tid), {})[f] = (seq.poses[f] @ np.r_[box[:3], 1.0])[:3]
    return out


def reference_velocity(path: Dict[int, np.ndarray], frame: int, half_window: int = 3,
                       fps: float = FPS) -> Optional[np.ndarray]:
    """World-frame velocity (m/s, 3) at ``frame`` from the positions labelled within
    ``half_window`` frames of it: the least-squares slope, or None with fewer than three."""
    fs = [f for f in range(frame - half_window, frame + half_window + 1) if f in path]
    if len(fs) < 3 or frame not in path:
        return None
    t = (np.asarray(fs, dtype=float) - frame) / fps
    p = np.stack([path[f] for f in fs])
    t0 = t - t.mean()
    return (t0[:, None] * (p - p.mean(axis=0))).sum(axis=0) / (t0 ** 2).sum()


def match(a_xy: np.ndarray, b_xy: np.ndarray, gate: float) -> List[tuple]:
    """Pairs ``(i, j)`` minimizing the total ground-plane distance, each within ``gate``."""
    if not len(a_xy) or not len(b_xy):
        return []
    d = np.linalg.norm(a_xy[:, None, :] - b_xy[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(np.where(d <= gate, d, 1e6))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if d[i, j] <= gate]


def frame_pairs(seq, frame: int, tracks: list, paths: dict, gate: float, half_window: int,
                fps: float = FPS, cov_scale: Optional[dict] = None) -> List[dict]:
    """The frame's matched (track, labelled object) pairs with both velocities, LiDAR frame, m/s."""
    gt = seq.gt(frame, CLASSES)
    if frame >= len(seq.poses):
        return []
    R = seq.poses[frame][:3, :3]
    rows = []
    for k, cls in enumerate(CLASSES):
        trk = [t for t in tracks if int(t.label) == k]
        g = np.nonzero(gt["names"] == cls)[0]
        if not trk or not len(g):
            continue
        a = np.array([np.asarray(t.box)[:2] for t in trk])
        b = gt["boxes"][g, :2]
        for i, j in match(a, b, gate):
            v_world = reference_velocity(paths[int(gt["ids"][g[j]])], frame, half_window, fps)
            if v_world is None:
                continue
            v_ref = R.T @ v_world
            v_trk = np.asarray(trk[i].velocity, dtype=float) * fps
            row = {"cls": cls, "hits": int(trk[i].hits), "ref": v_ref[:2], "trk": v_trk[:2],
                   "pos_err": a[i] - b[j]}
            cov = getattr(trk[i], "covariance", None)
            if cov is not None:                       # ground-plane blocks: m^2 and (m/s)^2
                sp, sv = (cov_scale or {}).get(cls, (1.0, 1.0))
                row["pos_cov"] = np.asarray(cov, dtype=float)[0:2, 0:2] * sp
                row["cov"] = np.asarray(cov, dtype=float)[3:5, 3:5] * fps ** 2 * sv
            rows.append(row)
    return rows


def summarize(rows: List[dict], moving: float = 0.5) -> dict:
    """Per class: error statistics overall, standing / moving, and by the track's detections."""
    def stats(sel):
        if not sel:
            return {"n": 0}
        err = np.array([np.linalg.norm(r["trk"] - r["ref"]) for r in sel])
        speed_err = np.array([np.linalg.norm(r["trk"]) - np.linalg.norm(r["ref"]) for r in sel])
        out = {"n": len(sel), "median": float(np.median(err)), "mean": float(err.mean()),
               "p90": float(np.percentile(err, 90)), "speed_bias": float(np.median(speed_err))}
        if all("pos_err" in r for r in sel):
            out["pos_median"] = float(np.median([np.linalg.norm(r["pos_err"]) for r in sel]))
        with_cov = [r for r in sel if "cov" in r]
        if with_cov:
            d2 = np.array([float(e @ np.linalg.solve(r["cov"], e)) for r in with_cov for e in [r["trk"] - r["ref"]]])
            out["in_95"] = float(np.mean(d2 <= CHI2_95_2DOF))
            out["scale_velocity"] = float(np.percentile(d2, 95) / CHI2_95_2DOF)
            if all("pos_cov" in r for r in with_cov):
                d2p = np.array([float(r["pos_err"] @ np.linalg.solve(r["pos_cov"], r["pos_err"])) for r in with_cov])
                out["pos_in_95"] = float(np.mean(d2p <= CHI2_95_2DOF))
                out["scale_position"] = float(np.percentile(d2p, 95) / CHI2_95_2DOF)
        return out

    out = {}
    for cls in CLASSES:
        rs = [r for r in rows if r["cls"] == cls]
        standing = [r for r in rs if np.linalg.norm(r["ref"]) < moving]
        out[cls] = {"all": stats(rs), "standing": stats(standing),
                    "moving": stats([r for r in rs if np.linalg.norm(r["ref"]) >= moving]),
                    "by_hits": {f"{lo}-{hi}" if hi else f"{lo}+": stats([r for r in rs if r["hits"] >= lo and
                                                                         (hi is None or r["hits"] <= hi)])
                                for lo, hi in HITS_BINS}}
    return out


def _table(title: str, summary: dict) -> str:
    lines = [f"== {title}: velocity error on the ground plane, m/s (median / mean / p90; n; "
             "share inside the track's 95% ellipse)",
             "| Class | All | Standing | Moving | 1-2 detections | 3-5 | 6+ |", "|---|---|---|---|---|---|---|"]
    cell = lambda s: (f"{s['median']:.2f} / {s['mean']:.2f} / {s['p90']:.2f} ({s['n']}; "  # noqa: E731
                      f"{s.get('in_95', float('nan')):.2f})" if s["n"] else "–")
    for cls, s in summary.items():
        b = s["by_hits"]
        lines.append(f"| {cls} | {cell(s['all'])} | {cell(s['standing'])} | {cell(s['moving'])} | "
                     f"{cell(b['1-2'])} | {cell(b['3-5'])} | {cell(b['6+'])} |")
    return "\n".join(lines)


def main(argv=None):
    from export_web_scene import replay_tracks
    from track import cached_detections

    from perceptnet.ros2.pipeline import make_publisher
    from perceptnet.tracking.tracker import load_covariance_scale, load_tracking_profile

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tracking-root", default=str(REPO / "data" / "kitti_tracking"))
    p.add_argument("--seqs", nargs="+", default=["tune"], help="sequence ids, or tune or val")
    p.add_argument("--det-cache", required=True, help="directory of scripts/track.py --det-cache files")
    p.add_argument("--profile", default="tuned")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--gate", type=float, default=2.0, help="m: farthest a track may be from its object")
    p.add_argument("--half-window", type=int, default=3, help="frames each side for the reference slope")
    p.add_argument("--moving", type=float, default=0.5, help="m/s: slower objects count as standing")
    p.add_argument("--apply-cov-scale", action="store_true",
                   help="score the covariance with the profile's covariance_scale applied, as published")
    p.add_argument("--out", default=str(REPO / "outputs" / "tracking" / "speed_check.json"))
    p.add_argument("--final", action="store_true")
    p.add_argument("--reason", default=None)
    args = p.parse_args(argv)
    seqs = [s for name in args.seqs
            for s in (TUNING_SEQS if name == "tune" else AB3DMOT_VAL_SEQS if name == "val" else [name])]
    check_val_sequences(seqs, AB3DMOT_VAL_SEQS, args.final, args.reason, "speed_check", REPO,
                        record={"det_cache": args.det_cache, "tracking_profile": args.profile})
    configs = load_tracking_profile(args.tracking_config, args.profile, CLASSES)
    cov_scale = (load_covariance_scale(args.tracking_config, args.profile, CLASSES)
                 if args.apply_cov_scale else None)
    rows = {"published": [], "reported": []}
    for s in seqs:
        seq = KittiTrackingSequence(args.tracking_root, s)
        if seq.poses is None:
            raise SystemExit(f"sequence {s} has no OXTS poses")
        detect = cached_detections(Path(args.det_cache) / f"{seq.seq}.npz", seq, None, CLASSES)
        reported, published = replay_tracks(seq, detect, configs,
                                            make_publisher(args.tracking_config, args.profile, configs))
        paths = world_tracks(seq)
        for which, per_frame in (("published", published), ("reported", reported)):
            for f, tracks in zip(seq.frames, per_frame):
                rows[which] += frame_pairs(seq, f, tracks, paths, args.gate, args.half_window, cov_scale=cov_scale)
        print(f"sequence {s}: {len(seq)} frames", flush=True)
    report = {"sequences": seqs, "profile": args.profile, "gate_m": args.gate, "half_window": args.half_window,
              "moving_mps": args.moving, "covariance_scale_applied": cov_scale,
              **{w: summarize(r, args.moving) for w, r in rows.items()}}
    for which in ("published", "reported"):
        print(_table(f"{which} tracks", report[which]))
    print("== published tracks: centre error (median, m); covariance honesty and the factor that would make it "
          "honest" + (" (profile's covariance_scale applied)" if cov_scale else ""))
    print("| Class | Centre error | Position in 95% | Position scale | Velocity in 95% | Velocity scale |")
    print("|---|---|---|---|---|---|")
    for cls, s_ in report["published"].items():
        a = s_["all"]
        if a["n"]:
            print(f"| {cls} | {a.get('pos_median', float('nan')):.2f} | {a.get('pos_in_95', float('nan')):.3f} | "
                  f"{a.get('scale_position', float('nan')):.3f} | {a.get('in_95', float('nan')):.3f} | "
                  f"{a.get('scale_velocity', float('nan')):.3f} |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
