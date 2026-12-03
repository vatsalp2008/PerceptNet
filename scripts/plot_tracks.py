#!/usr/bin/env python
"""Bird's-eye view of a whole KITTI tracking drive: ground-truth vs predicted trajectories.

    python scripts/plot_tracks.py --root data/kitti_tracking --seq 0001 \
        --results outputs/tracking/lidar/data --summary outputs/tracking/lidar.json \
        --out outputs/plots/tracks_0001.png

Every box centre is moved into a fixed world frame with the OXTS ego poses, so each
track draws as one continuous trajectory; a track that switches identity shows up as a
change of colour. Reads the KITTI tracking-format files ``scripts/track.py --save-dir``
writes. First panel: ground truth; then one panel per ``--results`` directory (tracker
output, coloured by track id), e.g. with and without ego-motion compensation:

    python scripts/plot_tracks.py --seq 0006 --results runs/lidar/data runs/lidar_no_ego/data \
        --labels "ego-motion compensated" "no ego-motion compensation" \
        --summary outputs/tracking/lidar.json outputs/tracking/lidar_no_ego.json

The saved output keeps every track above a low score (the MOT metrics sweep the
threshold), so most of its tracks are short false positives. ``--summary`` (the JSON
``scripts/track.py`` wrote) drops the tracks whose average score is below the class's
best-MOTA threshold, i.e. the tracks MOTA / IDS / FRAG were counted on; ``--min-frames``
drops the shortest ones.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.calibration import boxes_camera_to_lidar  # noqa: E402
from perceptnet.data.kitti_tracking import KittiTrackingSequence  # noqa: E402


def load_results(path: Path, classes, thresholds=None, min_frames: int = 1) -> dict:
    """``{track_id: [(frame, box_cam (7,)), ...]}`` for the given classes.

    ``thresholds``: ``{class: score}``; a track is kept only if its average score reaches
    its class's threshold (the KITTI MOT evaluation's rule). ``min_frames``: shortest
    track kept.
    """
    tracks, types, scores = defaultdict(list), {}, defaultdict(list)
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 17 or p[2].lower() not in classes:
            continue
        h, w, l, x, y, z, ry = (float(v) for v in p[10:17])
        tid = int(p[1])
        tracks[tid].append((int(p[0]), np.array([x, y, z, l, w, h, ry])))
        types[tid] = p[2].lower()
        scores[tid].append(float(p[17]) if len(p) > 17 else 1.0)
    thresholds = {k.lower(): v for k, v in (thresholds or {}).items()}
    return {tid: rows for tid, rows in tracks.items()
            if len(rows) >= min_frames and np.mean(scores[tid]) >= thresholds.get(types[tid], -np.inf)}


def summary_thresholds(path: Path) -> dict:
    """Per-class best-MOTA track-score thresholds from a ``scripts/track.py`` JSON."""
    summary = json.loads(Path(path).read_text())["summary"]
    return {cls: float(res["best_threshold"]) for cls, res in summary.items()}


def to_world(seq: KittiTrackingSequence, frame: int, boxes_lidar: np.ndarray) -> np.ndarray:
    T = seq.poses[frame]
    pts = np.c_[boxes_lidar[:, :3], np.ones(len(boxes_lidar))]
    return (pts @ T.T)[:, :2]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/kitti_tracking")
    p.add_argument("--seq", default="0001")
    p.add_argument("--results", nargs="+", required=True, help="director(ies) with <seq>.txt tracker output")
    p.add_argument("--labels", nargs="+", default=None, help="panel title per --results directory")
    p.add_argument("--classes", nargs="+", default=["car", "pedestrian", "cyclist"])
    p.add_argument("--summary", nargs="+", default=None,
                   help="scripts/track.py JSON(s), one for all --results or one each: keep only tracks at or "
                        "above each class's best-MOTA threshold")
    p.add_argument("--min-frames", type=int, default=3, help="drop tracker tracks shorter than this")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    labels = args.labels or (["tracker output"] if len(args.results) == 1 else [Path(r).parent.name for r in args.results])
    summaries = args.summary or [None]
    if len(labels) != len(args.results) or len(summaries) not in (1, len(args.results)):
        p.error("give one --labels entry per --results directory, and one --summary or one per directory")
    summaries = summaries * len(args.results) if len(summaries) == 1 else summaries
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seq = KittiTrackingSequence(args.root, args.seq)
    if seq.poses is None:
        raise SystemExit("needs training/oxts/<seq>.txt for the world frame")
    classes = {c.lower() for c in args.classes}
    ego = np.array([seq.poses[f][:2, 3] for f in seq.frames])

    gt = defaultdict(list)
    for f in seq.frames:
        a = seq.annotations(f)
        keep = np.array([t in classes for t in a["types"]], dtype=bool) & (a["ids"] >= 0)
        if keep.any():
            for tid, xy in zip(a["ids"][keep], to_world(seq, f, a["boxes"][keep])):
                gt[int(tid)].append(xy)
    panels = [(gt, "ground truth")]
    for results_dir, label, summary in zip(args.results, labels, summaries):
        pred = defaultdict(list)
        thresholds = summary_thresholds(summary) if summary else None
        results = load_results(Path(results_dir) / f"{seq.seq}.txt", classes, thresholds, args.min_frames)
        for tid, rows in results.items():
            boxes = boxes_camera_to_lidar(np.stack([b for _, b in rows]), seq.calib)
            for i, (f, _) in enumerate(rows):
                pred[tid].append(to_world(seq, f, boxes[i:i + 1])[0])
        panels.append((pred, label))

    # size the figure to the drive: long, straight drives get the panels stacked
    xy = np.concatenate([ego] + [np.asarray(v) for tr, _ in panels for v in tr.values()])
    dx, dy = np.ptp(xy, axis=0) + 20.0
    n = len(panels)
    if dx > 1.5 * dy:
        rows, cols, pw = n, 1, 16.0
        ph = float(np.clip(pw * dy / dx, 2.5, 8.0)) + 0.8
    else:
        rows, cols, ph = 1, n, 8.0
        pw = float(np.clip(ph * dx / dy, 4.0, 10.0))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * pw, rows * ph), sharex=True, sharey=True, squeeze=False)
    cmap = plt.get_cmap("tab20")
    for ax, (tracks, title) in zip(axes.ravel(), panels):
        ax.plot(ego[:, 0], ego[:, 1], "k-", lw=2, label="ego vehicle")
        for k, (tid, pts) in enumerate(sorted(tracks.items())):
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], ".-", ms=2, lw=1, color=cmap(k % 20))
            ax.annotate(str(tid % 100000), pts[0], fontsize=6, color=cmap(k % 20))
        ax.set_title(f"sequence {seq.seq}: {title} ({len(tracks)} tracks)")
        ax.set_aspect("equal")
        ax.set_xlabel("x (m, world)")
        ax.set_ylabel("y (m, world)")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out = Path(args.out or REPO / "outputs" / "plots" / f"tracks_{seq.seq}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}: " + ", ".join(f"{title} {len(tracks)} tracks" for tracks, title in panels))


if __name__ == "__main__":
    main()
