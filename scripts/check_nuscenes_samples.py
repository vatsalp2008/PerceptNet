#!/usr/bin/env python
"""Check native nuScenes samples against the dataset's own annotations (ADR-013, step 2).

    python scripts/check_nuscenes_samples.py --root /path/to/nuscenes \\
        --infos /path/to/nuscenes/perceptnet/nuscenes_infos_nuscenes_val.pkl --frames 50

For evenly spaced keyframes, counts the keyframe's LiDAR points inside each annotated box and
compares the count with the annotation's ``num_lidar_pts`` (which nuScenes computed from the same
scan). Points in the wrong frame, boxes with swapped sizes or a wrong heading would make the two
disagree. Also prints the cloud sizes, sweeps and speeds. Exits non-zero if fewer than
``--min-agree`` of the boxes match within 10% (or 2 points).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.gt_sampling import points_in_boxes  # noqa: E402
from perceptnet.data.nuscenes_native import NuScenesNativeDataset  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--infos", required=True)
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--min-agree", type=float, default=0.9)
    args = p.parse_args(argv)

    ds = NuScenesNativeDataset(args.root, args.infos, max_sweeps=10)
    idx = np.linspace(0, len(ds) - 1, min(args.frames, len(ds))).round().astype(int)
    agree = total = 0
    sizes, sweeps, speeds, worst = [], [], [], []
    for i in idx:
        rec = ds.records[i]
        pts = ds.get_points(rec)
        key = pts[pts[:, 4] == 0]
        sizes.append(len(pts))
        sweeps.append(len(rec["sweeps"]) + 1)
        boxes = np.asarray(rec["gt_boxes"], dtype=np.float64)
        want = np.asarray(rec["num_lidar_pts"])
        if len(boxes):
            got = points_in_boxes(key[:, :3], boxes).sum(0)
            ok = np.abs(got - want) <= np.maximum(2, 0.1 * want)
            agree += int(ok.sum())
            total += len(boxes)
            worst += [(int(w), int(g), str(n)) for w, g, n, o in zip(want, got, rec["gt_names"], ok) if not o][:3]
            v = np.asarray(rec["gt_velocity"])
            cars = (np.asarray(rec["gt_names"]) == "car") & np.isfinite(v).all(1)
            speeds += list(np.linalg.norm(v[cars], axis=1))
    share = agree / max(total, 1)
    print(f"{len(idx)} keyframes: {np.mean(sizes):.0f} points on average ({np.mean(sweeps):.1f} sweeps)")
    print(f"boxes whose keyframe point count matches num_lidar_pts (within 10% or 2): {agree}/{total} = {share:.1%}")
    if speeds:
        s = np.asarray(speeds)
        print(f"car speeds: median {np.median(s):.2f} m/s, 90th percentile {np.percentile(s, 90):.2f}, "
              f"moving (> 0.5 m/s) {np.mean(s > 0.5):.0%}")
    if worst:
        print("examples that disagree (num_lidar_pts, counted, class): " + ", ".join(map(str, worst[:8])))
    if share < args.min_agree:
        raise SystemExit(f"only {share:.1%} of boxes agree (need {args.min_agree:.0%})")


if __name__ == "__main__":
    main()
