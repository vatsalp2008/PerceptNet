#!/usr/bin/env python
"""Fit a road plane to every KITTI training frame's LiDAR scan and check it against the labels.

    python scripts/estimate_road_planes.py --data-root /path/to/kitti [--out road_planes_lidar.npz]

Writes ``<root>/road_planes_lidar.npz`` (frame id -> ``z = a·x + b·y + c`` in the LiDAR frame),
which GT sampling uses to stand pasted objects on the target frame's road
(``augmentation.gt_sampling.use_road_plane``; :mod:`perceptnet.data.road_plane`). The check uses
labels only to measure the fit, never to make it: the distance from each labeled object's box
bottom to the plane under it (within 40 m), and the plane's height under the sensor (KITTI's
Velodyne is 1.73 m above the road).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_dataset import KITTIDataset  # noqa: E402
from perceptnet.data.road_plane import fit_road_plane, ground_height, save_road_planes  # noqa: E402
from perceptnet.utils import sample_rng  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", required=True, help="KITTI root (contains training/)")
    p.add_argument("--out", default=None, help="default <root>/road_planes_lidar.npz")
    p.add_argument("--max-frames", type=int, default=None, help="first N frames only (quick check)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    ds = KITTIDataset(args.data_root, "training", fov_only=False, load_image=False)
    ids = ds.frame_ids[: args.max_frames] if args.max_frames else ds.frame_ids
    planes, offsets, heights = {}, [], []
    for n, fid in enumerate(ids):
        calib = ds.get_calib(fid)
        plane = fit_road_plane(ds.get_points(fid, calib), sample_rng(args.seed, 0, int(fid), "road_plane"))
        planes[fid] = plane
        if plane is not None:
            heights.append(float(ground_height(plane, 0.0, 0.0)))
            boxes, _, _ = ds.get_labels_lidar(fid, calib)
            near = boxes[np.hypot(boxes[:, 0], boxes[:, 1]) < 40.0] if len(boxes) else boxes
            if len(near):
                offsets.extend((near[:, 2] - near[:, 5] / 2.0 - ground_height(plane, near[:, 0], near[:, 1])).tolist())
        if (n + 1) % 500 == 0:
            print(f"  {n + 1}/{len(ids)} frames", flush=True)
    out = Path(args.out) if args.out else Path(args.data_root) / "road_planes_lidar.npz"
    save_road_planes(out, planes)
    found = sum(v is not None for v in planes.values())
    off, h = np.abs(np.array(offsets)), np.array(heights)
    print(f"planes found for {found}/{len(ids)} frames ({100 * found / max(1, len(ids)):.1f}%)")
    print(f"box bottom to plane, {len(off)} objects within 40 m: median {np.median(off):.3f} m, "
          f"95th percentile {np.percentile(off, 95):.3f} m")
    print(f"ground under the sensor: median {np.median(h):.3f} m, "
          f"{100 * np.mean(np.abs(h + 1.73) <= 0.15):.1f}% within 1.73 ± 0.15 m")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
