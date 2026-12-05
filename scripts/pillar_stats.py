#!/usr/bin/env python
"""How often the pillar cap binds, on augmented training frames and on clean val frames (ADR-002).

    python scripts/pillar_stats.py --data-root /path/to/kitti [--set augmentation.gt_sampling....]

The spec caps a frame at 12,000 non-empty pillars and keeps the densest. ADR-002 found at most
9,417 on frames without GT sampling; pasting objects adds pillars, more so when GT sampling draws
a full set of candidates per class (the parity bundle). For each setting this counts non-empty
pillars per frame, the share of frames over the cap, and how many points and labeled objects
those frames would lose. Rule (ADR-009): if more than 0.5% of augmented training frames exceed
the cap, training should select pillars at random instead of densest-first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.gt_sampling import GTSampler, points_in_boxes  # noqa: E402
from perceptnet.data.kitti_dataset import KITTIDataset, read_split  # noqa: E402
from perceptnet.data.road_plane import load_road_planes  # noqa: E402
from perceptnet.training import build_pointpillars_config  # noqa: E402
from perceptnet.utils import apply_overrides  # noqa: E402


def pillar_counts(points: np.ndarray, cfg):
    """Non-empty pillars, and the cell of every in-range point (-1 outside)."""
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    vx, vy = cfg.voxel_size[:2]
    p = np.asarray(points)
    ok = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1) & (p[:, 2] >= z0) & (p[:, 2] < z1)
    nx = cfg.grid_size[0]
    cell = np.full(len(p), -1, dtype=np.int64)
    cell[ok] = ((p[ok, 1] - y0) / vy).astype(np.int64) * nx + ((p[ok, 0] - x0) / vx).astype(np.int64)
    return len(np.unique(cell[ok])), cell


def lost_to_cap(cell: np.ndarray, boxes: np.ndarray, points: np.ndarray, cap: int):
    """Points and objects that densest-first selection would drop: ``(points, objects with no point left)``."""
    keys, counts = np.unique(cell[cell >= 0], return_counts=True)
    if len(keys) <= cap:
        return 0, 0
    kept = set(keys[np.argsort(-counts, kind="stable")[:cap]].tolist())
    drop = np.array([c >= 0 and c not in kept for c in cell])
    if not len(boxes):
        return int(drop.sum()), 0
    inside = points_in_boxes(points[:, :3], boxes)
    emptied = int(((inside & ~drop[:, None]).sum(0) == 0).sum() - (inside.sum(0) == 0).sum())
    return int(drop.sum()), max(emptied, 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--data-root", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides (the arm to check)")
    p.add_argument("--frames", type=int, default=600, help="augmented training frames to sample")
    p.add_argument("--epochs", type=int, default=3, help="augmented passes over those frames")
    args = p.parse_args(argv)
    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    pp = build_pointpillars_config(cfg["model"])
    root = Path(args.data_root)
    aug = dict(cfg["augmentation"])
    gts = aug.pop("gt_sampling")
    aug.pop("point_dropout_safe", None)
    aug.pop("beam_sim", None)
    sampler = GTSampler(root / gts["db_info"], cfg["dataset"]["classes"], gts["sample_groups"], gts.get("min_points"),
                        gts.get("skip_difficulty", [-1]), limit_whole_scene=gts.get("limit_whole_scene", True),
                        collision=gts.get("collision", "keep_first"), use_road_plane=gts.get("use_road_plane", False))
    planes = load_road_planes(root / gts["road_planes"]) if gts.get("use_road_plane") else None
    train = read_split(cfg["dataset"]["train_split"])
    ids = [train[i] for i in np.linspace(0, len(train) - 1, min(args.frames, len(train))).round().astype(int)]
    ds = KITTIDataset(root, "training", classes=cfg["dataset"]["classes"], augment=True, frame_ids=ids,
                      load_image=False, gt_sampler=sampler, augment_cfg=aug, road_planes=planes)
    rows = []
    for epoch in range(args.epochs):
        for i in range(len(ds)):
            s = ds[(epoch, i)]
            pts = s["points"].numpy()
            n, cell = pillar_counts(pts, pp)
            lost_pts, lost_obj = lost_to_cap(cell, s["boxes_3d"].numpy(), pts, pp.max_pillars)
            rows.append((n, lost_pts, lost_obj))
    n = np.array([r[0] for r in rows])
    over = n > pp.max_pillars
    print(f"augmented train frames ({len(rows)} = {len(ids)} x {args.epochs}): pillars median {np.median(n):.0f}, "
          f"99th pct {np.percentile(n, 99):.0f}, max {n.max()}; over the {pp.max_pillars} cap: "
          f"{100 * over.mean():.2f}% of frames, {sum(r[1] for r in rows)} points and "
          f"{sum(r[2] for r in rows)} objects lost in total")
    val = KITTIDataset(root, "training", classes=cfg["dataset"]["classes"], frame_ids=read_split("val"),
                       load_image=False)
    clean = np.array([pillar_counts(val[i]["points"].numpy(), pp)[0] for i in range(len(val))])
    print(f"clean val frames ({len(clean)}): pillars median {np.median(clean):.0f}, max {clean.max()}; "
          f"over the cap: {int((clean > pp.max_pillars).sum())}")
    print("rule: random pillar selection in training needed" if over.mean() > 0.005 else
          "rule: the cap rarely binds; densest-first selection stays")


if __name__ == "__main__":
    main()
