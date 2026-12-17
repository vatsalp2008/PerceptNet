#!/usr/bin/env python
"""Carve a held-out "dev" split of whole scenes from nuScenes' train split (ADR-013, ADR-009).

    python scripts/make_nuscenes_dev.py --infos /path/nuscenes_infos_nuscenes_train.pkl \\
        [--fraction 0.1] [--tolerance 0.01] [--seed 0] [--out-dir perceptnet/data/splits]

Writes ``nuscenes_dev.txt``, ``nuscenes_train_core.txt`` and ``nuscenes_dev_provenance.json``. The
scenes are chosen as KITTI's dev drives were (``perceptnet.data.drive_split.select_drives``): their
shares of the keyframes, of each class's objects, of night and rain keyframes and of each
location's keyframes come as close as possible to ``fraction``, and every location appears. Also
prints each class's mean box size and height in train_core, for the model's anchors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.drive_split import select_drives, shares  # noqa: E402
from perceptnet.data.nuscenes_infos import DETECTION_CLASSES  # noqa: E402
from perceptnet.data.nuscenes_native import load_records  # noqa: E402

RARE = {"construction_vehicle", "bicycle", "motorcycle", "trailer", "bus"}


def condition(description: str, word: str) -> bool:
    return word in description.lower()


def scene_statistics(records) -> tuple:
    """Per scene: keyframes, objects per class (with at least one LiDAR point), night and rain
    keyframes, keyframes per location; and each scene's location."""
    stats, location = {}, {}
    for r in records:
        c = stats.setdefault(r["scene"], Counter())
        location[r["scene"]] = r["location"]
        c["frames"] += 1
        seen = np.asarray(r["num_lidar_pts"]) > 0
        for name in np.asarray(r["gt_names"], dtype=object)[seen]:
            c[name] += 1
        c["night"] += condition(r["description"], "night")
        c["rain"] += condition(r["description"], "rain")
        c[f"loc:{r['location']}"] += 1
    return stats, location


def class_statistics(records, classes=DETECTION_CLASSES) -> dict:
    """Mean l, w, h and center height of each class's boxes with at least one LiDAR point."""
    rows = {c: [] for c in classes}
    for r in records:
        seen = np.asarray(r["num_lidar_pts"]) > 0
        for box, name in zip(np.asarray(r["gt_boxes"])[seen], np.asarray(r["gt_names"], dtype=object)[seen]):
            if name in rows:
                rows[name].append(box)
    out = {}
    for c, boxes in rows.items():
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        out[c] = {"count": len(b), "size": [round(float(v), 2) for v in b[:, 3:6].mean(0)] if len(b) else None,
                  "z": round(float(b[:, 2].mean()), 2) if len(b) else None}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--infos", required=True, help="nuscenes_infos_nuscenes_train.pkl")
    p.add_argument("--fraction", type=float, default=0.1)
    p.add_argument("--tolerance", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--restarts", type=int, default=12)
    p.add_argument("--out-dir", default=str(REPO / "perceptnet" / "data" / "splits"))
    args = p.parse_args(argv)

    records = load_records(args.infos)
    stats, location = scene_statistics(records)
    locations = sorted({f"loc:{v}" for v in location.values()})
    keys = ["frames", *DETECTION_CLASSES, "night", "rain", *locations]
    weights = [1.0] + [2.0 if c in RARE else 1.0 for c in DETECTION_CLASSES] + [2.0, 2.0] + [1.0] * len(locations)
    dev = select_drives(stats, fraction=args.fraction, tolerance=args.tolerance, seed=args.seed,
                        restarts=args.restarts, keys=keys, weights=weights, group=lambda s: location[s])
    core = sorted(set(stats) - dev)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "nuscenes_dev.txt").write_text("\n".join(sorted(dev)) + "\n")
    (out / "nuscenes_train_core.txt").write_text("\n".join(core) + "\n")
    share = shares(stats, dev, keys)
    h = hashlib.sha256()
    with open(args.infos, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    core_set = set(core)
    anchors = class_statistics([r for r in records if r["scene"] in core_set])
    prov = {
        "description": "Held-out dev split of whole nuScenes train scenes (ADR-013, ADR-009); train_core = train "
                       "minus dev. Selection balances the shares of keyframes, of each class's objects (with LiDAR "
                       "points), of night and rain keyframes and of each location's keyframes against the "
                       "target fraction; every location appears.",
        "generator": "scripts/make_nuscenes_dev.py", "seed": args.seed, "fraction": args.fraction,
        "tolerance": args.tolerance, "restarts": args.restarts, "keys": keys, "weights": weights,
        "inputs_sha256": {Path(args.infos).name: h.hexdigest()},
        "scenes": {"dev": len(dev), "train_core": len(core)},
        "dev_shares": {k: round(v, 4) for k, v in share.items()},
        "train_core_class_statistics": anchors,
    }
    (out / "nuscenes_dev_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"dev: {len(dev)} scenes, train_core: {len(core)}")
    print("dev shares: " + ", ".join(f"{k} {v:.3f}" for k, v in share.items()))
    print("train_core class statistics (mean l, w, h; center z):")
    for c, s in anchors.items():
        print(f"  {c}: {s}")


if __name__ == "__main__":
    main()
