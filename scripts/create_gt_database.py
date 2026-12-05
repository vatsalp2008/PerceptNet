#!/usr/bin/env python
"""Build the GT-sampling database from the KITTI *train* split.

    python scripts/create_gt_database.py                  # dataset.root from the config
    python scripts/create_gt_database.py --data-root /scratch/$USER/kitti

Writes ``<root>/gt_database/*.bin`` and ``<root>/kitti_dbinfos_train.pkl``. Only
train-split frames are used, so no validation object can be pasted into training. Any other
split gets its own files, ``gt_database_<split>/`` and ``kitti_dbinfos_<split>.pkl`` (for
``--split train_core``, no dev object can be pasted into a model selected on dev, ADR-009);
point ``augmentation.gt_sampling.db_info`` at it when training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.gt_sampling import add_rings_to_database, build_gt_database  # noqa: E402
from perceptnet.data.kitti_dataset import KITTIDataset, read_split  # noqa: E402
from perceptnet.utils import apply_overrides  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--data-root", default=None)
    p.add_argument("--split", default=None, help="default: dataset.train_split")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    p.add_argument("--v2", action="store_true",
                   help="database v2 (ADR-002): full scans, not the camera crop, and OpenPCDet's +1 px "
                        "difficulty rule; written to gt_database_<split>_v2/ and kitti_dbinfos_<split>_v2.pkl")
    p.add_argument("--rings", action="store_true",
                   help="with --v2: also store each object's laser rings, for beam simulation (plan A5)")
    p.add_argument("--add-rings", action="store_true",
                   help="add laser rings to the existing v2 database of --split instead of building one")
    args = p.parse_args(argv)
    if (args.rings or args.add_rings) and not args.v2:
        p.error("laser rings need the full scans of a v2 database (--v2)")
    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    root = Path(args.data_root or cfg["dataset"]["root"])
    split = args.split or cfg["dataset"]["train_split"]
    ds = KITTIDataset(root, "training", classes=cfg["dataset"]["classes"], frame_ids=read_split(split),
                      fov_only=False if args.v2 else cfg["dataset"].get("fov_only", True), load_image=False)
    if args.v2:
        db_dir, info_path = root / f"gt_database_{split}_v2", root / f"kitti_dbinfos_{split}_v2.pkl"
    elif split == "train":
        db_dir, info_path = root / "gt_database", root / cfg["augmentation"]["gt_sampling"]["db_info"]
    else:                                   # never overwrite the full-train database
        db_dir, info_path = root / f"gt_database_{split}", root / f"kitti_dbinfos_{split}.pkl"
    if args.add_rings:
        print(f"rings added to {add_rings_to_database(ds, info_path)} objects of {info_path}")
        return
    infos = build_gt_database(ds, db_dir, info_path, difficulty_height_offset=1.0 if args.v2 else 0.0,
                              rings=args.rings)
    for name, items in infos.items():
        print(f"{name}: {len(items)} objects")
    print(f"wrote {info_path}")


if __name__ == "__main__":
    main()
