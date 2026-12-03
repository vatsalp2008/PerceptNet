#!/usr/bin/env python
"""Build the GT-sampling database from the KITTI *train* split.

    python scripts/create_gt_database.py                  # dataset.root from the config
    python scripts/create_gt_database.py --data-root /scratch/$USER/kitti

Writes ``<root>/gt_database/*.bin`` and ``<root>/kitti_dbinfos_train.pkl``. Only
train-split frames are used, so no validation object can be pasted into training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.gt_sampling import build_gt_database  # noqa: E402
from perceptnet.data.kitti_dataset import KITTIDataset, read_split  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--data-root", default=None)
    p.add_argument("--split", default=None, help="default: dataset.train_split")
    args = p.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.data_root or cfg["dataset"]["root"])
    ds = KITTIDataset(root, "training", classes=cfg["dataset"]["classes"],
                      frame_ids=read_split(args.split or cfg["dataset"]["train_split"]),
                      fov_only=cfg["dataset"].get("fov_only", True), load_image=False)
    info_path = root / cfg["augmentation"]["gt_sampling"]["db_info"]
    infos = build_gt_database(ds, root / "gt_database", info_path)
    for name, items in infos.items():
        print(f"{name}: {len(items)} objects")
    print(f"wrote {info_path}")


if __name__ == "__main__":
    main()
