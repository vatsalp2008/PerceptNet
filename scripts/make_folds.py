#!/usr/bin/env python
"""Split a split into two folds of whole drives, for cross-fitted camera features (A6).

    python scripts/make_folds.py --mapping <devkit>/mapping --labels <kitti>/training/label_2 \\
        --split train_core [--seed 0]

Writes ``perceptnet/data/splits/<split>_fold0.txt`` and ``_fold1.txt`` (fold 1 is the rest of the
split) and ``<split>_folds_provenance.json``. A camera model fine-tuned on one fold never sees a
frame, or a drive, of the other, so the fusion head can train on features from a camera that did
not memorize the image (``scripts/train_fusion.py --camera-folds``). Folds take whole drives, as
``dev`` does, because a drive's frames are near-duplicates (``perceptnet/data/drive_split.py``),
and balance each class's objects, Moderate pedestrians and cyclists most.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.drive_split import (DEFAULT_KEYS, DEFAULT_WEIGHTS, drive_statistics,  # noqa: E402
                                         load_frame_drives, select_drives, shares)
from perceptnet.data.kitti_dataset import SPLITS_DIR, load_kitti_labels, read_split  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_folds(frame_ids, frame_drives, objects, seed: int = 0, tolerance: float = 0.03, restarts: int = 200):
    """``(fold0, fold1, stats, chosen)``: two drive-disjoint halves of ``frame_ids``."""
    stats = drive_statistics(frame_ids, frame_drives, objects)
    chosen = select_drives(stats, 0.5, tolerance, seed, restarts)
    fold0 = sorted(i for i in frame_ids if frame_drives[int(i)] in chosen)
    fold1 = sorted(i for i in frame_ids if frame_drives[int(i)] not in chosen)
    return fold0, fold1, stats, chosen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mapping", required=True, help="devkit mapping/ directory (train_mapping.txt, train_rand.txt)")
    p.add_argument("--labels", required=True, help="KITTI training/label_2 directory")
    p.add_argument("--split", default="train_core", help="the split to divide (a name in perceptnet/data/splits)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tolerance", type=float, default=0.03, help="allowed deviation of fold 0's frame share")
    p.add_argument("--restarts", type=int, default=200)
    p.add_argument("--out", default=str(SPLITS_DIR))
    args = p.parse_args(argv)

    mapping = Path(args.mapping)
    frame_drives = load_frame_drives(mapping)
    ids = read_split(args.split)
    labels = Path(args.labels)
    objects = {fid: [(lb.type, lb.height_px, lb.occlusion, lb.truncation)
                     for lb in load_kitti_labels(labels / f"{fid}.txt")] for fid in ids}
    fold0, fold1, stats, chosen = make_folds(ids, frame_drives, objects, args.seed, args.tolerance, args.restarts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, fold in enumerate((fold0, fold1)):
        (out / f"{args.split}_fold{k}.txt").write_text("\n".join(fold))
    keys = ("frames", "Car", "Pedestrian", "Cyclist", "mod_Car", "mod_Pedestrian", "mod_Cyclist")
    rest = set(stats) - chosen
    provenance = {
        "description": f"Two folds of whole drives of {args.split} (A6, cross-fitted camera features); "
                       f"fold 1 is {args.split} minus fold 0.",
        "generator": "scripts/make_folds.py", "seed": args.seed, "tolerance": args.tolerance,
        "restarts": args.restarts, "keys": list(DEFAULT_KEYS), "weights": list(DEFAULT_WEIGHTS),
        "inputs_sha256": {
            "devkit mapping/train_mapping.txt": sha256(mapping / "train_mapping.txt"),
            "devkit mapping/train_rand.txt": sha256(mapping / "train_rand.txt"),
            f"splits/{args.split}.txt": sha256(SPLITS_DIR / f"{args.split}.txt"),
        },
        "fold0": {"frames": len(fold0), "drives": sorted(chosen),
                  "counts": {k: int(sum(stats[d][k] for d in chosen)) for k in keys},
                  "shares": {k: round(v, 4) for k, v in shares(stats, chosen).items()}},
        "fold1": {"frames": len(fold1), "drives": sorted(rest),
                  "counts": {k: int(sum(stats[d][k] for d in rest)) for k in keys}},
    }
    (out / f"{args.split}_folds_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"{args.split}: fold 0 {len(fold0)} frames in {len(chosen)} drives, fold 1 {len(fold1)} frames in "
          f"{len(rest)} drives")
    print("fold 0 shares:", {k: f"{v:.3f}" for k, v in shares(stats, chosen).items()})


if __name__ == "__main__":
    main()
