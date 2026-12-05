#!/usr/bin/env python
"""Carve a held-out "dev" split of whole drives from KITTI's train split (ADR-009).

    python scripts/make_dev_split.py --mapping <devkit>/mapping --labels <kitti>/training/label_2 \\
        [--overlap tracking_overlap.json] [--fraction 0.2] [--seed 0]

Writes ``perceptnet/data/splits/{dev,train_core}.txt`` and ``dev_provenance.json``. Every model
whose settings are chosen on dev trains on ``train_core`` only; ``val`` stays for the final,
once-per-model evaluation. With ``--overlap`` (from ``scripts/tracking_overlap.py``) the drives
behind the ten tracking sequences used for tracker tuning are preferred for dev, so the tracker
is tuned on detections from models that never trained on those drives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.drive_split import (  # noqa: E402
    DEFAULT_KEYS,
    DEFAULT_WEIGHTS,
    drive_statistics,
    load_frame_drives,
    select_drives,
    shares,
)
from perceptnet.data.kitti_dataset import SPLITS_DIR, load_kitti_labels, read_split  # noqa: E402
from perceptnet.data.kitti_tracking import TUNING_SEQS  # noqa: E402

# KITTI tracking training sequences outside AB3DMOT's 11 validation sequences: the tracker's
# tuning set (ADR-009).
TUNING_SEQUENCES = TUNING_SEQS


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mapping", required=True, help="devkit mapping/ directory (train_mapping.txt, train_rand.txt)")
    p.add_argument("--labels", required=True, help="KITTI training/label_2 directory")
    p.add_argument("--overlap", default=None, help="tracking_overlap.json: prefer the tuning sequences' drives")
    p.add_argument("--fraction", type=float, default=0.2, help="target share of train frames and objects")
    p.add_argument("--tolerance", type=float, default=0.02, help="allowed deviation of the frame share")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--restarts", type=int, default=200)
    p.add_argument("--min-moderate", nargs="*", default=["Pedestrian=300", "Cyclist=90"],
                   help="minimum Moderate objects per class in dev, CLASS=N")
    p.add_argument("--out", default=str(SPLITS_DIR))
    args = p.parse_args(argv)

    mapping = Path(args.mapping)
    frame_drives = load_frame_drives(mapping)
    train, val = read_split("train"), read_split("val")
    shared = {frame_drives[int(i)] for i in train} & {frame_drives[int(i)] for i in val}
    if shared:
        raise SystemExit(f"train and val share {len(shared)} drives: {sorted(shared)[:5]}")
    labels = Path(args.labels)
    objects = {fid: [(lb.type, lb.height_px, lb.occlusion, lb.truncation)
                     for lb in load_kitti_labels(labels / f"{fid}.txt")] for fid in train}
    stats = drive_statistics(train, frame_drives, objects)

    prefer = set()
    if args.overlap:
        seqs = json.loads(Path(args.overlap).read_text())["sequences"]
        prefer = {d for s in TUNING_SEQUENCES for d in seqs.get(s, {}).get("train_drives", [])}
    min_counts = {f"mod_{k}": int(v) for k, v in (x.split("=") for x in args.min_moderate)}
    chosen = select_drives(stats, args.fraction, args.tolerance, args.seed, args.restarts,
                           min_counts=min_counts, prefer=prefer)

    dev = sorted(i for i in train if frame_drives[int(i)] in chosen)
    core = sorted(i for i in train if frame_drives[int(i)] not in chosen)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev.txt").write_text("\n".join(dev))           # same format as train.txt / val.txt
    (out / "train_core.txt").write_text("\n".join(core))
    share = shares(stats, chosen)
    counts = {k: int(sum(stats[d][k] for d in chosen)) for k in
              ("frames", "Car", "Pedestrian", "Cyclist", "mod_Car", "mod_Pedestrian", "mod_Cyclist")}
    provenance = {
        "description": "Held-out dev split of whole KITTI drives from the 3,712-frame train split (ADR-009); "
                       "train_core = train minus dev. Selection balances the share of frames and of each "
                       "class's objects against the target fraction.",
        "generator": "scripts/make_dev_split.py",
        "seed": args.seed, "fraction": args.fraction, "tolerance": args.tolerance, "restarts": args.restarts,
        "keys": list(DEFAULT_KEYS), "weights": list(DEFAULT_WEIGHTS), "min_counts": min_counts,
        "inputs_sha256": {
            "devkit mapping/train_mapping.txt": sha256(mapping / "train_mapping.txt"),
            "devkit mapping/train_rand.txt": sha256(mapping / "train_rand.txt"),
            "splits/train.txt": sha256(SPLITS_DIR / "train.txt"),
            "splits/val.txt": sha256(SPLITS_DIR / "val.txt"),
        },
        "train": {"frames": len(train), "drives": len(stats)},
        "dev": {"frames": len(dev), "drives": sorted(chosen), "counts": counts,
                "shares": {k: round(v, 4) for k, v in share.items()}},
        "train_core": {"frames": len(core), "drives": len(stats) - len(chosen)},
        "preferred_drives": {"requested": sorted(prefer), "included": sorted(prefer & chosen)},
    }
    (out / "dev_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"dev: {len(dev)} frames in {len(chosen)} drives; train_core: {len(core)} frames")
    print("shares:", {k: f"{v:.3f}" for k, v in share.items()})
    print("Moderate objects in dev:", {k: counts[k] for k in ("mod_Car", "mod_Pedestrian", "mod_Cyclist")})
    if prefer:
        print(f"preferred drives included: {len(prefer & chosen)}/{len(prefer)}")


if __name__ == "__main__":
    main()
