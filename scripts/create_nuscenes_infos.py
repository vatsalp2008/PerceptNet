#!/usr/bin/env python
"""Write the native nuScenes model's training records (ADR-013, step 1).

    python scripts/create_nuscenes_infos.py --root /path/to/nuscenes --version v1.0-trainval \\
        --splits nuscenes_train nuscenes_val --out-dir /path/to/nuscenes/perceptnet

For each split (a scene list: ``perceptnet/data/splits/<name>.txt`` or a file) writes
``nuscenes_infos_<name>.pkl``, one record per keyframe (``perceptnet.data.nuscenes_infos``), and
``nuscenes_infos_<name>.json`` with its counts and inputs. The tables are read once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.nuscenes_infos import NuScenesTables, build_records, read_scene_split, summarize  # noqa: E402


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="nuScenes root: <version>/ tables, samples/, sweeps/")
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--splits", nargs="+", default=["nuscenes_train", "nuscenes_val"],
                   help="scene lists: names in perceptnet/data/splits/ or files")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-sweeps", type=int, default=10, help="LiDAR sweeps per keyframe, the keyframe included")
    p.add_argument("--log-every", type=int, default=2000)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tables = NuScenesTables(args.root, args.version)
    print(f"{args.version}: {len(tables.sample)} keyframes, {len(tables.annotation)} annotations, "
          f"{len(tables.scene)} scenes ({time.time() - started:.0f} s)", flush=True)
    inputs = {name: file_sha256(Path(args.root) / args.version / f"{name}.json")
              for name in ("scene", "sample", "sample_annotation")}
    for split in args.splits:
        scenes = read_scene_split(split)
        name = Path(split).stem
        records = build_records(args.root, args.version, scenes, args.max_sweeps, tables=tables,
                                log_every=args.log_every)
        path = out_dir / f"nuscenes_infos_{name}.pkl"
        tmp = path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
        info = {"split": split, "version": args.version, "max_sweeps": args.max_sweeps,
                "frame": "keyframe vehicle frame (x forward, y left, z up, origin under the rear axle)",
                "generator": "scripts/create_nuscenes_infos.py", "tables_sha256": inputs, **summarize(records)}
        path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"wrote {path}: {info['keyframes']} keyframes from {info['scenes']} scenes, "
              f"{sum(info['objects'].values())} objects, {info['mean_sweeps']:.1f} sweeps on average", flush=True)
        print("  objects: " + ", ".join(f"{c} {n}" for c, n in info["objects"].items()), flush=True)


if __name__ == "__main__":
    main()
