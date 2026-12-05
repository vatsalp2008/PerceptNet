#!/usr/bin/env python
"""Which KITTI tracking frames are also object-benchmark frames, and from which drives (ADR-009).

    python scripts/tracking_overlap.py --object-root <kitti>/training \\
        --tracking-root <kitti_tracking>/training --mapping <devkit>/mapping --out tracking_overlap.json

Both benchmarks were cut from the same raw recordings, and their Velodyne files are copies of
the raw scans, so a scan in both has identical bytes. Each file is identified by its size and
the SHA-1 of its first 64 KB (enough to tell scans apart, and a fraction of the I/O of hashing
whole files on a network file system). For every tracking sequence the output lists the object
frames it contains, split into train / val, and their drives: this shows which tracking
sequences the detectors have trained on, and which drives a held-out split should take so that
tracker tuning uses detections from unseen drives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.drive_split import load_frame_drives  # noqa: E402
from perceptnet.data.kitti_dataset import read_split  # noqa: E402

HEAD_BYTES = 65536


def file_key(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(HEAD_BYTES)
    return f"{path.stat().st_size}:{hashlib.sha1(head).hexdigest()}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--object-root", required=True, help="KITTI object training/ directory")
    p.add_argument("--tracking-root", required=True, help="KITTI tracking training/ directory")
    p.add_argument("--mapping", default=None, help="devkit mapping/ directory, to name the drives")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    object_keys = {}
    for path in sorted((Path(args.object_root) / "velodyne").glob("*.bin")):
        object_keys.setdefault(file_key(path), path.stem)
    split_of = {fid: "train" for fid in read_split("train")}
    split_of.update({fid: "val" for fid in read_split("val")})
    drives = load_frame_drives(args.mapping) if args.mapping else None

    sequences = {}
    for seq_dir in sorted((Path(args.tracking_root) / "velodyne").iterdir()):
        if not seq_dir.is_dir():
            continue
        frames = sorted(seq_dir.glob("*.bin"))
        matched = [object_keys.get(file_key(f)) for f in frames]
        hits = [m for m in matched if m is not None]
        entry = {"frames": len(frames), "matched": len(hits)}
        for split in ("train", "val"):
            ids = sorted(m for m in hits if split_of.get(m) == split)
            entry[split] = ids
            if drives is not None:
                entry[f"{split}_drives"] = sorted({drives[int(m)] for m in ids})
        if drives is not None and hits:
            entry["drive"] = Counter(drives[int(m)] for m in hits).most_common(1)[0][0]
        sequences[seq_dir.name] = entry
        print(f"{seq_dir.name}: {len(frames)} frames, {len(hits)} in the object benchmark "
              f"({len(entry['train'])} train, {len(entry['val'])} val){'; ' + entry['drive'] if 'drive' in entry else ''}",
              flush=True)
    Path(args.out).write_text(json.dumps({
        "method": f"file size + SHA-1 of the first {HEAD_BYTES} bytes of each Velodyne scan",
        "object_frames_hashed": len(object_keys), "sequences": sequences}, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
