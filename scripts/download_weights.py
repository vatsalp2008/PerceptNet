#!/usr/bin/env python
"""Download the released PerceptNet weights into checkpoints/ and verify their SHA-256 (ADR-011).

    python scripts/download_weights.py              # all of them (what `make weights` runs)
    python scripts/download_weights.py pointpillars # just one: pointpillars, fusion_head, camera
    python scripts/download_weights.py --check      # verify what is there, download nothing
    python scripts/download_weights.py --base-url file:///abs/path/to/assets   # from a local copy

Files already present with the right SHA-256 are kept, so running it again is a no-op; a
different file at a target path is never overwritten without --force. Standard library only.
The weights were trained on KITTI and are licensed CC BY-NC-SA 3.0 (non-commercial); the
camera weights also derive from Ultralytics' AGPL-3.0 YOLOv8m. See docs/MODEL_CARD.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _weights_module():
    # load perceptnet/weights.py by path: importing the package would pull in torch
    spec = importlib.util.spec_from_file_location("perceptnet_weights", REPO / "perceptnet" / "weights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    w = _weights_module()
    manifest = w.load_manifest()
    names = list(w.weights(manifest))
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", metavar="NAME", help=f"which files ({', '.join(names)}; default: all)")
    p.add_argument("--root", default=str(REPO), help="checkout to put them in (default: this one)")
    p.add_argument("--check", action="store_true", help="only verify the files present; exit 1 if any is not")
    p.add_argument("--force", action="store_true", help="replace a different file at a target path")
    p.add_argument("--base-url", help="fetch from here instead of the GitHub release, e.g. a local copy of "
                                      "the assets as file:///path/to/release (SHA-256 still checked)")
    args = p.parse_args(argv)
    if args.base_url:
        manifest = {**manifest, "base_url": args.base_url}
    unknown = sorted(set(args.names) - set(names))
    if unknown:
        p.error(f"unknown weights {', '.join(unknown)} (choose from {', '.join(names)})")
    args.root = Path(args.root).resolve()
    failed = 0
    for name in args.names or names:
        path = w.local_path(name, args.root, manifest)
        shown = path.relative_to(args.root) if path.is_relative_to(args.root) else path
        if args.check:
            ok = path.exists() and w.file_sha256(path) == manifest["weights"][name]["sha256"]
            print(f"{name:12s} {'ok' if ok else ('MISMATCH' if path.exists() else 'missing'):8s} {shown}")
            failed += not ok
            continue
        try:
            status = w.fetch(name, args.root, manifest, force=args.force)
            print(f"{name:12s} {status:10s} {shown}")
        except (w.WeightsError, OSError) as e:
            print(f"{name:12s} FAILED     {e}", file=sys.stderr)
            failed += 1
    if not args.check and not failed:
        print(f"weights of release {manifest['release']} ready (licenses: docs/MODEL_CARD.md)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
