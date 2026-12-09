#!/usr/bin/env python
"""Copy the final result files from outputs/ into results/ (kept in git) and write results/RESULTS.md.

    python scripts/collect_results.py        # after cluster/explorer/fetch.sh

outputs/ is git-ignored and also holds previews and smoke runs; results/ keeps only the
files behind the README's numbers. Absolute paths inside the JSON (checkpoints and
weights on the cluster's scratch disk) are rewritten relative to ``$RUNS`` / ``$DATA_ROOT``
(``cluster/explorer/README.md``) or to the repository, so the copies carry no machine-
or user-specific paths.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

FILES = (
    "eval/val.json",                      # LiDAR only, fusion, camera removed, camera-only fallback
    "eval/val_dev_policy.json",           # v1.2: the fusion head with its dev-chosen policy (not shipped)
    "eval/val_no_camera_head.json",       # second stage trained without images (ablation)
    "eval/val_loose.json",                # loose IoU matching
    "eval/val_loose_dev_policy.json",
    "eval/val_score_head.json",           # score-fusion ablation
    "eval/val_score_first_stage.json",
    "eval/camera_2d.json",                # YOLO v8m 2D AP
    "eval/nuscenes_*.json",               # zero-shot test on nuScenes-mini
    "benchmark/benchmark_*.json",         # latency, AP per backend, full pipeline
    "robustness/val.json",
    "robustness/val_dev_policy.json",
    "tracking/fusion.json",
    "tracking/fusion_spec.json",
    "tracking/fusion_dev_policy.json",
    "tracking/lidar.json",
    "tracking/lidar_no_ego.json",
    "tracking/oracle.json",
    "tracking/oracle_no_ego.json",
)
ROOTS = ((re.compile(r"^/scratch/[^/]+/perceptnet_runs(?=/|$)"), "$RUNS"),
         (re.compile(r"^/scratch/[^/]+/kitti(?=/|$)"), "$DATA_ROOT"))


def scrub(value, repo: Path = REPO):
    """``value`` with every absolute path made relative to $RUNS, $DATA_ROOT or the repo
    (any other absolute path keeps only its file name)."""
    if isinstance(value, dict):
        return {k: scrub(v, repo) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, repo) for v in value]
    if isinstance(value, str) and value.startswith("/"):
        for pattern, name in ROOTS:
            if pattern.match(value):
                return pattern.sub(name, value, count=1)
        path = Path(value)
        return str(path.relative_to(repo)) if path.is_relative_to(repo) else path.name
    return value


def collect(src: Path, dst: Path) -> list:
    """Copy (scrubbed) every file of ``FILES`` found under ``src`` to ``dst``; returns the copies."""
    copied = []
    for pattern in FILES:
        for f in sorted(src.glob(pattern)):
            out = dst / f.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(scrub(json.loads(f.read_text())), indent=2) + "\n")
            copied.append(out)
    return copied


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outputs", default=str(REPO / "outputs"))
    p.add_argument("--results", default=str(REPO / "results"))
    args = p.parse_args(argv)
    copied = collect(Path(args.outputs), Path(args.results))
    if not copied:
        raise SystemExit(f"no result files under {args.outputs}")
    print("\n".join(f"copied {c}" for c in copied))
    spec = importlib.util.spec_from_file_location("report", REPO / "scripts" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    report.main(["--outputs", args.results])


if __name__ == "__main__":
    main()
