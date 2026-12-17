#!/usr/bin/env python
"""Score the native nuScenes model (ADR-013) with nuScenes' metrics. (The KITTI model's zero-shot
test on nuScenes is scripts/evaluate_nuscenes.py.)

    python scripts/evaluate_nuscenes_native.py --checkpoint <run>/pointpillars.pth --split nuscenes_dev
    python scripts/evaluate_nuscenes_native.py --checkpoint <run>/pointpillars.pth --split nuscenes_val \\
        --final --reason "<why>" --submission-dir outputs/eval/<run>_devkit
    # then the devkit's own score of the same detections, where nuscenes-devkit is installed:
    python scripts/nuscenes_devkit_eval.py --root /path/to/nuscenes --out-dir outputs/eval/<run>_devkit

Prints NDS, mAP, the TP errors, AP per class and per condition (night, rain), and writes them to
``--out`` (JSON). The official val scenes are scored once per final model (ADR-009): ``--final
--reason``, logged in the val ledger. ``--submission-dir`` writes ``ours.json`` and a global-frame
``submission.json`` (ego poses from the v1.0 tables); the devkit scores whole splits, so it needs
every keyframe of the split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.nuscenes_infos import read_scene_split  # noqa: E402
from perceptnet.data.nuscenes_native import NuScenesNativeDataset, load_records  # noqa: E402
from perceptnet.evaluation.nuscenes_runner import (  # noqa: E402
    evaluate_native,
    format_native_results,
    submission_meta,
    to_submission,
)
from perceptnet.evaluation.protocol import check_val_scenes, short_path  # noqa: E402
from perceptnet.models.builder import build_perceptnet  # noqa: E402
from perceptnet.training import build_pointpillars_config  # noqa: E402
from perceptnet.utils import apply_overrides, get_device  # noqa: E402

LEDGER_ROOT = REPO          # where val uses are logged (outputs/val_ledger/)


def evenly_spaced(items, n):
    if not n or n >= len(items):
        return list(items)
    step = (len(items) - 1) / (n - 1) if n > 1 else 0
    return [items[round(i * step)] for i in range(n)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "nuscenes_pointpillars.yaml"))
    p.add_argument("--checkpoint", default=None, help="the run's pointpillars.pth")
    p.add_argument("--split", default=None, help="split name or file of scene names (default: dataset.val_split)")
    p.add_argument("--data-root", default=None)
    p.add_argument("--version", default="v1.0-trainval", help="tables version (for --submission-dir)")
    p.add_argument("--max-frames", type=int, default=None, help="evenly spaced subset of the keyframes")
    p.add_argument("--out", default=None, help="results JSON (default outputs/eval/<run>_<split>.json)")
    p.add_argument("--submission-dir", default=None,
                   help="write ours.json and the devkit submission.json here (for scripts/nuscenes_devkit_eval.py)")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers that load keyframes (0: in-process)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    p.add_argument("--final", action="store_true",
                   help="allow scoring val scenes: a final model's one evaluation, logged (ADR-009)")
    p.add_argument("--reason", default=None, help="with --final: why val is used (goes into the val ledger)")
    args = p.parse_args(argv)
    if args.submission_dir and args.max_frames:
        p.error("--submission-dir needs every keyframe of the split: the devkit scores whole splits")

    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    ds = cfg["dataset"]
    if ds.get("type") != "nuscenes":
        p.error(f"{args.config} is not a nuScenes config (dataset.type)")
    split = args.split or ds["val_split"]
    scenes = set(read_scene_split(split))
    check_val_scenes(scenes, args.final, args.reason, "evaluate_nuscenes_native", LEDGER_ROOT,
                     {"split": split, "checkpoint": args.checkpoint, "overrides": args.set})
    root = Path(args.data_root or ds["root"])
    records = [r for infos in ds["infos"] for r in load_records(root / infos) if r["scene"] in scenes]
    found = {r["scene"] for r in records}
    if found != scenes:
        raise SystemExit(f"{len(scenes - found)} scenes of {split} have no records in {ds['infos']}")
    records = evenly_spaced(records, args.max_frames)
    if args.checkpoint is None:
        print("[warn] no checkpoint: untrained model, scores will be ~0 (harness check only)")

    device = get_device(args.device)
    pp_cfg = build_pointpillars_config(cfg["model"])
    model = build_perceptnet(cfg, None, args.checkpoint, device=device)
    model.lidar.eval()
    classes = tuple(ds["classes"])
    dataset = NuScenesNativeDataset(root, records, classes=classes, max_sweeps=ds.get("max_sweeps", 10),
                                    pc_range=pp_cfg.pc_range, min_points=ds.get("min_points", 1),
                                    ego_radius=ds.get("ego_radius", 1.0))
    print(f"scoring {len(dataset)} keyframes of {split} ({len(found)} scenes)", flush=True)
    import torch

    annos = {}
    with torch.no_grad():
        results, timing = evaluate_native(lambda s: model.propose(s["points"].to(device)), dataset, classes,
                                          num_workers=args.workers, log_every=1000, annos_out=annos)
    print(format_native_results(results))

    run = Path(args.checkpoint).parent.name if args.checkpoint else "untrained"
    out = Path(args.out) if args.out else REPO / "outputs" / "eval" / f"{run}_{Path(split).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": split, "keyframes": len(dataset), "scenes": len(found),
                               "checkpoint": short_path(args.checkpoint), "overrides": args.set,
                               "summary": results["summary"], "ms_per_frame": timing["mean_ms"],
                               "results": results}, indent=2, default=float))
    print(f"wrote {out}")

    if args.submission_dir:
        from perceptnet.data.nuscenes_infos import NuScenesTables

        sub = Path(args.submission_dir)
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "ours.json").write_text(json.dumps({k: v for k, v in results.items() if k != "conditions"},
                                                  indent=2, default=float))
        tables = NuScenesTables(root, args.version)
        rows = {}
        for g, d in zip(annos["gt"], annos["dt"]):
            token = g["frame_id"]
            rows[token] = to_submission(token, d, tables.ego_pose[tables.lidar_key[token]["ego_pose_token"]])
        (sub / "submission.json").write_text(json.dumps({"meta": submission_meta(), "results": rows}))
        print(f"wrote {sub / 'ours.json'} and {sub / 'submission.json'}: now scripts/nuscenes_devkit_eval.py")


if __name__ == "__main__":
    main()
