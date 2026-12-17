#!/usr/bin/env python
"""Modality robustness study: degrade a sensor, measure the AP drop per model.

    python scripts/robustness.py --lidar-checkpoint checkpoints/pointpillars/pointpillars.pth \\
        --fusion-checkpoint checkpoints/fusion/fusion_head.pth
    python scripts/robustness.py --smoke

Scenarios (``configs/fusion.yaml`` -> robustness): full, camera dropout, 50% / 90%
LiDAR point dropout, camera dropout + 50% LiDAR dropout. Models: LiDAR-only (first
stage) and, given a fusion checkpoint, the fusion model. Point dropout is seeded per
frame, so both models see identical corrupted clouds. Writes a Markdown table and
JSON to ``outputs/robustness/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_dataset import KITTIDataset, read_split  # noqa: E402
from perceptnet.data.painting import build_painter  # noqa: E402
from perceptnet.evaluation.robustness_study import default_scenarios, format_robustness_table, run_robustness_study  # noqa: E402
from perceptnet.models.builder import build_perceptnet  # noqa: E402
from perceptnet.evaluation.protocol import check_val_use  # noqa: E402
from perceptnet.utils import apply_overrides, get_device  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "mini_kitti"
FIXTURE_PC_RANGE = (0.0, -12.8, -3.0, 32.0, 12.8, 1.0)


def main(argv=None):
    p = argparse.ArgumentParser(description="Modality-dropout robustness study")
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", default=None)
    p.add_argument("--fusion-checkpoint", default=None)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--scenarios", nargs="+", default=None)
    p.add_argument("--paint-cache", default=None,
                   help="box painting (plan A8): the 2D detection cache of the frames scored (default: the "
                        "config's painting.eval_cache); camera-dropout scenarios zero the paint")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers that load frames (0: in-process)")
    p.add_argument("--split", default=None, help="split name/file (default: dataset.val_split)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="LiDAR config overrides")
    p.add_argument("--set-fusion", nargs="*", default=[], metavar="KEY=VALUE", help="fusion config overrides")
    p.add_argument("--final", action="store_true",
                   help="allow scoring val frames: a final model's one evaluation, logged (ADR-009)")
    p.add_argument("--reason", default=None, help="with --final: why val is used (goes into the val ledger)")
    p.add_argument("--out", default=None, help="results name under outputs/robustness/ (default: the split's name)")
    args = p.parse_args(argv)

    lcfg = apply_overrides(yaml.safe_load(Path(args.lidar_config).read_text()), args.set)
    fcfg = apply_overrides(yaml.safe_load(Path(args.fusion_config).read_text()), args.set_fusion)
    device = get_device(args.device)
    classes = tuple(lcfg["dataset"]["classes"])
    seed = fcfg.get("robustness", {}).get("seed", 0)
    wanted = args.scenarios or fcfg.get("robustness", {}).get("scenarios")
    scenarios = [s for s in default_scenarios(seed) if not wanted or s.name in wanted]

    if args.smoke:
        root, ids, overrides = str(FIXTURE), None, {"pc_range": FIXTURE_PC_RANGE}
    else:
        split = args.split or lcfg["dataset"]["val_split"]
        root, ids, overrides = args.data_root or lcfg["dataset"]["root"], read_split(split), {}
        if args.max_frames and args.max_frames < len(ids):
            ids = [ids[i] for i in np.linspace(0, len(ids) - 1, args.max_frames).round().astype(int)]
        check_val_use(ids, args.final, args.reason, "robustness", REPO,
                      {"split": split, "lidar_checkpoint": args.lidar_checkpoint,
                       "fusion_checkpoint": args.fusion_checkpoint, "overrides": args.set + args.set_fusion,
                       "paint_cache": args.paint_cache})
    if args.lidar_checkpoint is None:
        print("[warn] no LiDAR checkpoint - untrained model, numbers are ~0 (harness check only)")

    fusion = args.fusion_checkpoint is not None
    model = build_perceptnet(lcfg, fcfg if fusion else None, args.lidar_checkpoint, args.fusion_checkpoint,
                             use_camera=fusion, camera_weights=args.camera_weights, device=device,
                             lidar_overrides=overrides)
    dataset = KITTIDataset(root, "training", classes=classes, frame_ids=ids,
                           fov_only=lcfg["dataset"].get("fov_only", True), load_image=fusion,
                           painter=build_painter(lcfg, root, "eval", args.paint_cache))

    fns = {"lidar_only": lambda s: model.predict(s["points"].to(device), modality="lidar_only")}
    if fusion:
        fns["fusion"] = lambda s: model.predict(s["points"].to(device), s["image"], s["calib"],
                                                modality="fusion", image_shape=s["image_shape"])
    interpolation = "exact" if len(dataset) < 100 else "official"
    print(f"robustness: {[s.name for s in scenarios]} x {list(fns)} on {len(dataset)} frames")
    results = run_robustness_study(fns, dataset, classes, scenarios,
                                   min_overlaps=lcfg.get("eval", {}).get("iou_thresholds"),
                                   interpolation=interpolation, num_workers=0 if args.smoke else args.workers)
    table = format_robustness_table(results, classes=classes)
    print("\n" + table)
    out_dir = REPO / "outputs" / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    # named after the split (a dev study never overwrites val.json), or --out
    name = args.out or ("smoke" if args.smoke else Path(str(args.split or lcfg["dataset"]["val_split"])).stem)
    (out_dir / f"{name}.md").write_text(table + "\n")
    (out_dir / f"{name}.json").write_text(json.dumps({"frames": len(dataset), "interpolation": interpolation,
                                                      "results": results}, indent=2))
    print(f"wrote {out_dir / name}.md / .json")


if __name__ == "__main__":
    main()
