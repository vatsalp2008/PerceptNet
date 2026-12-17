#!/usr/bin/env python
"""Evaluate PerceptNet on the KITTI val split with the official protocol.

    python scripts/evaluate.py --lidar-checkpoint checkpoints/pointpillars/pointpillars.pth
    python scripts/evaluate.py --lidar-checkpoint ... --fusion-checkpoint checkpoints/fusion/fusion_head.pth \\
        --modalities lidar_only fusion fusion_no_camera
    python scripts/evaluate.py --smoke        # fixture, untrained model: exercises the harness

Prints BEV and 3D AP (Easy / Moderate / Hard, R40 and R11) per modality, a
Moderate-difficulty comparison table, and writes everything to ``--out`` (JSON).
``--save-dir`` also writes KITTI-format result files for the official C++ devkit.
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
from perceptnet.data.painting import build_painter, check_point_features  # noqa: E402
from perceptnet.evaluation.kitti_eval import DIFFICULTIES, format_kitti_results  # noqa: E402
from perceptnet.evaluation.protocol import check_val_use  # noqa: E402
from perceptnet.evaluation.runner import evaluate_model, moderate_map  # noqa: E402
from perceptnet.models.builder import build_perceptnet  # noqa: E402
from perceptnet.utils import apply_overrides, get_device  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "mini_kitti"
FIXTURE_PC_RANGE = (0.0, -12.8, -3.0, 32.0, 12.8, 1.0)


def predict_fn(model, modality, device):
    if modality == "lidar_only":
        return lambda s: model.predict(s["points"].to(device), modality="lidar_only")
    if modality == "fusion_no_camera":
        return lambda s: model.predict(s["points"].to(device), modality="fusion")
    if modality == "camera_only":
        return lambda s: model.predict(None, s["image"], s["calib"], modality="camera_only")
    return lambda s: model.predict(s["points"].to(device), s["image"], s["calib"], modality="fusion",
                                   image_shape=s["image_shape"])


def comparison_table(all_results: dict, classes, metric="3d", recall="R40") -> str:
    lines = ["| Modality | " + " | ".join(classes) + f" | mAP |   ({metric.upper()} AP, Moderate, {recall})",
             "|---|" + "---|" * (len(classes) + 1)]
    for mod, res in all_results.items():
        aps = [res[metric][c]["moderate"][recall] for c in classes]
        lines.append(f"| {mod} | " + " | ".join(f"{a:.2f}" for a in aps) + f" | {np.mean(aps):.2f} |")
    if "lidar_only" in all_results and "fusion" in all_results:
        d = [all_results["fusion"][metric][c]["moderate"][recall] - all_results["lidar_only"][metric][c]["moderate"][recall]
             for c in classes]
        lines.append("| fusion - lidar_only | " + " | ".join(f"{x:+.2f}" for x in d) + f" | {np.mean(d):+.2f} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate PerceptNet on KITTI (official protocol)")
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", default=None)
    p.add_argument("--fusion-checkpoint", default=None)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--modalities", nargs="+", default=None,
                   choices=["lidar_only", "fusion", "fusion_no_camera", "camera_only"])
    p.add_argument("--split", default=None, help="split name/file (default: dataset.val_split)")
    p.add_argument("--data-root", default=None)
    p.add_argument("--max-frames", type=int, default=None, help="evenly spaced subset of the split")
    p.add_argument("--save-dir", default=None, help="write KITTI-format result files here")
    p.add_argument("--save-annos", default=None,
                   help="pickle the per-frame annotations here (for scripts/compare_arms.py's bootstrap)")
    p.add_argument("--out", default=None, help="results JSON (default outputs/eval/<name>.json)")
    p.add_argument("--interpolation", default=None, choices=["official", "exact"])
    p.add_argument("--score-fusion", default=None, choices=["geometric", "head", "first_stage"],
                   help="override fusion.score_fusion (second-stage scoring)")
    p.add_argument("--iou-thresholds", nargs="+", default=None, metavar="CLASS=IOU",
                   help="override the matching IoU per class, e.g. Car=0.5 Pedestrian=0.25 Cyclist=0.25 "
                        "(the loose thresholds monocular papers also report)")
    p.add_argument("--paint-cache", default=None,
                   help="box painting (plan A8): the 2D detection cache of the frames scored (default: the "
                        "config's painting.eval_cache)")
    p.add_argument("--no-paint", action="store_true",
                   help="a painted model with every paint column zero: the camera off (plan A8)")
    p.add_argument("--smoke", action="store_true", help="fixture frames (untrained unless checkpoints given)")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers that load frames (0: in-process)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="LiDAR config overrides")
    p.add_argument("--set-fusion", nargs="*", default=[], metavar="KEY=VALUE", help="fusion config overrides")
    p.add_argument("--final", action="store_true",
                   help="allow scoring val frames: a final model's one evaluation, logged (ADR-009)")
    p.add_argument("--reason", default=None, help="with --final: why val is used (goes into the val ledger)")
    args = p.parse_args(argv)

    lcfg = apply_overrides(yaml.safe_load(Path(args.lidar_config).read_text()), args.set)
    fcfg = apply_overrides(yaml.safe_load(Path(args.fusion_config).read_text()), args.set_fusion)
    if args.score_fusion:
        fcfg["fusion"]["score_fusion"] = args.score_fusion
    device = get_device(args.device)
    classes = tuple(lcfg["dataset"]["classes"])
    modalities = args.modalities or (["lidar_only", "fusion", "fusion_no_camera", "camera_only"]
                                     if args.fusion_checkpoint else ["lidar_only"])
    min_overlaps = lcfg.get("eval", {}).get("iou_thresholds")
    if args.iou_thresholds:
        min_overlaps = {**(min_overlaps or {}),
                        **{k: float(v) for k, v in (t.split("=", 1) for t in args.iou_thresholds)}}
    needs_fusion = any(m != "lidar_only" for m in modalities)
    needs_camera = "fusion" in modalities or "camera_only" in modalities

    if args.smoke:
        root, ids = str(FIXTURE), None
        overrides = {"pc_range": FIXTURE_PC_RANGE}
    else:
        root = args.data_root or lcfg["dataset"]["root"]
        ids = read_split(args.split or lcfg["dataset"]["val_split"])
        overrides = {}
        if args.max_frames and args.max_frames < len(ids):
            ids = [ids[i] for i in np.linspace(0, len(ids) - 1, args.max_frames).round().astype(int)]
        check_val_use(ids, args.final, args.reason, "evaluate", REPO,
                      {"split": args.split or lcfg["dataset"]["val_split"], "modalities": modalities,
                       "lidar_checkpoint": args.lidar_checkpoint, "fusion_checkpoint": args.fusion_checkpoint,
                       "camera_weights": args.camera_weights, "overrides": args.set + args.set_fusion,
                       "paint": "off" if args.no_paint else args.paint_cache})
    if args.lidar_checkpoint is None:
        print("[warn] no LiDAR checkpoint - untrained model, AP will be ~0 (harness check only)")

    model = build_perceptnet(lcfg, fcfg if needs_fusion else None, args.lidar_checkpoint, args.fusion_checkpoint,
                             use_camera=needs_camera, camera_weights=args.camera_weights, device=device,
                             lidar_overrides=overrides)
    paint_channels = check_point_features(lcfg)
    painted = paint_channels > 0
    painter = build_painter(lcfg, root, "eval", args.paint_cache) if painted and not args.no_paint else None
    if painted:
        print("box painting: " + ("off (camera off)" if args.no_paint else
                                  f"{len(painter.cache)} frames cached ({painter.cache.meta.get('split')})"))
    dataset = KITTIDataset(root, "training", classes=classes, frame_ids=ids,
                           fov_only=lcfg["dataset"].get("fov_only", True), load_image=needs_camera,
                           painter=painter, paint_off=painted and args.no_paint, paint_channels=paint_channels or None)
    interpolation = args.interpolation or ("exact" if len(dataset) < 100 else "official")
    print(f"evaluating {modalities} on {len(dataset)} frames ({interpolation} interpolation)")

    all_results, timings, annos = {}, {}, {}
    for mod in modalities:
        save = Path(args.save_dir) / mod if args.save_dir else None
        annos[mod] = {}
        res, timing = evaluate_model(predict_fn(model, mod, device), dataset, classes,
                                     min_overlaps=min_overlaps, interpolation=interpolation, save_dir=save,
                                     num_workers=0 if args.smoke else args.workers, annos_out=annos[mod])
        all_results[mod], timings[mod] = res, timing
        print(f"\n=== {mod}  ({timing['mean_ms']:.1f} ms/frame)\n{format_kitti_results(res, 'R40')}")
        print(format_kitti_results(res, "R11"))

    print("\n" + comparison_table(all_results, classes))
    out = Path(args.out) if args.out else REPO / "outputs" / "eval" / (
        "smoke.json" if args.smoke else f"{Path(args.fusion_checkpoint or args.lidar_checkpoint or 'untrained').parent.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {mod: {"mAP3d_mod_R40": moderate_map(r, "3d"), "mAPbev_mod_R40": moderate_map(r, "bev"),
                     "ms_per_frame": timings[mod]["mean_ms"]} for mod, r in all_results.items()}
    out.write_text(json.dumps({"frames": len(dataset), "interpolation": interpolation, "difficulties": DIFFICULTIES,
                               "iou_thresholds": min_overlaps,
                               "score_fusion": fcfg["fusion"].get("score_fusion", "geometric") if needs_fusion else None,
                               "summary": summary, "results": all_results,
                               "checkpoints": {"lidar": args.lidar_checkpoint, "fusion": args.fusion_checkpoint},
                               "split": "fixture" if args.smoke else (args.split or lcfg["dataset"]["val_split"]),
                               "overrides": {"lidar": args.set, "fusion": args.set_fusion},
                               "paint": None if not painted else ("off" if args.no_paint else {
                                   "split": painter.cache.meta.get("split"),
                                   "cameras": [c.get("weights") for c in painter.cache.meta.get("cameras", [])]})},
                              indent=2))
    print(f"\nwrote {out}")
    if args.save_annos:
        import pickle

        Path(args.save_annos).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_annos, "wb") as f:
            pickle.dump({"frame_ids": list(dataset.frame_ids), "classes": classes, "modalities": annos}, f)
        print(f"wrote {args.save_annos}")


if __name__ == "__main__":
    main()
