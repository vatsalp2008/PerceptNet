#!/usr/bin/env python
"""Zero-shot test on nuScenes: the KITTI-trained model, unchanged, scored on nuScenes frames.

    python scripts/evaluate_nuscenes.py --root /scratch/$USER/nuscenes --lidar-checkpoint <run>/pointpillars.pth \
        [--fusion-checkpoint <run>/fusion_head.pth] [--sweeps 3] [--align-height] --out outputs/eval/nuscenes.json

``perceptnet.data.nuscenes_dataset`` turns nuScenes keyframes into KITTI-style frames (front
camera field of view, KITTI's classes and difficulty levels), and the frames go through the
same prediction and KITTI metric as the KITTI val split, so the AP drop measures the domain gap.
The same detections are also scored with nuScenes' own metrics (center-distance AP and the
translation / scale / orientation errors of the matches, perceptnet/evaluation/nuscenes_metrics.py),
which separate finding an object from fitting its box.
``--sweeps`` (earlier LiDAR sweeps merged in) and ``--align-height`` (the cloud moved to KITTI's
sensor height) are adaptations that need no training; run with and without them to see how much
of the gap each closes. Nothing is fitted on nuScenes, so every scene can be scored.

``--size-adapt`` rescales every predicted box by its class's ratio of mean object size, nuScenes'
over KITTI's (the anchor sizes, KITTI's means), keeping the box on the ground: the "output
transformation" of Wang et al., CVPR 2020 ("Train in Germany, Test in the USA"). It uses one
statistic of the target data (mean sizes from its annotations), not its labels per object;
results with it are reported separately.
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

from perceptnet.data.nuscenes_dataset import NuScenesDataset  # noqa: E402
from perceptnet.evaluation.kitti_eval import format_kitti_results, kitti_eval  # noqa: E402
from perceptnet.evaluation.nuscenes_metrics import nuscenes_eval  # noqa: E402
from perceptnet.evaluation.runner import predict_dataset  # noqa: E402
from perceptnet.models.builder import build_perceptnet  # noqa: E402
from perceptnet.utils import get_device  # noqa: E402


def size_ratios(ds, anchor_sizes, classes) -> np.ndarray:
    """``(num_classes, 3)`` mean (length, width, height) of the dataset's labelled objects of each
    class over the KITTI means (the anchor sizes)."""
    dims = {c: [] for c in classes}
    for token in ds.frame_ids:
        a = ds.get_annotation(token)
        for name, box in zip(a["name"], a["boxes_lidar"]):
            dims[name].append(box[3:6])
    return np.array([np.mean(dims[c], axis=0) / np.asarray(anchor_sizes[i], dtype=np.float64) if dims[c]
                     else np.ones(3) for i, c in enumerate(classes)])


def rescale(predict, ratios: np.ndarray):
    """Wrap a predict function: scale each box's size by its class's ratio, bottom face fixed."""
    import torch

    def wrapped(sample):
        out = dict(predict(sample))
        boxes = out["boxes"].clone()
        if len(boxes):
            r = torch.as_tensor(ratios, dtype=boxes.dtype, device=boxes.device)[out["labels"].long()]
            bottom = boxes[:, 2] - boxes[:, 5] / 2
            boxes[:, 3:6] = boxes[:, 3:6] * r
            boxes[:, 2] = bottom + boxes[:, 5] / 2
        out["boxes"] = boxes
        return out
    return wrapped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True, help="nuScenes root (with <version>/, samples/, sweeps/)")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--scenes", nargs="+", default=None, help="scene names (default: all)")
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", required=True)
    p.add_argument("--fusion-checkpoint", default=None)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--modalities", nargs="+", default=None, choices=["lidar_only", "fusion"])
    p.add_argument("--sweeps", type=int, default=1, help="LiDAR sweeps per frame (1 = keyframe only)")
    p.add_argument("--align-height", action="store_true", help="move the cloud to KITTI's sensor height")
    p.add_argument("--size-adapt", action="store_true",
                   help="scale predicted boxes by the nuScenes / KITTI mean-size ratio of their class")
    p.add_argument("--iou-thresholds", nargs="+", default=None, metavar="CLASS=IOU")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(REPO / "outputs" / "eval" / "nuscenes.json"))
    args = p.parse_args(argv)

    lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
    fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
    classes = tuple(lcfg["dataset"]["classes"])
    modalities = args.modalities or (["lidar_only", "fusion"] if args.fusion_checkpoint else ["lidar_only"])
    min_overlaps = lcfg.get("eval", {}).get("iou_thresholds")
    if args.iou_thresholds:
        min_overlaps = {**(min_overlaps or {}),
                        **{k: float(v) for k, v in (t.split("=", 1) for t in args.iou_thresholds)}}
    device = get_device(args.device)
    fusion = "fusion" in modalities
    model = build_perceptnet(lcfg, fcfg if fusion else None, args.lidar_checkpoint,
                             args.fusion_checkpoint if fusion else None, use_camera=fusion,
                             camera_weights=args.camera_weights, device=device)
    ds = NuScenesDataset(args.root, args.version, scenes=args.scenes, classes=classes, sweeps=args.sweeps,
                         align_height=args.align_height, load_image=fusion)
    setting = (f"{args.sweeps} sweep{'s' if args.sweeps > 1 else ''}" + (", height aligned" if args.align_height else "")
               + (", sizes adapted" if args.size_adapt else ""))
    print(f"nuScenes {args.version}: {len(ds)} frames, {setting}; {modalities}", flush=True)

    fns = {"lidar_only": lambda s: model.predict(s["points"].to(device), modality="lidar_only"),
           "fusion": lambda s: model.predict(s["points"].to(device), s["image"], s["calib"], modality="fusion",
                                             image_shape=s["image_shape"])}
    ratios = None
    if args.size_adapt:
        ratios = size_ratios(ds, lcfg["model"]["anchor_sizes"], classes)
        print("size ratios nuScenes / KITTI (l, w, h): " + ", ".join(
            f"{c} {r[0]:.2f} {r[1]:.2f} {r[2]:.2f}" for c, r in zip(classes, ratios)), flush=True)
        fns = {k: rescale(f, ratios) for k, f in fns.items()}
    results, nusc, gt_counts = {}, {}, None
    for mod in modalities:
        gt, dt, timing = predict_dataset(fns[mod], ds, classes, num_workers=args.workers, log_every=100)
        res = kitti_eval(gt, dt, classes=classes, min_overlaps=min_overlaps, interpolation="official")
        results[mod], nusc[mod] = res, nuscenes_eval(gt, dt, classes)
        if gt_counts is None:
            gt_counts = {c: res["3d"][c]["moderate"]["num_gt"] for c in classes}
        print(f"\n=== {mod} ({timing['mean_ms']:.0f} ms/frame)\n{format_kitti_results(res, 'R40')}", flush=True)
    for mod, res in results.items():
        aps = [res["3d"][c]["moderate"]["R40"] for c in classes]
        print(f"{mod}: Moderate 3D AP (R40) " + " / ".join(f"{a:.2f}" for a in aps) + f", mAP {np.mean(aps):.2f}")
        n = nusc[mod]
        print(f"{mod}: nuScenes metrics: " + ", ".join(f"{c} AP {v['mAP']:.1f}" for c, v in n["classes"].items())
              + ", ".join([""] + [f"{k} {v:.2f}" for k, v in n["summary"].items()]))
    print(f"Moderate GT objects: {gt_counts}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "dataset": f"nuScenes {args.version}", "frames": len(ds), "sweeps": args.sweeps,
        "align_height": args.align_height, "size_adapt": args.size_adapt,
        "size_ratios": None if ratios is None else {c: [round(float(v), 4) for v in r] for c, r in zip(classes, ratios)},
        "iou_thresholds": min_overlaps, "moderate_gt": gt_counts,
        "results": results, "nuscenes_metrics": nusc,
        "checkpoints": {"lidar": Path(args.lidar_checkpoint).name,
                        "fusion": Path(args.fusion_checkpoint).name if args.fusion_checkpoint else None},
    }, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
