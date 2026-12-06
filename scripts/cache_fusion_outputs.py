#!/usr/bin/env python
"""Cache a fusion model's proposals and head outputs per robustness scenario (plan A3).

    python scripts/cache_fusion_outputs.py --data-root /path/to/kitti \\
        --lidar-checkpoint ... --fusion-checkpoint ... --split dev --out outputs/fusion_cache/h0

For every frame of the split and every scenario (full, camera dropout, 50% point dropout,
both), stores what the second stage needs to be decoded again: the LiDAR proposals (box,
score, label, class probabilities), the head's class logits and box residuals, and whether
the camera was used. ``scripts/select_fusion_policy.py`` then compares per-class fusion
policies on the CPU without running the network again. Point dropout is seeded per frame,
as in the robustness study. Scoring val needs ``--final --reason`` (ADR-009).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_dataset import KITTIDataset, read_split  # noqa: E402
from perceptnet.evaluation.protocol import check_val_use  # noqa: E402
from perceptnet.evaluation.robustness_study import default_scenarios  # noqa: E402
from perceptnet.models.builder import build_perceptnet  # noqa: E402
from perceptnet.utils import apply_overrides, get_device  # noqa: E402

SCENARIOS = ("full", "camera_dropout", "lidar_drop_50", "camera_dropout+lidar_drop_50")
KEEP = ("boxes", "scores", "labels", "class_probs")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", required=True)
    p.add_argument("--fusion-checkpoint", required=True)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--data-root", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", required=True, help="directory: one <scenario>.pt per scenario")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--final", action="store_true")
    p.add_argument("--reason", default=None)
    args = p.parse_args(argv)
    lcfg = apply_overrides(yaml.safe_load(Path(args.lidar_config).read_text()), args.set)
    fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
    ids = read_split(args.split)
    if args.max_frames:
        ids = ids[: args.max_frames]
    check_val_use(ids, args.final, args.reason, "cache_fusion_outputs", REPO,
                  {"split": args.split, "lidar_checkpoint": args.lidar_checkpoint,
                   "fusion_checkpoint": args.fusion_checkpoint})
    device = get_device()
    model = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint, use_camera=True,
                             camera_weights=args.camera_weights, device=device)
    model.class_policy, model.no_camera = None, "head"       # cache the raw head outputs
    classes = tuple(lcfg["dataset"]["classes"])
    data = KITTIDataset(args.data_root, "training", classes=classes, frame_ids=ids,
                        fov_only=lcfg["dataset"].get("fov_only", True), load_image=True)
    scenarios = {s.name: s for s in default_scenarios(fcfg.get("robustness", {}).get("seed", 0))}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.scenarios:
        frames = []
        for i in range(len(data)):
            s = scenarios[name].transform(data[i])
            with torch.no_grad():
                out = model.predict(s["points"].to(device), s["image"], s["calib"], modality="fusion",
                                    image_shape=s["image_shape"])
            rec = {"frame_id": s["frame_id"], "camera_used": bool(out["camera_used"])}
            props = out.get("proposals") or {}
            rec.update({k: props[k].detach().cpu() for k in KEEP if k in props})
            for k in ("cls_logits", "box_refine"):
                if k in out:
                    rec[k] = out[k].detach().cpu()
            frames.append(rec)
        torch.save({"scenario": name, "split": args.split, "classes": classes, "frames": frames,
                    "lidar_checkpoint": Path(args.lidar_checkpoint).name,
                    "fusion_checkpoint": Path(args.fusion_checkpoint).name}, out_dir / f"{name}.pt")
        print(f"{name}: {len(frames)} frames -> {out_dir / (name + '.pt')}", flush=True)


if __name__ == "__main__":
    main()
