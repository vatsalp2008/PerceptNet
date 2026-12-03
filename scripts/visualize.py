#!/usr/bin/env python
"""Render frames: camera image with projected 3D boxes + bird's-eye view.

    python scripts/visualize.py                                      # fixture, ground truth only
    python scripts/visualize.py --data-root data/kitti --split val --frames 0 10 20 \\
        --lidar-checkpoint checkpoints/pointpillars/pointpillars.pth   # GT vs predictions

Ground truth is drawn in white on the image and black in BEV; predictions are colored by
class (Car green, Pedestrian orange, Cyclist blue) with their scores in BEV. One PNG per
frame in ``--out-dir``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_dataset import KITTIDataset, read_split  # noqa: E402
from perceptnet.visualization.image_viz import _to_bgr_uint8, draw_projected_boxes_3d  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "mini_kitti"
FIXTURE_PC_RANGE = (0.0, -12.8, -3.0, 32.0, 12.8, 1.0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default=str(FIXTURE))
    p.add_argument("--split", default=None, help="split name/file (default: every frame on disk)")
    p.add_argument("--frames", type=int, nargs="+", default=[0], help="indices into the split")
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", default=None)
    p.add_argument("--fusion-checkpoint", default=None)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--score-threshold", type=float, default=0.3)
    p.add_argument("--out-dir", default=str(REPO / "outputs" / "viz"))
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from perceptnet.visualization.bev_viz import plot_bev

    lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
    fixture = Path(args.data_root).resolve() == FIXTURE.resolve()
    ids = read_split(args.split) if args.split else None
    ds = KITTIDataset(args.data_root, "training", classes=lcfg["dataset"]["classes"], frame_ids=ids)
    model = None
    if args.lidar_checkpoint:
        from perceptnet.models.builder import build_perceptnet
        from perceptnet.utils import get_device

        device = get_device(args.device)
        fcfg = yaml.safe_load(Path(args.fusion_config).read_text()) if args.fusion_checkpoint else None
        model = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint,
                                 use_camera=fcfg is not None, camera_weights=args.camera_weights, device=device,
                                 lidar_overrides={"pc_range": FIXTURE_PC_RANGE} if fixture else None)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x0, y0, _, x1, y1, _ = FIXTURE_PC_RANGE if fixture else lcfg["model"]["pc_range"]

    for idx in args.frames:
        s = ds[idx]
        gt = s["boxes_3d"].numpy()
        img = draw_projected_boxes_3d(_to_bgr_uint8(s["image"]), gt, s["calib"], color=(255, 255, 255), thickness=2)
        pred = labels = scores = None
        title = f"frame {s['frame_id']}  GT={len(gt)}"
        if model is not None:
            pts = s["points"].to(model.device)
            out = (model.predict(pts, s["image"], s["calib"], modality="fusion", image_shape=s["image_shape"])
                   if args.fusion_checkpoint else model.predict(pts, modality="lidar_only"))
            keep = (out["scores"] >= args.score_threshold).cpu().numpy()
            pred = out["boxes"].cpu().numpy()[keep]
            labels = out["labels"].cpu().numpy()[keep]
            scores = out["scores"].cpu().numpy()[keep]
            img = draw_projected_boxes_3d(img, pred, s["calib"], labels=labels, thickness=2)
            title += f"  pred={len(pred)} (score>={args.score_threshold})  [{out['modality']}]"
        fig, (a_img, a_bev) = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [2.4, 1]})
        a_img.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        a_img.axis("off")
        a_img.set_title(title, fontsize=9)
        plot_bev(a_bev, s["points"].numpy(), gt, pred, labels, scores, x_range=(x0, x1), y_range=(y0, y1))
        fig.tight_layout()
        path = out_dir / f"{s['frame_id']}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
