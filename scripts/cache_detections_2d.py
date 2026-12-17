#!/usr/bin/env python
"""Cache a camera's 2D detections for box painting (plan A8, ``perceptnet/data/painting.py``).

    # dev, painted by the camera fine-tuned on train_core (it never saw dev):
    python scripts/cache_detections_2d.py --data-root data/kitti --split dev \\
        --camera runs/camera/kitti_yolov8m_core/weights/last.pt --camera-split train_core \\
        --out data/kitti/detections_2d/dev_core.npz
    # train_core, cross-fitted: each frame by the camera fine-tuned on the other fold
    python scripts/cache_detections_2d.py --data-root data/kitti --split train_core \\
        --camera-folds .../kitti_yolov8m_core_f0/weights/last.pt .../kitti_yolov8m_core_f1/weights/last.pt \\
        --fold-splits train_core_fold0 train_core_fold1 --out data/kitti/detections_2d/train_core_xfit.npz

Detections come from the camera network's own pass on the image padded at the bottom and right
(:meth:`CameraBranch.detections_from_tensor`), the pass the fusion head's features come from, so the
ROS node can paint without a second camera pass. They are kept from ``--conf`` (0.05); painting
ignores boxes below its own ``painting.min_score``. The cache records which camera (file name and
SHA-256, and the frames it was fine-tuned on) produced each frame.

The script refuses to paint a frame with a camera that was fine-tuned on it: that camera memorized
the image and would paint it more cleanly than any new drive.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.drive_split import cross_fit  # noqa: E402
from perceptnet.data.kitti_dataset import DEFAULT_CLASSES, read_split  # noqa: E402
from perceptnet.data.painting import DetectionCache  # noqa: E402
from perceptnet.weights import file_sha256  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "mini_kitti"


class _Images(torch.utils.data.Dataset):
    """``(frame_id, (3, H, W) float image in [0, 1])``, read in DataLoader workers."""

    def __init__(self, image_dir: Path, frame_ids):
        self.image_dir, self.frame_ids = image_dir, list(frame_ids)

    def __len__(self):
        return len(self.frame_ids)

    def __getitem__(self, i):
        import cv2

        fid = self.frame_ids[i]
        bgr = cv2.imread(str(self.image_dir / f"{fid}.png"))
        if bgr is None:
            raise FileNotFoundError(self.image_dir / f"{fid}.png")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return fid, torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default=None)
    p.add_argument("--split", default=None, help="frames to cache (split name or file)")
    p.add_argument("--camera", default=None, help="one camera for every frame")
    p.add_argument("--camera-split", default=None,
                   help="with --camera: the split it was fine-tuned on (no frame of --split may lie in it)")
    p.add_argument("--camera-folds", nargs=2, default=None, metavar=("W0", "W1"),
                   help="cross-fitting: cameras fine-tuned on --fold-splits S0 and S1")
    p.add_argument("--fold-splits", nargs=2, default=None, metavar=("S0", "S1"))
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke", action="store_true", help="the fixture's frames (--camera-split not needed)")
    return p.parse_args(argv)


def assign_cameras(args, frame_ids):
    """``(frame -> camera index, [camera descriptions])``, refusing any frame a camera trained on."""
    if bool(args.camera) == bool(args.camera_folds):
        raise SystemExit("give either --camera or --camera-folds")
    if args.camera:
        if args.camera_split is None and not args.smoke:
            raise SystemExit("--camera needs --camera-split: the frames it was fine-tuned on")
        trained = set(read_split(args.camera_split)) if args.camera_split else set()
        seen = sorted(trained & set(frame_ids))
        if seen:
            raise SystemExit(f"{len(seen)} frames of the split were in the camera's own training split "
                             f"{args.camera_split}, e.g. {seen[:3]}: it memorized them")
        cams = [{"weights": Path(args.camera).name, "path": args.camera, "trained_on": args.camera_split}]
        return {f: 0 for f in frame_ids}, cams
    if not args.fold_splits:
        raise SystemExit("--camera-folds needs --fold-splits")
    folds = [read_split(s) for s in args.fold_splits]
    route = cross_fit(folds, [0, 1], frame_ids)
    cams = [{"weights": Path(w).name, "path": w, "trained_on": s} for w, s in zip(args.camera_folds, args.fold_splits)]
    return {f: route[f] for f in frame_ids}, cams


def main(argv=None):
    args = parse_args(argv)
    from perceptnet.models.camera_branch import CameraBranch
    from perceptnet.models.mono3d import map_class_names
    from perceptnet.utils import get_device

    root = Path(str(FIXTURE) if args.smoke else (args.data_root or "data/kitti"))
    image_dir = root / "training" / "image_2"
    if args.smoke:
        frame_ids = sorted(p.stem for p in image_dir.glob("*.png"))
    else:
        if not args.split:
            raise SystemExit("--split is required (except with --smoke)")
        frame_ids = read_split(args.split)
    camera_of, cams = assign_cameras(args, frame_ids)
    device = str(get_device(args.device))
    branches = []
    for c in cams:
        path = c.pop("path")
        cam = CameraBranch(path, device=device)
        c["sha256"] = file_sha256(path) if Path(path).is_file() else None
        c["class_ids"] = map_class_names([cam.yolo.names[i] for i in sorted(cam.yolo.names)]).tolist()
        branches.append(cam)
    print(f"caching 2D detections of {len(frame_ids)} frames with "
          f"{', '.join(c['weights'] + ' (trained on ' + str(c['trained_on']) + ')' for c in cams)} on {device}")

    loader = torch.utils.data.DataLoader(_Images(image_dir, frame_ids), batch_size=None, shuffle=False,
                                         num_workers=args.workers)
    frames, counts, t0 = {}, Counter(), time.time()
    for n, (fid, image) in enumerate(loader):
        k = camera_of[fid]
        det = branches[k].detections_from_tensor(image, conf=args.conf, iou=args.iou, max_det=args.max_det)
        cls = np.asarray(cams[k]["class_ids"], dtype=np.int64)[det["labels"]] if len(det["labels"]) else \
            np.zeros((0,), dtype=np.int64)
        keep = cls >= 0
        frames[fid] = {"boxes": det["boxes"][keep], "scores": det["scores"][keep], "labels": cls[keep],
                       "image_hw": tuple(image.shape[-2:]), "camera": k}
        for c, s in zip(cls[keep], det["scores"][keep]):
            if s >= 0.1:
                counts[DEFAULT_CLASSES[int(c)]] += 1
        if (n + 1) % 500 == 0:
            print(f"  {n + 1}/{len(frame_ids)} frames, {(time.time() - t0) / (n + 1) * 1000:.0f} ms/frame", flush=True)

    import ultralytics

    meta = {"classes": list(DEFAULT_CLASSES), "cameras": cams, "split": args.split or "fixture",
            "conf": args.conf, "iou": args.iou, "max_det": args.max_det, "nms": "per class",
            "decode": "one pass on the image padded to a multiple of 32 (CameraBranch.detections_from_tensor)",
            "ultralytics": ultralytics.__version__, "torch": torch.__version__}
    DetectionCache.from_frames(frames, meta).save(args.out)
    print(f"wrote {args.out}: {len(frames)} frames; boxes from 0.1 up: "
          f"{', '.join(f'{c} {counts[c]}' for c in DEFAULT_CLASSES)}")


if __name__ == "__main__":
    main()
