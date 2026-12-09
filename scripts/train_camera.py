#!/usr/bin/env python
"""Fine-tune the YOLO v8 camera branch on KITTI 2D boxes (spec Module 2).

    python scripts/train_camera.py prepare                     # KITTI label_2 -> YOLO dataset
    python scripts/train_camera.py train --epochs 100          # fine-tune (GPU)
    python scripts/train_camera.py evaluate --weights runs/camera/kitti_yolov8m/weights/last.pt

``prepare`` writes ``<out>/{images,labels}/{train,val}`` (images are symlinks) for Car /
Pedestrian / Cyclist from two KITTI splits, by default the same 3,712 / 3,769 train / val
split as the 3D model, so the camera never sees validation frames. For model selection
(ADR-009) use ``--train-split train_core --val-split dev``: Ultralytics then watches dev
during training, never val. ``evaluate`` scores a split (default dev) with the official KITTI
2D protocol (Easy / Moderate / Hard, IoU 0.7 / 0.5 / 0.5, DontCare-aware) — the "Camera only
(2D AP)" row of the results table. Scoring val is a final model's one evaluation: it needs
``--final --reason`` and is logged in the val ledger (ADR-009), as for the 3D models. Use the last epoch's ``last.pt``: Ultralytics picks
``best.pt`` by its validation score, which would select on whatever split it watched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_dataset import KITTIDataset, load_kitti_labels, read_image_shape, read_split  # noqa: E402
from perceptnet.evaluation.kitti_eval import format_kitti_results, kitti_eval  # noqa: E402
from perceptnet.evaluation.protocol import check_val_use, short_path  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")


def prepare(root: Path, out: Path, train_split: str = "train", val_split: str = "val") -> Path:
    for split, source in (("train", train_split), ("val", val_split)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        counts = {c: 0 for c in CLASSES}
        missing = 0
        for fid in read_split(source):
            img = root / "training" / "image_2" / f"{fid}.png"
            if not img.exists():
                missing += 1
                continue
            link = out / "images" / split / f"{fid}.png"
            if not link.exists():
                os.symlink(img.resolve(), link)
            h, w = read_image_shape(img)
            lines = []
            for lbl in load_kitti_labels(root / "training" / "label_2" / f"{fid}.txt"):
                if lbl.type not in CLASSES:
                    continue
                x1, y1, x2, y2 = np.clip(lbl.bbox2d, [0, 0, 0, 0], [w, h, w, h])
                if x2 <= x1 or y2 <= y1:
                    continue
                lines.append(f"{CLASSES.index(lbl.type)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                counts[lbl.type] += 1
            (out / "labels" / split / f"{fid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"{split} ({source}): {len(read_split(source)) - missing} images ({missing} missing), "
              f"objects {counts}")
    data_yaml = out / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                                         "names": {i: c for i, c in enumerate(CLASSES)}}))
    print(f"wrote {data_yaml}")
    return data_yaml


def train(args):
    from ultralytics import YOLO

    data_yaml = Path(args.data or Path(args.root) / "yolo_kitti" / "data.yaml")
    model = YOLO(args.weights)
    # Spec: 100 epochs, batch 16, AdamW 1e-3 with cosine decay; mosaic / mixup / flips.
    model.train(data=str(data_yaml), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                optimizer="AdamW", lr0=1e-3, cos_lr=True, mosaic=1.0, mixup=0.1, fliplr=0.5,
                close_mosaic=10, workers=args.workers, project=args.project, name=args.name,
                exist_ok=True, seed=0, device=args.device)


def evaluate(args):
    from ultralytics import YOLO

    root = Path(args.root)
    ds = KITTIDataset(root, "training", frame_ids=read_split(args.split), load_image=False)
    ids = ds.frame_ids if not args.max_frames else ds.frame_ids[:: max(1, len(ds.frame_ids) // args.max_frames)]
    check_val_use(ids, args.final, args.reason, "camera_2d", REPO,
                  {"split": args.split, "camera_weights": short_path(args.weights)})
    model = YOLO(args.weights)
    names = model.names
    gt_annos, dt_annos = [], []
    for fid in ids:
        r = model.predict(str(root / "training" / "image_2" / f"{fid}.png"), imgsz=args.imgsz, conf=0.01,
                          iou=0.6, max_det=100, verbose=False, device=args.device)[0]
        b = r.boxes
        cls_names = [names[int(c)] for c in b.cls.cpu().numpy()] if b is not None else []
        keep = [i for i, n in enumerate(cls_names) if n in CLASSES]
        dt_annos.append({"name": np.array([cls_names[i] for i in keep], dtype=object),
                         "bbox": b.xyxy.cpu().numpy()[keep].reshape(-1, 4) if b is not None else np.zeros((0, 4)),
                         "score": b.conf.cpu().numpy()[keep] if b is not None else np.zeros(0),
                         "boxes_lidar": np.full((len(keep), 7), np.nan)})
        gt_annos.append(ds.get_annotation(fid))
    res = kitti_eval(gt_annos, dt_annos, classes=CLASSES, metrics=("2d",),
                     interpolation="official" if len(ids) >= 100 else "exact")
    print(format_kitti_results(res))
    out = Path(args.json) if args.json else REPO / "outputs" / "eval" / "camera_2d.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"weights": args.weights, "split": args.split, "frames": len(ids),
                               "results": res}, indent=2))
    print(f"wrote {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["prepare", "train", "evaluate"])
    p.add_argument("--root", default="data/kitti", help="KITTI root (contains training/)")
    p.add_argument("--data", default=None, help="YOLO data.yaml (default <root>/yolo_kitti/data.yaml)")
    p.add_argument("--out", default=None, help="prepare: output dir (default <root>/yolo_kitti)")
    p.add_argument("--train-split", default="train", help="prepare: split for YOLO's train set")
    p.add_argument("--val-split", default="val", help="prepare: split Ultralytics validates on")
    p.add_argument("--split", default="dev", help="evaluate: split to score")
    p.add_argument("--final", action="store_true", help="evaluate on val: a final model's one evaluation (ADR-009)")
    p.add_argument("--reason", default=None, help="with --final: why val is used (goes into the val ledger)")
    p.add_argument("--json", default=None, help="evaluate: output file (default outputs/eval/camera_2d.json)")
    p.add_argument("--weights", default="yolov8m.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=1248)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--project", default="runs/camera")
    p.add_argument("--name", default="kitti_yolov8m")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if args.command == "prepare":
        prepare(Path(args.root), Path(args.out) if args.out else Path(args.root) / "yolo_kitti",
                args.train_split, args.val_split)
    elif args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
