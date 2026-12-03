#!/usr/bin/env python
"""Run detector + AB3DMOT over KITTI tracking sequences and report 3D MOT metrics.

    python scripts/track.py --root data/kitti_tracking --lidar-checkpoint checkpoints/pointpillars/pointpillars.pth
    python scripts/track.py ... --fusion-checkpoint checkpoints/fusion/fusion_head.pth   # fused detections
    python scripts/track.py ... --oracle            # GT boxes as detections: tracker/metric plumbing check

One tracker per class (as in AB3DMOT): a pedestrian detection never extends a car
track. Tracks are ego-motion compensated with the OXTS poses when
``training/oxts`` is present (``--no-ego-motion`` to disable). Default sequences are
AB3DMOT's validation split; metrics follow AB3DMOT's KITTI 3D MOT protocol
(:mod:`perceptnet.evaluation.kitti_mot`: 3D IoU >= 0.25, KITTI ignore rules,
sAMOTA / AMOTA / AMOTP plus MOTA, MOTP, IDS, FRAG at the best track-score threshold).
Every image frame is evaluated; frames without a Velodyne scan get no detections.
``--save-dir`` writes KITTI tracking-format results (``<seq>.txt``) for AB3DMOT's
own ``evaluate.py``.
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

from perceptnet.data.kitti_tracking import AB3DMOT_VAL_SEQS, KittiTrackingSequence  # noqa: E402
from perceptnet.evaluation.kitti_mot import eval_kitti_mot, format_mot_table, write_kitti_tracking_file  # noqa: E402
from perceptnet.models.fusion import boxes_lidar_to_image_rois  # noqa: E402
from perceptnet.tracking.tracker import Tracker  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")
ID_STRIDE = 100000          # track ids are per class; offset them to keep them unique per frame


def run_sequence(seq: KittiTrackingSequence, detect, classes, tracker_kwargs, ego_motion: bool = True) -> list:
    """Track one sequence; returns per-frame tracker output (all classes) in the
    format :func:`eval_kitti_mot` takes: ``ids, types, bbox, boxes, scores``."""
    trackers = {c: Tracker(**tracker_kwargs) for c in classes}
    shape = seq.image_shape()
    frames, prev = [], None
    for frame in seq.frames:
        empty = {"boxes": np.zeros((0, 7)), "scores": np.zeros(0), "names": np.zeros(0, dtype=object)}
        det = detect(seq, frame) if seq.has_points(frame) else empty     # {boxes, scores, names}
        T = seq.ego_motion(prev, frame) if (ego_motion and prev is not None) else None
        ids, types, boxes, scores = [], [], [], []
        for k, c in enumerate(classes):
            m = det["names"] == c
            tracks = trackers[c].update(det["boxes"][m], det["scores"][m], np.zeros(int(m.sum()), dtype=int),
                                        ego_transform=T)
            ids += [k * ID_STRIDE + t.id for t in tracks]
            types += [c.lower()] * len(tracks)
            boxes += [t.box for t in tracks]
            scores += [t.score for t in tracks]
        boxes = np.array(boxes, dtype=np.float64).reshape(-1, 7)
        bbox, _ = boxes_lidar_to_image_rois(boxes, seq.calib, shape)
        frames.append({"ids": np.array(ids, dtype=np.int64), "types": np.array(types, dtype=object),
                       "boxes": boxes, "bbox": bbox.reshape(-1, 4), "scores": np.array(scores, dtype=np.float64)})
        prev = frame
    return frames


def main(argv=None):
    p = argparse.ArgumentParser(description="KITTI tracking with AB3DMOT")
    p.add_argument("--root", default="data/kitti_tracking")
    p.add_argument("--seqs", nargs="+", default=list(AB3DMOT_VAL_SEQS))
    p.add_argument("--classes", nargs="+", default=list(CLASSES))
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", default=None)
    p.add_argument("--fusion-checkpoint", default=None)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--score-threshold", type=float, default=0.1, help="detections fed to the tracker")
    p.add_argument("--track-iou", type=float, default=0.1, help="tracker association gate (3D IoU)")
    p.add_argument("--max-age", type=int, default=3)
    p.add_argument("--min-hits", type=int, default=1)
    p.add_argument("--eval-iou", type=float, default=0.25, help="3D IoU for a GT-track match (AB3DMOT: 0.25)")
    p.add_argument("--no-ego-motion", action="store_true", help="track in the sensor frame (no OXTS compensation)")
    p.add_argument("--oracle", action="store_true", help="use GT boxes as detections")
    p.add_argument("--out", default=str(REPO / "outputs" / "tracking" / "val.json"))
    p.add_argument("--save-dir", default=None, help="write KITTI tracking-format results <seq>.txt here")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    classes = tuple(args.classes)

    if args.oracle:
        def detect(seq, frame):
            g = seq.gt(frame, classes)
            return {"boxes": g["boxes"], "scores": np.ones(len(g["ids"])), "names": g["names"]}
    else:
        import torch

        from perceptnet.data.kitti_dataset import read_image_shape
        from perceptnet.models.builder import build_perceptnet
        from perceptnet.ros2.conversions import rgb_to_tensor
        from perceptnet.utils import get_device

        device = get_device(args.device)
        lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
        fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
        fusion = args.fusion_checkpoint is not None
        model = build_perceptnet(lcfg, fcfg if fusion else None, args.lidar_checkpoint, args.fusion_checkpoint,
                                 use_camera=fusion, camera_weights=args.camera_weights, device=device)
        names = np.array(lcfg["dataset"]["classes"], dtype=object)

        def detect(seq, frame):
            pts = torch.from_numpy(seq.points(frame)).to(device)
            if fusion:
                import cv2

                rgb = cv2.cvtColor(cv2.imread(str(seq.image_path(frame))), cv2.COLOR_BGR2RGB)
                out = model.predict(pts, rgb_to_tensor(rgb), seq.calib, modality="fusion", image_shape=rgb.shape[:2])
            else:
                out = model.predict(pts, modality="lidar_only")
            keep = (out["scores"] >= args.score_threshold).cpu().numpy()
            return {"boxes": out["boxes"].cpu().numpy()[keep], "scores": out["scores"].cpu().numpy()[keep],
                    "names": names[out["labels"].cpu().numpy()[keep]]}

    tracker_kwargs = {"iou_threshold": args.track_iou, "max_age": args.max_age, "min_hits": args.min_hits}
    gt_seqs, trk_seqs, ego_used = [], [], []
    for s in args.seqs:
        seq = KittiTrackingSequence(args.root, s)
        ego = not args.no_ego_motion and seq.poses is not None
        frames = run_sequence(seq, detect, classes, tracker_kwargs, ego_motion=ego)
        gt_seqs.append([seq.annotations(f) for f in seq.frames])
        trk_seqs.append(frames)
        ego_used.append(ego)
        if args.save_dir:
            write_kitti_tracking_file(Path(args.save_dir) / f"{seq.seq}.txt", frames, seq.calib)
        print(f"sequence {seq.seq}: {len(seq)} frames ({len(seq.lidar_frames)} with LiDAR), "
              f"ego-motion {'on' if ego else 'off'}")

    summary = {c: eval_kitti_mot(gt_seqs, trk_seqs, c.lower(), min_overlap=args.eval_iou) for c in classes}
    print("\n" + format_mot_table(summary))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "protocol": f"AB3DMOT KITTI 3D MOT (3D IoU >= {args.eval_iou})",
        "sequences": args.seqs, "oracle": args.oracle, "ego_motion": all(ego_used),
        "detector": None if args.oracle else {"lidar_checkpoint": args.lidar_checkpoint,
                                              "fusion_checkpoint": args.fusion_checkpoint,
                                              "score_threshold": args.score_threshold},
        "tracker": tracker_kwargs, "summary": summary}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
