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

``--profile`` takes per-class tracker settings from ``configs/tracking.yaml`` (default: the
spec's, also given by ``--track-iou`` / ``--max-age`` / ``--min-hits``). ``--det-cache DIR``
stores each sequence's detections the first time and reuses them afterwards, so tracker
settings can be compared without the GPU (``scripts/tune_tracker.py``). ``--seqs`` takes
sequence ids, ``val`` (AB3DMOT's, the default) or ``tune`` (the other ten, ADR-009). With a fusion
head each class's tracker takes what the head's ``tracker_input`` says (the published detections,
or the head's plain re-scoring: ``configs/fusion.yaml``, plan A4b). Scoring
the val sequences is a final model's one evaluation: it needs ``--final --reason`` and is logged
in the val ledger, as for KITTI val frames.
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

from perceptnet.data.kitti_tracking import AB3DMOT_VAL_SEQS, TUNING_SEQS, KittiTrackingSequence  # noqa: E402
from perceptnet.evaluation.protocol import check_val_sequences  # noqa: E402
from perceptnet.evaluation.kitti_mot import eval_kitti_mot, format_mot_table, write_kitti_tracking_file  # noqa: E402
from perceptnet.models.fusion import boxes_lidar_to_image_rois  # noqa: E402
from perceptnet.tracking.tracker import DEFAULT_BACKEND, Tracker, TrackerConfig, load_tracking_profile  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")
ID_STRIDE = 100000          # track ids are per class; offset them to keep them unique per frame


SEQ_SETS = {"val": AB3DMOT_VAL_SEQS, "tune": TUNING_SEQS}


def expand_seqs(names) -> list:
    """Sequence ids from ids and set names (``val``, ``tune``)."""
    out = []
    for n in names:
        out += list(SEQ_SETS.get(n, [n]))
    return out


def run_sequence(seq: KittiTrackingSequence, detect, classes, tracker_kwargs, ego_motion: bool = True,
                 backend=None) -> list:
    """Track one sequence; returns per-frame tracker output (all classes) in the
    format :func:`eval_kitti_mot` takes: ``ids, types, bbox, boxes, scores``, plus each track's
    ``hits`` (associated detections so far, for live publishing rules). ``tracker_kwargs``:
    :class:`Tracker` arguments for every class, or ``{class: TrackerConfig}``; ``backend``: the
    trackers' implementation (``reference`` or ``batched``, the same tracks)."""
    trackers = {c: Tracker(config=tracker_kwargs[c], backend=backend) if isinstance(tracker_kwargs.get(c), TrackerConfig)
                else Tracker(**tracker_kwargs, backend=backend) for c in classes}
    shape = seq.image_shape()
    frames, prev = [], None
    for frame in seq.frames:
        empty = {"boxes": np.zeros((0, 7)), "scores": np.zeros(0), "names": np.zeros(0, dtype=object)}
        det = detect(seq, frame) if seq.has_points(frame) else empty     # {boxes, scores, names}
        T = seq.ego_motion(prev, frame) if (ego_motion and prev is not None) else None
        ids, types, boxes, scores, hits = [], [], [], [], []
        for k, c in enumerate(classes):
            m = det["names"] == c
            tracks = trackers[c].update(det["boxes"][m], det["scores"][m], np.zeros(int(m.sum()), dtype=int),
                                        ego_transform=T)
            ids += [k * ID_STRIDE + t.id for t in tracks]
            types += [c.lower()] * len(tracks)
            boxes += [t.box for t in tracks]
            scores += [t.score for t in tracks]
            hits += [t.hits for t in tracks]
        boxes = np.array(boxes, dtype=np.float64).reshape(-1, 7)
        bbox, _ = boxes_lidar_to_image_rois(boxes, seq.calib, shape)
        frames.append({"ids": np.array(ids, dtype=np.int64), "types": np.array(types, dtype=object),
                       "boxes": boxes, "bbox": bbox.reshape(-1, 4), "scores": np.array(scores, dtype=np.float64),
                       "hits": np.array(hits, dtype=np.int64)})
        prev = frame
    return frames


def main(argv=None):
    p = argparse.ArgumentParser(description="KITTI tracking with AB3DMOT")
    p.add_argument("--root", default="data/kitti_tracking")
    p.add_argument("--seqs", nargs="+", default=["val"], help="sequence ids, 'val' or 'tune'")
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
    p.add_argument("--profile", default=None, help="per-class settings from --tracking-config (e.g. spec, tuned)")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--det-cache", default=None,
                   help="directory of cached detections per sequence: written when missing, read otherwise")
    p.add_argument("--eval-iou", type=float, default=0.25, help="3D IoU for a GT-track match (AB3DMOT: 0.25)")
    p.add_argument("--no-ego-motion", action="store_true", help="track in the sensor frame (no OXTS compensation)")
    p.add_argument("--tracker-backend", choices=["reference", "batched"], default=None,
                   help="the trackers' implementation (the same tracks; batched does each frame on arrays)")
    p.add_argument("--oracle", action="store_true", help="use GT boxes as detections")
    p.add_argument("--out", default=str(REPO / "outputs" / "tracking" / "val.json"))
    p.add_argument("--save-dir", default=None, help="write KITTI tracking-format results <seq>.txt here")
    p.add_argument("--device", default="auto")
    p.add_argument("--final", action="store_true",
                   help="scoring AB3DMOT's val sequences: a final model's one evaluation (ADR-009)")
    p.add_argument("--reason", default=None, help="with --final: why val is used (goes into the val ledger)")
    args = p.parse_args(argv)
    classes = tuple(args.classes)
    args.seqs = expand_seqs(args.seqs)
    check_val_sequences(args.seqs, AB3DMOT_VAL_SEQS, args.final, args.reason, "track", REPO,
                        record={"lidar_checkpoint": None if args.oracle else args.lidar_checkpoint,
                                "fusion_checkpoint": None if args.oracle else args.fusion_checkpoint,
                                "tracking_profile": args.profile, "oracle": args.oracle})
    model_detect = None
    tracker_input = {}

    if args.oracle:
        def detect(seq, frame):
            g = seq.gt(frame, classes)
            return {"boxes": g["boxes"], "scores": np.ones(len(g["ids"])), "names": g["names"]}
    else:
        import torch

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
                out = model.tracker_detections(out)      # per class, the detections or the head's plain scores
            else:
                out = model.predict(pts, modality="lidar_only")
            keep = (out["scores"] >= args.score_threshold).cpu().numpy()
            return {"boxes": out["boxes"].cpu().numpy()[keep], "scores": out["scores"].cpu().numpy()[keep],
                    "names": names[out["labels"].cpu().numpy()[keep]]}

        model_detect = detect
        tracker_input = {str(names[c]): src for c, src in (getattr(model, "tracker_input", None) or {}).items()}

    if args.profile:
        tracker_kwargs = load_tracking_profile(args.tracking_config, args.profile, classes)
    else:
        tracker_kwargs = {"iou_threshold": args.track_iou, "max_age": args.max_age, "min_hits": args.min_hits}
    gt_seqs, trk_seqs, ego_used = [], [], []
    for s in args.seqs:
        seq = KittiTrackingSequence(args.root, s)
        ego = not args.no_ego_motion and seq.poses is not None
        seq_detect = detect
        if args.det_cache and not args.oracle:
            seq_detect = cached_detections(Path(args.det_cache) / f"{seq.seq}.npz", seq, model_detect, classes)
        frames = run_sequence(seq, seq_detect, classes, tracker_kwargs, ego_motion=ego, backend=args.tracker_backend)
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
                                              "score_threshold": args.score_threshold,
                                              "tracker_input": tracker_input or "detections"},
        "tracker": ({c: cfg.to_dict() for c, cfg in tracker_kwargs.items()} if args.profile else tracker_kwargs),
        "tracking_profile": args.profile, "tracker_backend": args.tracker_backend or DEFAULT_BACKEND,
        "summary": summary}, indent=2))
    print(f"wrote {out}")


def cached_detections(path: Path, seq: KittiTrackingSequence, detect, classes):
    """A ``detect(seq, frame)`` that reads ``path`` (one sequence's detections: boxes, scores,
    class names and frame per detection), running ``detect`` once to write it when missing."""
    if not path.exists():
        if detect is None:
            raise FileNotFoundError(f"{path} missing and no detector to fill it")
        rows = [(f, detect(seq, f)) for f in seq.frames if seq.has_points(f)]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, frame=np.concatenate([np.full(len(d["scores"]), f) for f, d in rows] or [np.zeros(0, int)]),
            boxes=np.concatenate([d["boxes"] for _, d in rows] or [np.zeros((0, 7))]).reshape(-1, 7),
            scores=np.concatenate([d["scores"] for _, d in rows] or [np.zeros(0)]),
            names=np.concatenate([np.asarray(d["names"], dtype="U16") for _, d in rows] or [np.zeros(0, "U16")]))
    data = np.load(path)
    by_frame = {}
    for i, f in enumerate(data["frame"]):
        by_frame.setdefault(int(f), []).append(i)

    def detect_cached(seq_, frame):
        idx = np.asarray(by_frame.get(int(frame), []), dtype=int)
        return {"boxes": data["boxes"][idx].reshape(-1, 7), "scores": data["scores"][idx],
                "names": data["names"][idx].astype(object)}

    return detect_cached


if __name__ == "__main__":
    main()
