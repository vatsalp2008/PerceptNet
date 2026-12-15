#!/usr/bin/env python
"""Does the ROS node publish the tracks the README's tracking numbers describe?

    python scripts/node_tracking_check.py --tracking-root data/kitti_tracking --seqs tune \\
        --lidar-checkpoint ... --fusion-checkpoint ... [--camera-weights ...] [--profile tuned]

Runs the node's per-scan code (``perceptnet/ros2/pipeline.py`` ``ScanProcessor``, fed by the KITTI
player's messages as in ``scripts/benchmark.py --node``) over KITTI tracking sequences and scores
its tracks with AB3DMOT's protocol two ways:

* **reported, threshold afterwards:** every track the trackers report, with AB3DMOT's best-MOTA
  track-score threshold picked on these sequences, as ``scripts/track.py`` scores them;
* **as published:** the tracks the node publishes (the profile's ``publish`` thresholds applied
  live, :class:`perceptnet.tracking.publish.TrackPublisher`), with no threshold on top.

The two should be close; the second is what a subscriber receives. Scoring AB3DMOT's val
sequences is a final model's evaluation (``--final --reason``, logged); use ``--seqs tune`` for
this consistency check (ADR-009).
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
sys.path.insert(0, str(REPO / "scripts"))

from perceptnet.data.kitti_tracking import AB3DMOT_VAL_SEQS, TUNING_SEQS, KittiTrackingSequence  # noqa: E402
from perceptnet.evaluation.kitti_mot import eval_kitti_mot  # noqa: E402
from perceptnet.evaluation.protocol import check_val_sequences  # noqa: E402
from perceptnet.models.fusion import boxes_lidar_to_image_rois  # noqa: E402
from perceptnet.ros2.pipeline import CLASS_NAMES, ScanProcessor, _yaw  # noqa: E402
from perceptnet.tracking.tracker import load_publish_rule, load_publish_thresholds, load_tracking_profile  # noqa: E402

SCAN_PERIOD_NS = 100_000_000


def node_tracks(model, seq, tracker_configs, conf: float) -> list:
    """Per frame of ``seq``, the tracks the node's trackers report, in ``eval_kitti_mot``'s format."""
    from perceptnet.optimization.node_benchmark import drive_messages
    from perceptnet.ros2.conversions import EgoMotion, StampBuffer

    proc = ScanProcessor(model, seq.calib, "fusion", conf=conf, images=StampBuffer(max_skew_ns=50_000_000),
                         ego=EgoMotion() if seq.poses is not None else None, sync_wait_s=0.0, draw_debug=False,
                         tracker_configs=tracker_configs)
    shape = seq.image_shape()
    frames, stamp = [], 1_000_000_000
    for frame in seq.frames:
        stamp += SCAN_PERIOD_NS
        pose, image, scan = drive_messages(seq, frame, stamp)
        if pose is not None:
            proc.ego.add(stamp, pose)
        if image is not None:
            proc.images.add(stamp, image)
            proc.image_shape = (image.height, image.width)
        res = proc.process_scan(scan) if scan is not None else None
        tracks = res.tracks if res is not None else []
        boxes = np.array([t["center"] + t["size"] + [_yaw(t["orientation"])] for t in tracks],
                         dtype=np.float64).reshape(-1, 7)
        bbox, _ = boxes_lidar_to_image_rois(boxes, seq.calib, shape)
        frames.append({"ids": np.array([t["id"] for t in tracks], dtype=np.int64),
                       "types": np.array([CLASS_NAMES[t["label"]].lower() for t in tracks], dtype=object),
                       "boxes": boxes, "bbox": bbox.reshape(-1, 4),
                       "scores": np.array([t["score"] for t in tracks], dtype=np.float64),
                       "hits": np.array([t["hits"] for t in tracks], dtype=np.int64)})
    return frames


def main(argv=None):
    import torch

    from choose_publish_thresholds import mota_as_published, publish_frames
    from perceptnet.models.builder import build_perceptnet
    from perceptnet.utils import get_device

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tracking-root", default=str(REPO / "data" / "kitti_tracking"))
    p.add_argument("--seqs", nargs="+", default=["tune"], help="sequence ids, or tune or val")
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", required=True)
    p.add_argument("--fusion-checkpoint", required=True)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--profile", default="tuned")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--conf", type=float, default=0.1, help="the node's confidence_threshold")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(REPO / "outputs" / "tracking" / "node_check.json"))
    p.add_argument("--final", action="store_true")
    p.add_argument("--reason", default=None)
    args = p.parse_args(argv)
    seqs = [s for name in args.seqs
            for s in (TUNING_SEQS if name == "tune" else AB3DMOT_VAL_SEQS if name == "val" else [name])]
    check_val_sequences(seqs, AB3DMOT_VAL_SEQS, args.final, args.reason, "node_tracking_check", REPO,
                        record={"lidar_checkpoint": args.lidar_checkpoint, "fusion_checkpoint": args.fusion_checkpoint,
                                "tracking_profile": args.profile})
    device = get_device(args.device)
    lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
    fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
    model = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint, use_camera=True,
                             camera_weights=args.camera_weights, device=device)
    configs = load_tracking_profile(args.tracking_config, args.profile, CLASS_NAMES)
    thresholds = load_publish_thresholds(args.tracking_config, args.profile, CLASS_NAMES)
    rule = load_publish_rule(args.tracking_config, args.profile)
    gts, trks = [], []
    with torch.no_grad():
        for s in seqs:
            seq = KittiTrackingSequence(args.tracking_root, s, fov_only=False)
            gts.append([seq.annotations(f) for f in seq.frames])
            trks.append(node_tracks(model, seq, configs, args.conf))
            print(f"sequence {s}: {len(seq)} frames", flush=True)
    report = {"sequences": seqs, "profile": args.profile, "conf": args.conf, "publish": thresholds,
              "publish_rule": rule, "classes": {}}
    for cls in CLASS_NAMES:
        mine = [[{k: (np.asarray(v)[fr["types"] == cls.lower()]) for k, v in fr.items()} for fr in seq_frames]
                for seq_frames in trks]
        post = eval_kitti_mot(gts, mine, cls.lower())
        thr = thresholds.get(cls)
        published = mota_as_published(gts, publish_frames(mine, thr, rule) if thr is not None else mine, cls.lower())
        report["classes"][cls] = {"mota_post_hoc": post["MOTA"], "best_threshold": post["best_threshold"],
                                  "publish_threshold": thr, "mota_published": published}
        print(f"{cls}: MOTA {100 * post['MOTA']:.2f} reported with AB3DMOT's threshold afterwards "
              f"({post['best_threshold']:.3f}); {100 * published:.2f} as published (threshold "
              f"{'none' if thr is None else (thr if isinstance(thr, dict) else f'{thr:.3f}')})", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
