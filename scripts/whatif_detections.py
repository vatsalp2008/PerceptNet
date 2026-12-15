#!/usr/bin/env python
"""Detections of a KITTI tracking drive with a sensor degraded, for the web viewer's what-if views.

    python scripts/whatif_detections.py --root data/kitti_tracking --seq 0015 \\
        --lidar-checkpoint checkpoints/pointpillars/pointpillars.pth \\
        --fusion-checkpoint checkpoints/fusion/fusion_head.pth \\
        --camera-weights checkpoints/camera/yolov8m_kitti.pt \\
        --scenarios lidar_drop_50 lidar_drop_90 camera_off lidar_off --out outputs/tracking/runs/whatif

Each scenario writes ``<out>/<scenario>/<seq>.npz`` in ``scripts/track.py``'s ``--det-cache``
format, from the detector ``track.py`` runs: the fusion model's tracker detections, scores
from 0.1 up.

* ``lidar_drop_50`` / ``lidar_drop_90``: that share of each scan's points removed, seeded per
  frame as in the robustness study (``perceptnet.evaluation.robustness_study``);
* ``camera_off``: no image, so the head zero-fills its image features (ADR-006);
* ``lidar_off``: no scan, so the model falls back to the camera alone;
* ``full``: nothing removed. Use it to check the setup against a ``track.py`` cache.

``scripts/export_web_scene.py --extra-set NAME=DIR`` turns them into track sets. Nothing here is
scored: these runs draw pictures, and val sequences are scored once per final model (ADR-009).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_tracking import KittiTrackingSequence  # noqa: E402
from perceptnet.evaluation.robustness_study import _frame_rng, drop_lidar_points  # noqa: E402

SCENARIOS = {
    "full": {"drop": 0.0, "image": True, "lidar": True},
    "lidar_drop_50": {"drop": 0.5, "image": True, "lidar": True},
    "lidar_drop_90": {"drop": 0.9, "image": True, "lidar": True},
    "camera_off": {"drop": 0.0, "image": False, "lidar": True},
    "lidar_off": {"drop": 0.0, "image": True, "lidar": False},
}


def scenario_points(points: np.ndarray, scenario: str, seq_id: str, frame: int, seed: int = 0) -> np.ndarray:
    """The scan a scenario's detector sees: all of it, a seeded share of it, or none."""
    s = SCENARIOS[scenario]
    if not s["lidar"]:
        return points[:0]
    return drop_lidar_points(points, s["drop"], _frame_rng(seed, f"{seq_id}/{frame}")) if s["drop"] else points


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/kitti_tracking")
    p.add_argument("--seq", default="0015")
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", required=True)
    p.add_argument("--fusion-checkpoint", required=True)
    p.add_argument("--camera-weights", required=True)
    p.add_argument("--scenarios", nargs="+", default=["lidar_drop_50", "lidar_drop_90", "camera_off", "lidar_off"],
                   choices=sorted(SCENARIOS))
    p.add_argument("--score-threshold", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=0, help="only the first N frames (0: all)")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    import cv2
    import torch

    from perceptnet.models.builder import build_perceptnet
    from perceptnet.ros2.conversions import rgb_to_tensor
    from perceptnet.utils import get_device

    device = get_device(args.device)
    lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
    fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
    model = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint, use_camera=True,
                             camera_weights=args.camera_weights, device=device)
    names = np.array(lcfg["dataset"]["classes"], dtype="U16")
    seq = KittiTrackingSequence(args.root, args.seq)
    frames = [f for f in seq.frames if seq.has_points(f)]
    frames = frames[: args.frames] if args.frames else frames

    for scenario in args.scenarios:
        s = SCENARIOS[scenario]
        rows, t0 = [], time.perf_counter()
        for f in frames:
            pts = scenario_points(seq.points(f), scenario, seq.seq, f, args.seed)
            rgb = cv2.cvtColor(cv2.imread(str(seq.image_path(f))), cv2.COLOR_BGR2RGB) if s["image"] else None
            with torch.no_grad():
                out = model.predict(torch.from_numpy(np.ascontiguousarray(pts)).to(device) if len(pts) else None,
                                    rgb_to_tensor(rgb) if rgb is not None else None, seq.calib, modality="fusion",
                                    image_shape=rgb.shape[:2] if rgb is not None else None)
                out = model.tracker_detections(out)
            keep = (out["scores"] >= args.score_threshold).cpu().numpy()
            rows.append((f, out["boxes"].cpu().numpy()[keep].reshape(-1, 7), out["scores"].cpu().numpy()[keep],
                         names[out["labels"].cpu().numpy()[keep]]))
        path = Path(args.out) / scenario / f"{seq.seq}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, frame=np.concatenate([np.full(len(r[2]), r[0]) for r in rows] or [np.zeros(0, int)]),
            boxes=np.concatenate([r[1] for r in rows] or [np.zeros((0, 7))]),
            scores=np.concatenate([r[2] for r in rows] or [np.zeros(0)]),
            names=np.concatenate([r[3] for r in rows] or [np.zeros(0, "U16")]))
        dt = time.perf_counter() - t0
        print(f"{scenario}: {len(frames)} frames, {sum(len(r[2]) for r in rows)} detections, "
              f"{dt / max(len(frames), 1):.2f} s per frame -> {path}")


if __name__ == "__main__":
    main()
