"""Modality robustness study — degrade one sensor, measure detection impact.

The point of this study (and the bullet it supports) is to show *graceful
degradation*: fusion should lose far less accuracy under LiDAR corruption than a
LiDAR-only model. The transforms below are pure NumPy and unit-tested; the runner
evaluates any number of models over a dataset under each scenario with the official
KITTI protocol (via :mod:`perceptnet.evaluation.runner`). Corruptions are seeded per
frame, so LiDAR-only and fusion are scored on identical inputs.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import torch


def drop_lidar_points(points: np.ndarray, drop_ratio: float, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Randomly remove a fraction of LiDAR points (simulates rain/fog/occlusion).

    Args:
        points: ``(N, C)`` point cloud.
        drop_ratio: fraction in ``[0, 1]`` of points to drop.
        rng: optional NumPy Generator for reproducibility.
    """
    if not 0.0 <= drop_ratio <= 1.0:
        raise ValueError("drop_ratio must be in [0, 1]")
    points = np.asarray(points)
    n = len(points)
    if n == 0 or drop_ratio == 0.0:
        return points
    rng = rng or np.random.default_rng()
    keep = rng.random(n) >= drop_ratio
    return points[keep]


def zero_camera_features(features: np.ndarray) -> np.ndarray:
    """Zero-fill image features to simulate a camera dropout (Module 4 contract)."""
    return np.zeros_like(np.asarray(features))


def add_lidar_noise(points: np.ndarray, sigma: float, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Add Gaussian jitter to point xyz coordinates (intensity untouched)."""
    points = np.asarray(points, dtype=np.float64).copy()
    if points.size == 0 or sigma == 0.0:
        return points
    rng = rng or np.random.default_rng()
    points[:, :3] += rng.normal(0.0, sigma, size=points[:, :3].shape)
    return points


@dataclass
class Scenario:
    """A named perturbation applied to a dataset sample before inference."""

    name: str
    transform: Callable[[dict], dict]


def _frame_rng(seed: int, frame_id) -> np.random.Generator:
    """Per-frame generator: every model sees the *same* corrupted cloud for a frame."""
    return np.random.default_rng([seed, int(zlib.crc32(str(frame_id).encode()))])


def lidar_drop(ratio: float, seed: int = 0) -> Callable[[dict], dict]:
    def fn(sample):
        out = dict(sample)
        pts = sample["points"]
        arr = pts.numpy() if hasattr(pts, "numpy") else np.asarray(pts)
        kept = drop_lidar_points(arr, ratio, _frame_rng(seed, sample.get("frame_id", 0)))
        out["points"] = torch.from_numpy(np.ascontiguousarray(kept)) if hasattr(pts, "numpy") else kept
        return out
    return fn


def camera_dropout(sample):
    """Remove the image: the fusion model then zero-fills image features (ADR-006), and a painted
    scan (plan A8) loses its paint, the columns after intensity."""
    out = dict(sample)
    out["image"] = None
    k = int(sample.get("paint_channels") or 0)
    if k:
        pts = sample["points"]
        arr = (pts.numpy() if hasattr(pts, "numpy") else np.asarray(pts)).copy()
        arr[:, 4:4 + k] = 0.0
        out["points"] = torch.from_numpy(arr) if hasattr(pts, "numpy") else arr
    return out


def compose(*fns):
    def fn(sample):
        for f in fns:
            sample = f(sample)
        return sample
    return fn


def default_scenarios(seed: int = 0) -> List[Scenario]:
    """The spec's robustness scenarios, both sensors degraded together, and a full
    LiDAR outage (the camera-only fallback)."""
    return [
        Scenario("full", lambda s: s),
        Scenario("camera_dropout", camera_dropout),
        Scenario("lidar_drop_50", lidar_drop(0.5, seed)),
        Scenario("lidar_drop_90", lidar_drop(0.9, seed)),
        Scenario("camera_dropout+lidar_drop_50", compose(camera_dropout, lidar_drop(0.5, seed))),
        # LiDAR outage: fusion falls back to the monocular camera path, LiDAR-only has nothing
        Scenario("lidar_missing", lidar_drop(1.0, seed)),
    ]


def run_robustness_study(
    predict_fns: Dict[str, Callable[[dict], dict]],
    dataset,
    classes,
    scenarios: Optional[List[Scenario]] = None,
    **eval_kwargs,
) -> Dict[str, Dict[str, dict]]:
    """Evaluate every model (``{name: sample -> detections}``) under every scenario.

    Returns ``{scenario: {model_name: kitti_eval results}}``. A predict function that
    needs the camera reads ``sample["image"]``, which camera-dropout scenarios set to
    ``None``.
    """
    from perceptnet.evaluation.runner import evaluate_model

    scenarios = scenarios or default_scenarios()
    results: Dict[str, Dict[str, dict]] = {}
    for scenario in scenarios:
        results[scenario.name] = {}
        for name, fn in predict_fns.items():
            res, _ = evaluate_model(fn, dataset, classes, frame_transform=scenario.transform,
                                    log_every=0, **eval_kwargs)
            results[scenario.name][name] = res
    return results


def format_robustness_table(results: dict, metric: str = "3d", recall: str = "R40",
                            classes=("Car", "Pedestrian", "Cyclist")) -> str:
    """Moderate AP per scenario x model, with the drop relative to the ``full`` scenario."""
    lines = ["| Scenario | Model | " + " | ".join(classes) + " | mAP (Mod.) | vs full |",
             "|---|---|" + "---|" * len(classes) + "---|---|"]
    base = results.get("full", {})
    for scen, per_model in results.items():
        for name, res in per_model.items():
            aps = [res[metric][c]["moderate"][recall] for c in classes]
            m = float(np.mean(aps))
            delta = ""
            if scen != "full" and name in base:
                b = float(np.mean([base[name][metric][c]["moderate"][recall] for c in classes]))
                delta = f"{m - b:+.2f} ({(m - b) / b * 100:+.0f}%)" if b > 0 else f"{m - b:+.2f}"
            lines.append(f"| {scen} | {name} | " + " | ".join(f"{a:.2f}" for a in aps) + f" | {m:.2f} | {delta} |")
    return "\n".join(lines)
