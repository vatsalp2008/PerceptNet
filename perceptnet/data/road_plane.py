"""Road plane of a KITTI frame, estimated from its own LiDAR scan (ADR-002).

OpenPCDet places objects pasted by GT sampling on the target frame's road plane
(``USE_ROAD_PLANE``): KITTI scenes are not flat, and an object pasted at its source frame's
height floats above or sinks into the new scene's ground, which teaches the height regression
noise. OpenPCDet reads planes that came with an earlier method's data release; those files are
not part of KITTI, so this module fits one per frame instead: RANSAC on low points ahead of the
car, a least-squares refit on the inliers, and a check that the plane is near level.

A plane is stored as the ground-height function ``z = a·x + b·y + c`` in the LiDAR frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

# Where to look for ground: ahead of the car, within 20 m sideways, below 1.2 m under the sensor
# (KITTI's Velodyne sits 1.73 m above the road).
DEFAULT_REGION = {"x": (0.0, 40.0), "y_abs": 20.0, "z_max": -1.2}


def fit_road_plane(points: np.ndarray, rng: np.random.Generator, iterations: int = 200,
                   threshold: float = 0.08, max_tilt_deg: float = 10.0, min_inliers: int = 200,
                   region: Optional[dict] = None) -> Optional[np.ndarray]:
    """``(a, b, c)`` of the ground ``z = a·x + b·y + c``, or ``None`` if no level plane is found."""
    region = region or DEFAULT_REGION
    p = np.asarray(points, dtype=np.float64)[:, :3]
    x0, x1 = region["x"]
    sel = (p[:, 0] >= x0) & (p[:, 0] < x1) & (np.abs(p[:, 1]) < region["y_abs"]) & (p[:, 2] < region["z_max"])
    cand = p[sel]
    if len(cand) < min_inliers:
        return None
    cos_tilt = np.cos(np.deg2rad(max_tilt_deg))
    best, best_count = None, 0
    for _ in range(iterations):
        p0, p1, p2 = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        if abs(n[2]) < cos_tilt:                        # too steep to be a road
            continue
        inliers = np.abs((cand - p0) @ n) < threshold
        count = int(inliers.sum())
        if count > best_count:
            best, best_count = inliers, count
    if best is None or best_count < min_inliers:
        return None
    q = cand[best]
    coef, *_ = np.linalg.lstsq(np.c_[q[:, 0], q[:, 1], np.ones(len(q))], q[:, 2], rcond=None)
    a, b, c = coef
    if 1.0 / np.sqrt(a * a + b * b + 1.0) < cos_tilt:  # the refit tilted past the limit
        return None
    return np.array([a, b, c])


def ground_height(plane: Sequence[float], x, y):
    a, b, c = plane
    return a * np.asarray(x) + b * np.asarray(y) + c


def save_road_planes(path, planes: Dict[str, Optional[np.ndarray]]) -> None:
    ids = sorted(planes)
    arr = np.full((len(ids), 3), np.nan)
    for i, fid in enumerate(ids):
        if planes[fid] is not None:
            arr[i] = planes[fid]
    np.savez(path, frame_ids=np.array(ids), planes=arr)


def load_road_planes(path) -> Dict[str, np.ndarray]:
    """Frame id -> ``(a, b, c)``; frames without a plane are left out."""
    data = np.load(Path(path), allow_pickle=False)
    return {str(f): p for f, p in zip(data["frame_ids"], data["planes"]) if np.isfinite(p).all()}
