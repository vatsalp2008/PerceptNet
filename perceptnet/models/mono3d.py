"""Monocular 3D fallback for ``camera_only`` mode: lift 2D detections to 3D boxes.

When LiDAR is unavailable the spec asks for a camera fallback. This is a deliberately
simple *geometric* baseline, not a learned monocular 3D detector:

* **Size:** the class's mean KITTI dimensions (the anchor sizes of the LiDAR branch).
* **Depth:** from the pinhole relation ``h_px = f_v * H / Z``: the 2D box height and the
  class's mean height give the depth of the visible face; the box centre is half the
  object's length further away (vehicles mostly show their back or front).
* **Position:** the 2D box's bottom-centre pixel, back-projected at that depth through
  the full ``P2`` matrix (KITTI camera boxes are located by their bottom centre).
* **Heading:** unknown from a 2D box, so the dominant KITTI orientation is assumed:
  facing along the road (``rotation_y = -pi/2``).

Expect low 3D AP at IoU 0.7 (one pixel of box height is metres of depth at 40 m), better
BEV AP, and correct *classes and image positions*: enough to keep tracking and coarse
planning alive through a LiDAR outage, which is what the fallback is for.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np

from perceptnet.data.calibration import Calibration, boxes_camera_to_lidar

# Car, Pedestrian, Cyclist mean dimensions (l, w, h), same as the LiDAR anchors
DEFAULT_DIMS = ((3.9, 1.6, 1.56), (0.8, 0.6, 1.73), (1.76, 0.6, 1.73))
# 2D detector class names -> our class ids (KITTI fine-tune and COCO names)
CLASS_NAME_MAP: Dict[str, int] = {"car": 0, "pedestrian": 1, "person": 1, "cyclist": 2, "bicycle": 2}


def lift_boxes_2d(bboxes: np.ndarray, labels: np.ndarray, calib: Calibration,
                  dims: Sequence[Sequence[float]] = DEFAULT_DIMS, heading: float = -math.pi / 2) -> np.ndarray:
    """2D boxes ``(N, 4)`` xyxy + class ids ``(N,)`` -> ``(N, 7)`` LiDAR-frame 3D boxes."""
    bboxes = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(bboxes) == 0:
        return np.zeros((0, 7))
    P = calib.P2
    fu, fv, cu, cv = P[0, 0], P[1, 1], P[0, 2], P[1, 2]
    tx, ty, tz = P[0, 3], P[1, 3], P[2, 3]
    d = np.asarray(dims, dtype=np.float64)[labels]                     # (N, 3) l, w, h
    l, w, h = d[:, 0], d[:, 1], d[:, 2]
    h_px = np.maximum(bboxes[:, 3] - bboxes[:, 1], 1.0)
    z_face = fv * h / h_px
    # the 2D box's bottom edge and centre are seen on the near face: back-project there
    u = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
    v = bboxes[:, 3]
    x = (u * (z_face + tz) - cu * z_face - tx) / fu
    y = (v * (z_face + tz) - cv * z_face - ty) / fv                    # bottom (camera y points down)
    # the centre lies half the box's extent along the viewing direction further away
    ray = np.abs(np.sin(heading)) * l + np.abs(np.cos(heading)) * w
    z = z_face + ray / 2.0
    cam = np.stack([x, y, z, l, w, h, np.full_like(x, heading)], axis=1)
    return boxes_camera_to_lidar(cam, calib)


def map_class_names(names: Sequence[str]) -> np.ndarray:
    """Detector class names -> our class ids, -1 for classes we do not detect."""
    return np.array([CLASS_NAME_MAP.get(str(n).lower(), -1) for n in names], dtype=np.int64)
