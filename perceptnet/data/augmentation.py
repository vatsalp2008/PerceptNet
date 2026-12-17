"""LiDAR / box data augmentation (operates in the LiDAR frame).

All transforms act jointly on a point cloud ``(N, >=3)`` and its boxes
``(M, 7)`` in the canonical ``[x, y, z, dx, dy, dz, heading]`` format, keeping the
two consistent. Boxes may carry a velocity ``[vx, vy]`` in columns 7 and 8 (nuScenes,
ADR-013), which is flipped, rotated and scaled with them. The functional cores are deterministic given their parameters (and
unit-tested: flip-twice and rotate-by-+/-a are identities); the ``*_random``
wrappers sample parameters from a NumPy Generator.

Camera-side augmentation (color jitter, crop) is applied by the camera branch's
own training pipeline (Ultralytics) and is not duplicated here.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def flip_along_x(points: np.ndarray, boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mirror the scene across the x-axis (negate y and heading)."""
    points = np.asarray(points, dtype=np.float64).copy()
    boxes = np.asarray(boxes, dtype=np.float64).copy()
    points[:, 1] = -points[:, 1]
    if len(boxes):
        boxes[:, 1] = -boxes[:, 1]
        boxes[:, 6] = -boxes[:, 6]
        if boxes.shape[1] >= 9:
            boxes[:, 8] = -boxes[:, 8]
    return points, boxes


def flip_along_y(points: np.ndarray, boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mirror the scene across the y-axis (front to back: negate x, heading -> pi - heading).
    Only for full-circle data (nuScenes): KITTI's labels cover the front view only."""
    points = np.asarray(points, dtype=np.float64).copy()
    boxes = np.asarray(boxes, dtype=np.float64).copy()
    points[:, 0] = -points[:, 0]
    if len(boxes):
        boxes[:, 0] = -boxes[:, 0]
        boxes[:, 6] = np.pi - boxes[:, 6]
        if boxes.shape[1] >= 9:
            boxes[:, 7] = -boxes[:, 7]
    return points, boxes


def rotate_about_z(points: np.ndarray, boxes: np.ndarray, angle: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate the scene about the vertical axis by ``angle`` radians."""
    points = np.asarray(points, dtype=np.float64).copy()
    boxes = np.asarray(boxes, dtype=np.float64).copy()
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    points[:, :2] = points[:, :2] @ rot.T
    if len(boxes):
        boxes[:, :2] = boxes[:, :2] @ rot.T
        boxes[:, 6] += angle
        if boxes.shape[1] >= 9:
            boxes[:, 7:9] = boxes[:, 7:9] @ rot.T
    return points, boxes


def scale_scene(points: np.ndarray, boxes: np.ndarray, factor: float) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly scale point positions and box centers + dimensions."""
    points = np.asarray(points, dtype=np.float64).copy()
    boxes = np.asarray(boxes, dtype=np.float64).copy()
    points[:, :3] *= factor
    if len(boxes):
        boxes[:, :6] *= factor          # centers (xyz) and dims (dx,dy,dz)
        if boxes.shape[1] >= 9:
            boxes[:, 7:9] *= factor     # a scaled scene moves proportionally faster (OpenPCDet)
    return points, boxes


# --------------------------------------------------------------------------- #
# Random wrappers + pipeline
# --------------------------------------------------------------------------- #
def flip_along_x_random(points, boxes, rng, prob=0.5):
    if rng.random() < prob:
        return flip_along_x(points, boxes)
    return points, boxes


def flip_along_y_random(points, boxes, rng, prob=0.5):
    if rng.random() < prob:
        return flip_along_y(points, boxes)
    return points, boxes


def rotate_about_z_random(points, boxes, rng, rot_range=(-np.pi / 4, np.pi / 4)):
    angle = rng.uniform(rot_range[0], rot_range[1])
    return rotate_about_z(points, boxes, angle)


def scale_scene_random(points, boxes, rng, scale_range=(0.95, 1.05)):
    factor = rng.uniform(scale_range[0], scale_range[1])
    return scale_scene(points, boxes, factor)


def drop_points_random(points, rng, prob=0.0, max_rate=0.0):
    """With probability ``prob``, drop each point independently at a rate drawn uniformly
    from ``[0, max_rate)`` (a thinned scan: rain, fog, a degraded sensor; ADR-006). Boxes
    stay: an object that loses its points is still there. Draws no random numbers when
    disabled, so existing seeded runs are unchanged."""
    if prob <= 0.0 or max_rate <= 0.0 or rng.random() >= prob:
        return points
    rate = rng.uniform(0.0, max_rate)
    return points[rng.random(len(points)) >= rate]


class AugmentationPipeline:
    """Compose the standard PointPillars LiDAR augmentations.

    Args:
        flip_prob: probability of the left-right flip.
        rot_range: global rotation range in radians (spec: +/- pi/4).
        scale_range: global scaling range.
        point_dropout_prob, point_dropout_max: random point dropout (off by default):
            the share of scenes thinned, and the highest drop rate.
        flip_y_prob: probability of the front-back flip (full-circle data only; 0 draws nothing,
            so KITTI's seeded runs are unchanged).
        seed: optional seed for reproducibility.
    """

    def __init__(
        self,
        flip_prob: float = 0.5,
        rot_range: Tuple[float, float] = (-np.pi / 4, np.pi / 4),
        scale_range: Tuple[float, float] = (0.95, 1.05),
        point_dropout_prob: float = 0.0,
        point_dropout_max: float = 0.0,
        shuffle_points: bool = False,
        seed: Optional[int] = None,
        flip_y_prob: float = 0.0,
    ):
        self.flip_prob = flip_prob
        self.rot_range = tuple(rot_range)
        self.scale_range = tuple(scale_range)
        self.point_dropout_prob = point_dropout_prob
        self.point_dropout_max = point_dropout_max
        self.flip_y_prob = flip_y_prob
        # Shuffle the cloud last (OpenPCDet): which points fill a crowded pillar's slots, and which
        # pillars win ties at the cap, then vary between epochs instead of following file order.
        self.shuffle_points = shuffle_points
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, points: np.ndarray, boxes: np.ndarray,
                 rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Augment one scene, drawing from ``rng`` (a per-sample generator, ADR-009) or, without
        one, from this pipeline's own stream."""
        rng = self.rng if rng is None else rng
        points = drop_points_random(points, rng, self.point_dropout_prob, self.point_dropout_max)
        points, boxes = flip_along_x_random(points, boxes, rng, self.flip_prob)
        if self.flip_y_prob > 0:
            points, boxes = flip_along_y_random(points, boxes, rng, self.flip_y_prob)
        points, boxes = rotate_about_z_random(points, boxes, rng, self.rot_range)
        points, boxes = scale_scene_random(points, boxes, rng, self.scale_range)
        if self.shuffle_points:
            points = points[rng.permutation(len(points))]
        return points, boxes
