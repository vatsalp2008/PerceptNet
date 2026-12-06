"""Training targets for CenterPillar's heads (plan A2, ADR-012), CenterPoint-style.

Per head group (its classes, at its stride), for each object whose center falls on the group's
grid:

* a Gaussian on its class's heatmap at the center cell: radius from CenterNet's formula for the
  box's size in cells (``gaussian_overlap``), at least ``min_radius``; overlapping Gaussians keep
  the maximum, so a center cell is exactly 1;
* at the center cell, the regression targets: the sub-cell offset of the center, its z, the log of
  the box's size and the sine and cosine of its heading, with the box itself for the IoU branch;
* around each *ignored* object (one the point dropout thinned below its class's minimum, ADR-006),
  a window of its Gaussian's radius where its class's heatmap carries no loss: it is neither a
  positive nor a negative (``heatmap_weight``), as the anchor assigner ignores it.

Computed in the DataLoader workers (:class:`CenterTargetCollator`), as the anchor targets are.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch

from perceptnet.models.centerpillar import REG_CHANNELS, CenterPillarConfig, group_grid


def gaussian_radius(height: float, width: float, min_overlap: float = 0.1) -> float:
    """CenterNet's radius: the largest center shift for which a box of ``height x width`` cells still
    overlaps its ground truth by ``min_overlap`` (the smallest of its three cases)."""
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 * b1 - 4 * c1)) / 2
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(b2 * b2 - 16 * c2)) / 2
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(b3 * b3 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap: np.ndarray, row: int, col: int, radius: int) -> None:
    """Max-merge a Gaussian of ``radius`` cells (sigma = (2r + 1) / 6) centred at ``(row, col)``."""
    d = 2 * radius + 1
    sigma = d / 6.0
    ys, xs = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    g[g < np.finfo(g.dtype).eps * g.max()] = 0
    H, W = heatmap.shape
    top, bottom = min(row, radius), min(H - row, radius + 1)
    left, right = min(col, radius), min(W - col, radius + 1)
    region = heatmap[row - top:row + bottom, col - left:col + right]
    np.maximum(region, g[radius - top:radius + bottom, radius - left:radius + right], out=region)


def _center_cell(box, x0, y0, cell_x, cell_y, H, W):
    u, v = (box[0] - x0) / cell_x, (box[1] - y0) / cell_y
    col, row = int(math.floor(u)), int(math.floor(v))
    return (u, v, row, col) if 0 <= col < W and 0 <= row < H else None


def center_targets(boxes: np.ndarray, labels: np.ndarray, cfg: CenterPillarConfig, ignore_boxes=None,
                   ignore_labels=None) -> List[Dict[str, np.ndarray]]:
    """One frame's targets, one dict per head group: ``heatmap (C_g, H, W)``, ``heatmap_weight``
    (the same shape: 0 around ignored objects), and for up to ``max_objects`` objects ``index``
    (flat center cell), ``mask``, ``reg (K, 8)``, ``box (K, 7)``."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    labels = np.asarray(labels).reshape(-1).astype(int)
    ignore_boxes = np.zeros((0, 7)) if ignore_boxes is None else np.asarray(ignore_boxes, dtype=np.float64).reshape(-1, 7)
    ignore_labels = np.zeros(0, int) if ignore_labels is None else np.asarray(ignore_labels).reshape(-1).astype(int)
    x0, y0 = cfg.pc_range[0], cfg.pc_range[1]
    vx, vy = cfg.voxel_size[0], cfg.voxel_size[1]
    K = cfg.max_objects
    out = []
    for classes, stride in cfg.head_groups:
        classes = tuple(int(c) for c in classes)
        H, W = group_grid(cfg, int(stride))
        cell_x, cell_y = vx * stride, vy * stride
        heat = np.zeros((len(classes), H, W), dtype=np.float32)
        t = {"index": np.zeros(K, np.int64), "mask": np.zeros(K, np.float32),
             "reg": np.zeros((K, REG_CHANNELS), np.float32), "box": np.zeros((K, 7), np.float32)}
        k = 0
        for box, label in zip(boxes, labels):
            if label not in classes or k >= K:
                continue
            cell = _center_cell(box, x0, y0, cell_x, cell_y, H, W)
            if cell is None:
                continue
            u, v, row, col = cell
            radius = max(int(cfg.min_radius), int(gaussian_radius(box[4] / cell_y, box[3] / cell_x, cfg.gaussian_overlap)))
            draw_gaussian(heat[classes.index(label)], row, col, radius)
            t["index"][k], t["mask"][k] = row * W + col, 1.0
            t["reg"][k] = (u - col, v - row, box[2], math.log(box[3]), math.log(box[4]), math.log(box[5]),
                           math.sin(box[6]), math.cos(box[6]))
            t["box"][k] = box
            k += 1
        weight = np.ones_like(heat)
        for box, label in zip(ignore_boxes, ignore_labels):
            cell = _center_cell(box, x0, y0, cell_x, cell_y, H, W) if label in classes else None
            if cell is None:
                continue
            _, _, row, col = cell
            r = max(int(cfg.min_radius), int(gaussian_radius(box[4] / cell_y, box[3] / cell_x, cfg.gaussian_overlap)))
            window = (classes.index(label), slice(max(row - r, 0), row + r + 1), slice(max(col - r, 0), col + r + 1))
            weight[window] = np.where(heat[window] == 1.0, 1.0, 0.0)        # real objects' peaks stay
        t["heatmap"], t["heatmap_weight"] = heat, weight
        out.append(t)
    return out


class CenterTargetCollator:
    """Collate KITTI samples and attach CenterPillar targets: ``points``, ``boxes_3d``, ``labels``
    (lists) and, per group g, stacked ``heatmap_g``, ``index_g``, ``mask_g``, ``reg_g``, ``box_g``."""

    def __init__(self, cfg: CenterPillarConfig):
        self.cfg = cfg

    def __call__(self, batch: List[Dict]) -> Dict:
        def array(v):
            return v.numpy() if torch.is_tensor(v) else v

        per_frame = [center_targets(array(s["boxes_3d"]), array(s["labels"]), self.cfg,
                                    ignore_boxes=array(s["ignore_boxes"]) if s.get("ignore_boxes") is not None else None,
                                    ignore_labels=array(s["ignore_labels"]) if s.get("ignore_labels") is not None else None)
                     for s in batch]
        out = {"frame_id": [s["frame_id"] for s in batch], "points": [s["points"] for s in batch],
               "boxes_3d": [s["boxes_3d"] for s in batch], "labels": [s["labels"] for s in batch]}
        for g in range(len(self.cfg.head_groups)):
            for key in ("heatmap", "heatmap_weight", "index", "mask", "reg", "box"):
                out[f"{key}_{g}"] = torch.as_tensor(np.stack([f[g][key] for f in per_frame]))
        return out
