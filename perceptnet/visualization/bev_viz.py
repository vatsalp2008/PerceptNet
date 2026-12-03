"""Bird's-eye-view plots: LiDAR points with ground-truth and predicted boxes (matplotlib)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from perceptnet.geometry.boxes import boxes_to_bev_corners

CLASS_COLORS = ("tab:green", "tab:orange", "tab:blue")


def plot_bev(ax, points: np.ndarray, gt_boxes: Optional[np.ndarray] = None,
             pred_boxes: Optional[np.ndarray] = None, pred_labels: Optional[Sequence[int]] = None,
             pred_scores: Optional[Sequence[float]] = None, x_range=(0, 70.4), y_range=(-40, 40),
             title: str = "") -> None:
    """Draw a BEV view on ``ax``: x forward (up), y left (left), as seen from above."""
    pts = np.asarray(points)
    keep = (pts[:, 0] >= x_range[0]) & (pts[:, 0] < x_range[1]) & (pts[:, 1] >= y_range[0]) & (pts[:, 1] < y_range[1])
    ax.scatter(-pts[keep, 1], pts[keep, 0], s=0.05, c="0.55", rasterized=True)

    def outline(box, color, style, lw):
        c = boxes_to_bev_corners(box)                      # (4, 2) x, y
        loop = np.vstack([c, c[:1]])
        ax.plot(-loop[:, 1], loop[:, 0], style, color=color, lw=lw)
        front = (c[0] + c[1]) / 2                          # heading tick: center -> front edge
        ax.plot([-box[1], -front[1]], [box[0], front[0]], style, color=color, lw=lw)

    for b in np.asarray(gt_boxes if gt_boxes is not None else np.zeros((0, 7))).reshape(-1, 7):
        outline(b, "black", "-", 1.6)
    for i, b in enumerate(np.asarray(pred_boxes if pred_boxes is not None else np.zeros((0, 7))).reshape(-1, 7)):
        lbl = int(pred_labels[i]) if pred_labels is not None else 0
        outline(b, CLASS_COLORS[lbl % len(CLASS_COLORS)], "--", 1.2)
        if pred_scores is not None:
            ax.text(-b[1], b[0] + 1.2, f"{pred_scores[i]:.2f}", fontsize=5, ha="center",
                    color=CLASS_COLORS[lbl % len(CLASS_COLORS)])
    ax.set_xlim(-y_range[1], -y_range[0])
    ax.set_ylim(*x_range)
    ax.set_aspect("equal")
    ax.set_xlabel("left  <-  y (m)  ->  right")
    ax.set_ylabel("x forward (m)")
    if title:
        ax.set_title(title, fontsize=9)
