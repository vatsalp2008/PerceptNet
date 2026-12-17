"""Anchor target assignment for PointPillars training.

Matches anchors to ground-truth boxes by BEV IoU (positive above the matched
threshold, negative below the unmatched threshold, the band between is ignored) and
encodes the matched boxes into SECOND-style residuals. ``encode_box_residuals`` is
the exact inverse of :func:`perceptnet.models.lidar_branch.decode_box_predictions`
(round-trip tested).

Matching is **class-aware** when the anchors' classes are given: a Car-sized anchor
only competes for Car boxes, and each class has its own thresholds (KITTI recipe:
Car 0.6 / 0.45, Pedestrian and Cyclist 0.5 / 0.35 — small boxes rarely reach 0.6 BEV
IoU with a fixed-size anchor).

Overlap metric (``iou_mode``): ``"nearest"`` (default) snaps every box to the nearest
0 / 90 degree orientation and takes the axis-aligned BEV IoU — the "nearest BEV IoU" that
SECOND and OpenPCDet use to assign anchors for KITTI (their anchors are only ever at 0 or
90 degrees). It is fully vectorized: ~30 ms per KITTI sample with GT sampling, versus
~1.3 s for ``"rotated"``, the exact polygon-clipped IoU, which made data workers the
training bottleneck. Only anchors close enough to some GT box to overlap it are
compared at all; the rest are background by construction.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from perceptnet.geometry.iou import iou_2d, iou_bev
from perceptnet.models.lidar_branch import direction_targets


def encode_box_residuals(boxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Encode absolute boxes as residuals relative to anchors (inverse of decode)."""
    xa, ya, za, dxa, dya, dza, ra = anchors.unbind(-1)
    diag = torch.sqrt(dxa ** 2 + dya ** 2)
    xg, yg, zg, dxg, dyg, dzg, rg = boxes.unbind(-1)
    return torch.stack(
        [
            (xg - xa) / diag,
            (yg - ya) / diag,
            (zg - za) / dza,
            torch.log(dxg / dxa),
            torch.log(dyg / dya),
            torch.log(dzg / dza),
            rg - ra,
        ],
        dim=-1,
    )


def nearest_bev_boxes(boxes: np.ndarray) -> np.ndarray:
    """Axis-aligned BEV boxes ``(N, 4)`` x1,y1,x2,y2 with each heading snapped to the
    nearest multiple of 90 degrees (length/width swap when closer to 90)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    rot = np.abs(np.mod(boxes[:, 6] + np.pi / 2, np.pi) - np.pi / 2)        # [0, pi/2]
    swap = rot >= np.pi / 4
    dx = np.where(swap, boxes[:, 4], boxes[:, 3])
    dy = np.where(swap, boxes[:, 3], boxes[:, 4])
    x, y = boxes[:, 0], boxes[:, 1]
    return np.stack([x - dx / 2, y - dy / 2, x + dx / 2, y + dy / 2], axis=1)


def nearest_bev_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise nearest-BEV IoU (SECOND / OpenPCDet anchor-assignment metric)."""
    return iou_2d(nearest_bev_boxes(boxes_a), nearest_bev_boxes(boxes_b))


def _bev_iou_near(anchors: np.ndarray, gt: np.ndarray, mode: str = "nearest") -> np.ndarray:
    """BEV IoU ``(A, M)``, computed only for anchors that can overlap a GT.

    Two boxes can only overlap if their centers are closer than the sum of their
    BEV half-diagonals (true for the snapped boxes too: snapping keeps center and
    dimensions); every other entry is 0.
    """
    iou = np.zeros((len(anchors), len(gt)), dtype=np.float32)
    if len(anchors) == 0 or len(gt) == 0:
        return iou
    a_r = 0.5 * np.hypot(anchors[:, 3], anchors[:, 4])
    g_r = 0.5 * np.hypot(gt[:, 3], gt[:, 4])
    d = np.hypot(anchors[:, None, 0] - gt[None, :, 0], anchors[:, None, 1] - gt[None, :, 1])
    near = np.nonzero((d < a_r[:, None] + g_r[None, :]).any(axis=1))[0]
    if len(near):
        fn = nearest_bev_iou if mode == "nearest" else iou_bev
        iou[near] = fn(anchors[near], gt)
    return iou


class AnchorTargetAssigner:
    """Assign GT boxes to anchors and produce classification / box / direction targets.

    Args:
        pos_iou, neg_iou: default matched / unmatched BEV-IoU thresholds.
        class_pos_iou, class_neg_iou: optional per-class thresholds (indexed by class
            id); used for class-aware matching when ``anchor_classes`` is given.
        dir_offset, num_dir_bins: direction-classifier binning (see
            :class:`~perceptnet.models.lidar_branch.PointPillarsConfig`).
        iou_mode: ``"nearest"`` (default, vectorized) or ``"rotated"`` (exact, slow).
    """

    def __init__(
        self,
        pos_iou: float = 0.6,
        neg_iou: float = 0.45,
        class_pos_iou: Optional[Sequence[float]] = None,
        class_neg_iou: Optional[Sequence[float]] = None,
        dir_offset: float = 0.78539,
        num_dir_bins: int = 2,
        iou_mode: str = "nearest",
    ):
        if iou_mode not in ("nearest", "rotated"):
            raise ValueError(f"iou_mode must be 'nearest' or 'rotated', got {iou_mode!r}")
        self.iou_mode = iou_mode
        self.pos_iou = pos_iou
        self.neg_iou = neg_iou
        self.class_pos_iou = list(class_pos_iou) if class_pos_iou is not None else None
        self.class_neg_iou = list(class_neg_iou) if class_neg_iou is not None else None
        self.dir_offset = dir_offset
        self.num_dir_bins = num_dir_bins

    def _thresholds(self, cls: Optional[int]):
        pos = self.class_pos_iou[cls] if (cls is not None and self.class_pos_iou) else self.pos_iou
        neg = self.class_neg_iou[cls] if (cls is not None and self.class_neg_iou) else self.neg_iou
        return pos, neg

    def _match(self, anchors: np.ndarray, gt: np.ndarray, pos_iou: float, neg_iou: float):
        """Return ``(positive, ignore, gt_idx)`` for one anchor group vs one GT group."""
        iou = _bev_iou_near(anchors, gt, self.iou_mode)         # (A, M)
        max_iou = iou.max(axis=1)
        gt_idx = iou.argmax(axis=1)
        positive = max_iou >= pos_iou
        ignore = (max_iou >= neg_iou) & ~positive
        # every GT keeps at least its best-overlapping anchor(s) as positive, if it
        # overlaps any anchor at all (GTs outside the anchor grid get none)
        best_per_gt = iou.max(axis=0)
        for j in np.nonzero(best_per_gt > 0)[0]:
            best = np.nonzero(iou[:, j] == best_per_gt[j])[0]
            positive[best] = True
            ignore[best] = False
            gt_idx[best] = j
        return positive, ignore, gt_idx

    def assign(
        self,
        anchors: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        anchor_classes: Optional[torch.Tensor] = None,
        ignore_boxes: Optional[torch.Tensor] = None,
        ignore_labels: Optional[torch.Tensor] = None,
        gt_velocity: Optional[torch.Tensor] = None,
    ) -> dict:
        """Args:
            anchors: ``(A, 7)``.
            gt_boxes: ``(M, 7)`` (empty allowed).
            gt_labels: ``(M,)`` int class ids.
            anchor_classes: optional ``(A,)`` class id of each anchor. When given,
                anchors are matched only to GT boxes of their own class, with that
                class's thresholds.
            ignore_boxes / ignore_labels: objects that are there but should not be learned
                from (e.g. thinned below their minimum points by point dropout): background
                anchors overlapping one (IoU at least the class's negative threshold) are
                ignored instead of trained as background.
            gt_velocity: optional ``(M, 2)`` ground-plane velocities (nuScenes, ADR-013): the box
                targets then have nine columns, the matched object's (vx, vy) last, as is.

        Returns dict of ``cls_targets (A,)`` (-1 background, >=0 class; -2 ignore),
        ``box_targets (A, 7)`` (or 9 with ``gt_velocity``), ``dir_targets (A,)``, ``reg_mask (A,)`` bool.
        """
        A = anchors.shape[0]
        cls_targets = torch.full((A,), -1, dtype=torch.long)
        box_targets = torch.zeros((A, 7 if gt_velocity is None else 9), dtype=torch.float32)
        dir_targets = torch.zeros((A,), dtype=torch.long)

        gt_boxes = torch.as_tensor(gt_boxes, dtype=torch.float32).reshape(-1, 7)
        gt_labels = torch.as_tensor(gt_labels, dtype=torch.long).reshape(-1)
        if len(gt_boxes) == 0:
            self._ignore_regions(anchors, cls_targets, ignore_boxes, ignore_labels, anchor_classes)
            return {"cls_targets": cls_targets, "box_targets": box_targets,
                    "dir_targets": dir_targets, "reg_mask": cls_targets >= 0}

        anchors_np = anchors.detach().cpu().numpy()
        gt_np = gt_boxes.numpy()
        positive = np.zeros(A, dtype=bool)
        ignore = np.zeros(A, dtype=bool)
        matched_gt = np.zeros(A, dtype=np.int64)

        if anchor_classes is None:
            groups = [(np.arange(A), np.arange(len(gt_np)), None)]
        else:
            ac = torch.as_tensor(anchor_classes).cpu().numpy()
            gl = gt_labels.numpy()
            groups = [(np.nonzero(ac == c)[0], np.nonzero(gl == c)[0], int(c)) for c in np.unique(ac)]

        for a_idx, g_idx, cls in groups:
            if len(a_idx) == 0 or len(g_idx) == 0:
                continue
            pos_iou, neg_iou = self._thresholds(cls)
            pos, ign, gidx = self._match(anchors_np[a_idx], gt_np[g_idx], pos_iou, neg_iou)
            positive[a_idx] = pos
            ignore[a_idx] = ign
            matched_gt[a_idx] = g_idx[gidx]

        pos_idx = torch.from_numpy(np.nonzero(positive)[0])
        cls_targets[torch.from_numpy(ignore)] = -2
        if len(pos_idx):
            m = torch.from_numpy(matched_gt)[pos_idx]
            cls_targets[pos_idx] = gt_labels[m]
            box_targets[pos_idx, :7] = encode_box_residuals(gt_boxes[m], anchors[pos_idx].float().cpu())
            if gt_velocity is not None:
                box_targets[pos_idx, 7:] = torch.as_tensor(gt_velocity, dtype=torch.float32).reshape(-1, 2)[m]
            dir_targets[pos_idx] = direction_targets(gt_boxes[m][:, 6], self.dir_offset, self.num_dir_bins)

        self._ignore_regions(anchors, cls_targets, ignore_boxes, ignore_labels, anchor_classes)
        return {"cls_targets": cls_targets, "box_targets": box_targets,
                "dir_targets": dir_targets, "reg_mask": torch.from_numpy(positive)}

    def _ignore_regions(self, anchors, cls_targets, ignore_boxes, ignore_labels, anchor_classes) -> None:
        """Mark background anchors that overlap an ignored object as ignore (-2), in place."""
        if ignore_boxes is None or len(ignore_boxes) == 0:
            return
        ib = torch.as_tensor(ignore_boxes, dtype=torch.float32).reshape(-1, 7).numpy()
        il = torch.as_tensor(ignore_labels, dtype=torch.long).reshape(-1).numpy()
        anchors_np = torch.as_tensor(anchors).detach().cpu().numpy()
        background = (cls_targets == -1).numpy()
        if anchor_classes is None:
            groups = [(np.arange(len(anchors_np)), np.arange(len(ib)), None)]
        else:
            ac = torch.as_tensor(anchor_classes).cpu().numpy()
            groups = [(np.nonzero(ac == c)[0], np.nonzero(il == c)[0], int(c)) for c in np.unique(il)]
        for a_idx, i_idx, cls in groups:
            if len(a_idx) == 0 or len(i_idx) == 0:
                continue
            _, neg_iou = self._thresholds(cls)
            hit = _bev_iou_near(anchors_np[a_idx], ib[i_idx], self.iou_mode).max(axis=1) >= neg_iou
            sel = a_idx[hit & background[a_idx]]
            cls_targets[torch.from_numpy(sel)] = -2
