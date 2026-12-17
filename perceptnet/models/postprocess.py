"""Turn PointPillars head outputs into final 3D detections.

    scores = sigmoid(class logits)            per anchor, per class
    keep anchors with max score >= threshold, top ``nms_pre`` by score
    decode residuals against their anchors    (SECOND box coder)
    resolve the heading's half-turn           (direction classifier)
    BEV NMS                                   keep top ``max_detections``

Defaults follow OpenPCDet's PointPillars KITTI recipe: exact rotated-BEV NMS,
class-agnostic, IoU 0.01 (any real overlap between two boxes means one is a
duplicate — vehicles do not interpenetrate). Rotated NMS clips every candidate pair
whose axis-aligned bounds touch in one batched tensor call on the boxes' device
(:mod:`perceptnet.geometry.rotated_torch`), then runs the greedy sweep: about a
millisecond for a frame's few hundred candidates. ``rotated=False`` uses torchvision's C++ NMS on the
axis-aligned ("standup") BEV rectangles instead (original PointPillars configs, at a
higher IoU such as 0.5).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from perceptnet.geometry.rotated_torch import pairwise_bev_iou
from perceptnet.models.lidar_branch import apply_direction, decode_box_predictions
from perceptnet.profiling import stage


def bev_standup_boxes(boxes: torch.Tensor) -> torch.Tensor:
    """Axis-aligned BEV rectangles ``(N, 4)`` x1,y1,x2,y2 enclosing rotated boxes."""
    x, y, dx, dy, r = boxes[:, 0], boxes[:, 1], boxes[:, 3], boxes[:, 4], boxes[:, 6]
    c, s = torch.cos(r).abs(), torch.sin(r).abs()
    hx = 0.5 * (dx * c + dy * s)
    hy = 0.5 * (dx * s + dy * c)
    return torch.stack([x - hx, y - hy, x + hx, y + hy], dim=1)


def _rotated_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Greedy rotated-BEV NMS. All candidate pairs' exact IoUs come from one batched
    clipping call on the boxes' device; only the cheap greedy sweep runs in NumPy. Equal scores
    keep their input order (a stable sort), so the result is the same on every device."""
    order = torch.sort(scores, descending=True, stable=True).indices
    iou = pairwise_bev_iou(boxes[order].detach())
    suppress = (iou > iou_threshold).cpu().numpy()
    removed = np.zeros(len(order), dtype=bool)
    keep = []
    for i in range(len(order)):
        if not removed[i]:
            keep.append(i)
            removed |= suppress[i]
    return order[torch.as_tensor(keep, dtype=torch.long, device=boxes.device)]


def nms_bev(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    iou_threshold: float = 0.5,
    rotated: bool = False,
) -> torch.Tensor:
    """Indices of boxes kept by (per-class when ``labels`` is given) BEV NMS, by score."""
    if len(boxes) == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)
    if rotated:
        if labels is None:
            return _rotated_nms(boxes, scores, iou_threshold)
        kept = []
        for c in torch.unique(labels):
            idx = torch.nonzero(labels == c, as_tuple=True)[0]
            kept.append(idx[_rotated_nms(boxes[idx], scores[idx], iou_threshold)])
        keep = torch.sort(torch.cat(kept)).values                     # input order, then by score
        return keep[torch.sort(scores[keep], descending=True, stable=True).indices]

    from torchvision.ops import batched_nms, nms

    standup = bev_standup_boxes(boxes).float()
    if labels is None:
        return nms(standup, scores.float(), iou_threshold)
    return batched_nms(standup, scores.float(), labels, iou_threshold)


def decode_detections(
    cls_preds: torch.Tensor,
    box_preds: torch.Tensor,
    dir_preds: Optional[torch.Tensor],
    anchors: torch.Tensor,
    score_threshold: float = 0.1,
    nms_pre: int = 1000,
    nms_iou: float = 0.01,
    max_detections: int = 100,
    dir_offset: float = 0.78539,
    num_dir_bins: int = 2,
    rotated_nms: bool = True,
    class_agnostic: bool = True,
) -> dict:
    """Decode one frame's flattened head outputs into detections.

    Args:
        cls_preds: ``(A, num_classes)`` logits.
        box_preds: ``(A, 7)`` residuals, or ``(A, 9)`` with a velocity (nuScenes, ADR-013).
        dir_preds: ``(A, num_dir_bins)`` direction logits, or ``None`` to skip.
        anchors: ``(A, 7)``.

    Returns ``{boxes (N,7), scores (N,), labels (N,), anchor_idx (N,)}`` sorted by
    descending score, plus ``velocity (N, 2)`` for a model that predicts it; ``anchor_idx``
    indexes the input anchors.
    """
    with stage("decode"):
        scores_all = torch.sigmoid(cls_preds)
        scores, labels = scores_all.max(dim=1)
        idx = torch.nonzero(scores >= score_threshold, as_tuple=True)[0]           # in anchor order
        # best first, equal scores in anchor order (a stable sort of anchor-ordered candidates):
        # the same candidates on every device, as the TensorRT plugins must produce (ADR-010)
        idx = idx[torch.sort(scores[idx], descending=True, stable=True).indices[:nms_pre]]

        boxes = decode_box_predictions(box_preds[idx], anchors[idx])
        velocity = boxes[:, 7:9] if boxes.shape[1] > 7 else None
        boxes = boxes[:, :7]
        if dir_preds is not None:
            boxes = apply_direction(boxes, dir_preds[idx], dir_offset, num_dir_bins)
        scores, labels = scores[idx], labels[idx]

    with stage("nms"):
        keep = nms_bev(boxes, scores, None if class_agnostic else labels, nms_iou,
                       rotated=rotated_nms)[:max_detections]
    det = {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep], "anchor_idx": idx[keep]}
    if velocity is not None:
        det["velocity"] = velocity[keep]
    return det
