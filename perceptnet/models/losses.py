"""PointPillars losses: focal (classification) + smooth-L1 (box) + direction.

These match the spec's "Focal loss (cls) + SmoothL1 (reg) + heading" recipe and are
numerically unit-tested. The heading term uses SECOND's sin-difference encoding
(:func:`add_sin_difference`) together with a 2-bin direction classifier. They consume *assigned* targets from
:mod:`perceptnet.models.target_assigner`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sigmoid_focal_loss(
    logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Sigmoid focal loss (RetinaNet). ``targets`` is a 0/1 float tensor of ``logits`` shape."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def add_sin_difference(pred: torch.Tensor, target: torch.Tensor, dim: int = 6):
    """Replace the heading column so the box loss sees ``sin(pred - target)``.

    ``sin(a)cos(b)`` and ``cos(a)sin(b)`` differ by ``sin(a - b)``, so a smooth-L1 on the
    rewritten columns penalizes the heading error modulo pi: a box regressed facing the
    wrong way along the same axis costs nothing here, and the direction classifier
    resolves that half-turn instead (SECOND, Yan et al. 2018).
    """
    p, t = pred[..., dim:dim + 1], target[..., dim:dim + 1]
    p_new = torch.sin(p) * torch.cos(t)
    t_new = torch.cos(p) * torch.sin(t)
    pred = torch.cat([pred[..., :dim], p_new, pred[..., dim + 1:]], dim=-1)
    target = torch.cat([target[..., :dim], t_new, target[..., dim + 1:]], dim=-1)
    return pred, target


def smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, beta: float = 1.0 / 9.0,
                   reduction: str = "mean") -> torch.Tensor:
    """Smooth-L1 (Huber-like) regression loss."""
    diff = torch.abs(pred - target)
    loss = torch.where(diff < beta, 0.5 * diff ** 2 / beta, diff - 0.5 * beta)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


class PointPillarsLoss(torch.nn.Module):
    """Weighted sum of classification, box-regression, and direction losses.

    Expects flattened, anchor-aligned predictions and targets:
        cls_preds   (A, num_classes)     box_preds (A, 7)     dir_preds (A, 2)
        cls_targets (A,) int (-1 ignore, 0..nc-1; nc == background omitted via mask)
        box_targets (A, 7)               dir_targets (A,) int
    """

    def __init__(self, num_classes: int = 3, cls_weight: float = 1.0,
                 box_weight: float = 2.0, dir_weight: float = 0.2, sin_difference: bool = True,
                 normalize: str = "batch", code_weights=None):
        super().__init__()
        # per box number, e.g. nine with a velocity: [1, 1, 1, 1, 1, 1, 1, 0.2, 0.2] (OpenPCDet's
        # nuScenes PointPillars). None weighs every number 1.
        self.register_buffer("code_weights", None if code_weights is None
                             else torch.as_tensor(code_weights, dtype=torch.float32), persistent=False)
        if normalize not in ("batch", "frame"):
            raise ValueError(f"normalize must be 'batch' or 'frame', got {normalize!r}")
        self.num_classes = num_classes
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.dir_weight = dir_weight
        self.sin_difference = sin_difference
        # "batch": sums divided by the positives of the whole batch (the first models).
        # "frame": each frame's sums divided by its own positives, then averaged over frames
        # (OpenPCDet), so a frame with few objects weighs as much as a crowded one.
        self.normalize = normalize

    def forward(self, cls_preds, box_preds, dir_preds, cls_targets, box_targets, dir_targets,
                batch_size: int = 1) -> dict:
        positives = cls_targets >= 0
        valid = cls_targets > -2          # -2 reserved for "ignore"
        if self.normalize == "frame":
            # anchors are flattened frame by frame: weight each anchor by 1 / its frame's positives
            per_frame = positives.reshape(batch_size, -1)
            norm = per_frame.sum(1, keepdim=True).clamp(min=1).float()
            weight = (1.0 / norm).expand_as(per_frame).reshape(-1)
            scale = 1.0 / batch_size
        else:
            weight = None
            scale = 1.0 / positives.sum().clamp(min=1).float()

        # classification: one-hot over valid anchors (background = all-zero row)
        cls_onehot = torch.zeros_like(cls_preds)
        pos_idx = positives.nonzero(as_tuple=True)[0]
        cls_onehot[pos_idx, cls_targets[pos_idx]] = 1.0
        if weight is None:
            cls_loss = sigmoid_focal_loss(cls_preds[valid], cls_onehot[valid], reduction="sum") * scale
        else:
            per_anchor = sigmoid_focal_loss(cls_preds[valid], cls_onehot[valid], reduction="none").sum(1)
            cls_loss = (per_anchor * weight[valid]).sum() * scale

        # box + direction only on positives
        if positives.any():
            bp, bt = box_preds[positives], box_targets[positives]
            if self.sin_difference:
                bp, bt = add_sin_difference(bp, bt)
            if self.code_weights is not None:
                if len(self.code_weights) != bp.shape[-1]:
                    raise ValueError(f"loss.code_weights has {len(self.code_weights)} numbers, the boxes "
                                     f"{bp.shape[-1]}")
                cw = self.code_weights.to(bp.device)
                bp, bt = bp * cw, bt * cw                   # smooth-L1 of scaled numbers, as OpenPCDet
            if weight is None:
                box_loss = smooth_l1_loss(bp, bt, reduction="sum") * scale
                dir_loss = F.cross_entropy(dir_preds[positives], dir_targets[positives])
            else:
                w = weight[positives]
                box_loss = (smooth_l1_loss(bp, bt, reduction="none").sum(1) * w).sum() * scale
                dir_loss = (F.cross_entropy(dir_preds[positives], dir_targets[positives], reduction="none")
                            * w).sum() * scale
        else:
            box_loss = box_preds.sum() * 0.0
            dir_loss = dir_preds.sum() * 0.0

        total = self.cls_weight * cls_loss + self.box_weight * box_loss + self.dir_weight * dir_loss
        return {"loss": total, "cls_loss": cls_loss, "box_loss": box_loss, "dir_loss": dir_loss}
