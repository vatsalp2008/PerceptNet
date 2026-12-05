"""Training plumbing shared by ``scripts/train_lidar.py`` and ``scripts/train_fusion.py``.

* :func:`build_pointpillars_config` — YAML ``model:`` section -> config dataclass.
* :class:`PointPillarsTargetCollator` — batches samples *and* assigns anchor targets.
  It runs inside DataLoader worker processes, so the CPU-bound BEV-IoU matching
  overlaps with the GPU step instead of stalling it.
* :func:`save_checkpoint` / :func:`load_checkpoint` — full training state (model,
  optimizer, scheduler, AMP scaler, epoch, step), written atomically, so a job killed
  by a cluster time limit resumes where it stopped (``--resume``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from perceptnet.models.lidar_branch import (
    PointPillarsConfig,
    anchor_class_ids,
    feature_map_size,
    generate_anchors,
)
from perceptnet.models.target_assigner import AnchorTargetAssigner


def build_pointpillars_config(model_cfg: dict, **overrides) -> PointPillarsConfig:
    """Build a :class:`PointPillarsConfig` from a YAML dict (lists -> tuples)."""
    merged = {**model_cfg, **overrides}
    return PointPillarsConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in merged.items()})


def build_assigner(assigner_cfg: dict, cfg: PointPillarsConfig) -> AnchorTargetAssigner:
    """Assigner from the YAML ``assigner:`` section (per-class thresholds optional)."""
    a = dict(assigner_cfg or {})
    return AnchorTargetAssigner(
        pos_iou=a.get("pos_iou", 0.6), neg_iou=a.get("neg_iou", 0.45),
        class_pos_iou=a.get("class_pos_iou"), class_neg_iou=a.get("class_neg_iou"),
        dir_offset=cfg.dir_offset, num_dir_bins=cfg.num_dir_bins, iou_mode=a.get("iou_mode", "nearest"),
    )


class PointPillarsTargetCollator:
    """Collate KITTI samples and attach anchor targets for every sample.

    Output keys: ``frame_id``, ``points`` (list), ``boxes_3d`` / ``labels`` (lists),
    and stacked ``cls_targets (B, A)``, ``box_targets (B, A, 7)``, ``dir_targets (B, A)``.
    Anchors are fixed by the config, so they are built once per worker.
    """

    def __init__(self, cfg: PointPillarsConfig, assigner: AnchorTargetAssigner, class_aware: bool = True):
        self.cfg = cfg
        self.assigner = assigner
        self.class_aware = class_aware
        self._anchors = None
        self._anchor_classes = None

    def _ensure_anchors(self):
        if self._anchors is None:
            H, W = feature_map_size(self.cfg)
            self._anchors = generate_anchors(H, W, self.cfg)
            self._anchor_classes = anchor_class_ids(H, W, self.cfg) if self.class_aware else None

    def __call__(self, batch: List[Dict]) -> Dict:
        self._ensure_anchors()
        targets = [
            self.assigner.assign(self._anchors, s["boxes_3d"], s["labels"], self._anchor_classes)
            for s in batch
        ]
        return {
            "frame_id": [s["frame_id"] for s in batch],
            "points": [s["points"] for s in batch],
            "boxes_3d": [s["boxes_3d"] for s in batch],
            "labels": [s["labels"] for s in batch],
            "cls_targets": torch.stack([t["cls_targets"] for t in targets]),
            "box_targets": torch.stack([t["box_targets"] for t in targets]),
            "dir_targets": torch.stack([t["dir_targets"] for t in targets]),
        }


def lidar_training_step(model, batch: Dict, loss_fn, device) -> Dict[str, torch.Tensor]:
    """Forward a collated batch and return the loss dict (no backward)."""
    from perceptnet.models.perceptnet import flatten_head

    out = model([p.to(device, non_blocking=True) for p in batch["points"]])
    cls_p, box_p, dir_p, _, _ = flatten_head(out, model.cfg)
    return loss_fn(
        cls_p.float(), box_p.float(), dir_p.float(),
        batch["cls_targets"].reshape(-1).to(device, non_blocking=True),
        batch["box_targets"].reshape(-1, 7).to(device, non_blocking=True),
        batch["dir_targets"].reshape(-1).to(device, non_blocking=True),
    )


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None,
                    epoch: int = 0, step: int = 0, extra: Optional[dict] = None) -> None:
    """Write the full training state atomically (temp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "step": step,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu") -> dict:
    """Restore training state; returns the checkpoint dict (``epoch`` = epochs done).

    Also accepts a bare ``state_dict`` (weights-only file), in which case only the
    model is restored.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if "model" not in ckpt:                       # weights-only file
        model.load_state_dict(ckpt)
        return {"epoch": 0, "step": 0, "extra": {}}
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def load_model_weights(path, model, map_location="cpu"):
    """Load weights from either a full checkpoint or a bare state_dict."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    return model


def class_list(cfg_dict: dict) -> Sequence[str]:
    return tuple(cfg_dict.get("dataset", {}).get("classes", ("Car", "Pedestrian", "Cyclist")))


# --------------------------------------------------------------------------- #
# Fusion head: proposal targets and loss
# --------------------------------------------------------------------------- #
def jitter_boxes(boxes: torch.Tensor, copies: int, std: Sequence[float], generator=None) -> torch.Tensor:
    """``copies`` noisy versions of each box (extra training proposals).

    ``std`` = (x, y, z in metres, dx, dy, dz as relative scale, heading in radians).
    Gives the head proposals of varying quality around every GT, so it learns to
    re-score and correct boxes even when the trained LiDAR branch's proposals on its
    own training frames are already near-perfect.
    """
    if copies <= 0 or len(boxes) == 0:
        return boxes.new_zeros((0, 7))
    b = boxes.repeat_interleave(copies, dim=0).clone()
    s = torch.as_tensor(std, dtype=b.dtype, device=b.device)
    noise = torch.randn(b.shape, generator=generator, dtype=b.dtype).to(b.device) * s
    b[:, :3] += noise[:, :3]
    b[:, 3:6] *= torch.exp(noise[:, 3:6])
    b[:, 6] += noise[:, 6]
    return b


def fusion_targets(proposals: torch.Tensor, gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
                   num_classes: int, fg_iou: Sequence[float], bg_iou: Sequence[float]) -> dict:
    """Classification / regression targets for second-stage proposals.

    Each proposal takes the GT with the highest 3D IoU. Above that GT's class
    ``fg_iou`` it is foreground (one-hot target, regressed toward the GT); below
    ``bg_iou`` it is background (all-zero target); in between it is ignored.
    Background proposals are what teach the head to *reject* LiDAR false positives.
    """
    from perceptnet.geometry.rotated_torch import iou_3d_cross
    from perceptnet.models.target_assigner import encode_box_residuals

    n = len(proposals)
    dev = proposals.device
    cls_target = torch.zeros((n, num_classes), device=dev)
    cls_weight = torch.ones(n, device=dev)
    reg_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    reg_target = torch.zeros((n, 7), device=dev)
    if n == 0 or len(gt_boxes) == 0:
        return {"cls_target": cls_target, "cls_weight": cls_weight, "reg_mask": reg_mask, "reg_target": reg_target}
    props = proposals.detach().float()
    gt = torch.as_tensor(gt_boxes, dtype=torch.float32).to(dev)
    labels = torch.as_tensor(gt_labels, dtype=torch.long).to(dev)
    iou = iou_3d_cross(props, gt)                     # batched exact 3D IoU on the proposals' device
    best_iou, best_gt = iou.max(dim=1)
    matched_cls = labels[best_gt]
    fg_thr = torch.as_tensor(fg_iou, dtype=torch.float32, device=dev)[matched_cls]
    bg_thr = torch.as_tensor(bg_iou, dtype=torch.float32, device=dev)[matched_cls]
    fg = best_iou >= fg_thr
    ignore = (best_iou >= bg_thr) & ~fg
    cls_target[fg, matched_cls[fg]] = 1.0
    cls_weight[ignore] = 0.0
    reg_mask = fg
    if fg.any():
        reg_target[fg] = encode_box_residuals(gt[best_gt[fg]], props[fg])
    return {"cls_target": cls_target, "cls_weight": cls_weight, "reg_mask": reg_mask, "reg_target": reg_target}


def fusion_loss(fused: dict, targets: dict, box_weight: float = 1.0,
                pos_weight: Optional[Sequence[float]] = None) -> Dict[str, torch.Tensor]:
    """Sigmoid BCE over non-ignored proposals + sin-difference smooth-L1 on foreground.

    ``pos_weight`` (one per class) scales each class's positive term, so a rare class's
    output is not trained mostly as "no" (BCE ``pos_weight``; None = 1 for every class).
    """
    import torch.nn.functional as F

    from perceptnet.models.losses import add_sin_difference, smooth_l1_loss

    logits = fused["cls_logits"]
    dev = logits.device
    w = targets["cls_weight"].to(dev)
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, dtype=logits.dtype, device=dev)
    bce = F.binary_cross_entropy_with_logits(logits, targets["cls_target"].to(dev), reduction="none",
                                             pos_weight=pw).sum(1)
    cls_loss = (bce * w).sum() / w.sum().clamp(min=1.0)
    mask = targets["reg_mask"].to(dev)
    if mask.any():
        p, t = add_sin_difference(fused["box_refine"][mask], targets["reg_target"].to(dev)[mask])
        box_loss = smooth_l1_loss(p, t, reduction="mean")
    else:
        box_loss = fused["box_refine"].sum() * 0.0
    return {"loss": cls_loss + box_weight * box_loss, "cls_loss": cls_loss, "box_loss": box_loss,
            "num_fg": mask.sum()}
