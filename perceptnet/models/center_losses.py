"""CenterPillar's loss (plan A2, ADR-012), per head group, summed:

* **heatmap:** CenterNet's focal loss (``alpha`` 2, ``beta`` 4) on the per-class heatmaps, over the
  number of objects;
* **regression:** L1 on offset, z, log size, sine and cosine at the objects' center cells, weighted
  per component (``code_weights``), over the number of objects;
* **IoU:** L1 between the predicted IoU (sigmoid) and the 3D IoU of the box decoded at the center
  cell with its ground truth (computed without gradient), as in CIA-SSD / AFDet.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from perceptnet.models.centerpillar import CenterPillarConfig


def focal_heatmap_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0,
                       weight=None) -> torch.Tensor:
    """CenterNet's penalty-reduced focal loss, summed (normalize outside); ``weight`` per cell
    (0 around ignored objects)."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    pos_loss = torch.log(p) * (1 - p).pow(alpha) * pos
    neg_loss = torch.log(1 - p) * p.pow(alpha) * (1 - target).pow(beta) * (1 - pos)
    loss = pos_loss + neg_loss
    if weight is not None:
        loss = loss * weight
    return -loss.sum()


def gather_cells(maps: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``(B, C, H, W)`` maps at flat cell ``index (B, K)`` -> ``(B, K, C)``."""
    B, C = maps.shape[:2]
    flat = maps.reshape(B, C, -1)
    return torch.gather(flat, 2, index[:, None, :].expand(B, C, index.shape[1])).transpose(1, 2)


def decode_cells(reg: torch.Tensor, index: torch.Tensor, cfg: CenterPillarConfig, stride: int, width: int) -> torch.Tensor:
    """Boxes ``(B, K, 7)`` decoded at the cells ``index`` from the regression maps' values ``reg (B, K, 8)``."""
    row = torch.div(index, width, rounding_mode="floor").float()
    col = (index % width).float()
    x = cfg.pc_range[0] + (col + reg[..., 0]) * (cfg.voxel_size[0] * stride)
    y = cfg.pc_range[1] + (row + reg[..., 1]) * (cfg.voxel_size[1] * stride)
    dims = torch.exp(reg[..., 3:6].clamp(max=5.0))
    heading = torch.atan2(reg[..., 6], reg[..., 7])
    return torch.cat([x[..., None], y[..., None], reg[..., 2:3], dims, heading[..., None]], dim=-1)


class CenterPillarLoss(nn.Module):
    def __init__(self, cfg: CenterPillarConfig, heatmap_weight: float = 1.0, reg_weight: float = 2.0,
                 iou_weight: float = 1.0, alpha: float = 2.0, beta: float = 4.0):
        super().__init__()
        self.cfg = cfg
        self.heatmap_weight, self.reg_weight, self.iou_weight = heatmap_weight, reg_weight, iou_weight
        self.alpha, self.beta = alpha, beta
        self.register_buffer("code_weights", torch.as_tensor(cfg.code_weights, dtype=torch.float32), persistent=False)

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        from perceptnet.geometry.rotated_torch import iou_3d_cross

        dev = out["bev_features"].device
        total = {"heatmap_loss": torch.zeros((), device=dev), "reg_loss": torch.zeros((), device=dev),
                 "iou_loss": torch.zeros((), device=dev)}
        for g, (_, stride) in enumerate(self.cfg.head_groups):
            heat_t = batch[f"heatmap_{g}"].to(dev, non_blocking=True)
            index = batch[f"index_{g}"].to(dev, non_blocking=True)
            mask = batch[f"mask_{g}"].to(dev, non_blocking=True)
            reg_t = batch[f"reg_{g}"].to(dev, non_blocking=True)
            box_t = batch[f"box_{g}"].to(dev, non_blocking=True)
            n = mask.sum().clamp(min=1.0)
            weight = batch.get(f"heatmap_weight_{g}")
            weight = None if weight is None else weight.to(dev, non_blocking=True)
            total["heatmap_loss"] = total["heatmap_loss"] + focal_heatmap_loss(out[f"heatmap_{g}"], heat_t,
                                                                               self.alpha, self.beta, weight) / n
            reg = gather_cells(out[f"reg_{g}"].float(), index)                       # (B, K, 8)
            l1 = (reg - reg_t).abs() * self.code_weights.to(dev) * mask[..., None]
            total["reg_loss"] = total["reg_loss"] + l1.sum() / n
            iou_pred = torch.sigmoid(gather_cells(out[f"iou_{g}"].float(), index)[..., 0])
            with torch.no_grad():
                W = out[f"reg_{g}"].shape[-1]
                pred = decode_cells(reg.detach(), index, self.cfg, int(stride), W)
                valid = mask > 0
                iou_t = torch.zeros_like(iou_pred)
                if valid.any():
                    a, b = pred[valid], box_t[valid]
                    iou_t[valid] = torch.diagonal(iou_3d_cross(a, b)).clamp(0, 1)
            total["iou_loss"] = total["iou_loss"] + ((iou_pred - iou_t).abs() * mask).sum() / n
        total["loss"] = (self.heatmap_weight * total["heatmap_loss"] + self.reg_weight * total["reg_loss"]
                         + self.iou_weight * total["iou_loss"])
        return total


def center_training_step(model, batch: Dict, loss_fn: CenterPillarLoss, device) -> Dict[str, torch.Tensor]:
    """Forward a collated batch through CenterPillar and return the loss dict (no backward)."""
    out = model([p.to(device, non_blocking=True) for p in batch["points"]])
    return loss_fn(out, batch)
