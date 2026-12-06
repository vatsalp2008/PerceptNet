"""CenterPillar: PointPillars' pillars and backbone with CenterPoint-style center heads and a stride-1
path for small objects (plan A2, ADR-012).

What it keeps from :class:`~perceptnet.models.lidar_branch.PointPillars`: the spec's pillar grid
and caps, the pillar feature net and the scatter (so the TensorRT pre-processing plugins apply
unchanged) and ``Backbone2D``, whose stride-2 output is also the fusion head's BEV feature map.

What it replaces: the anchor head. Objects are found as peaks of per-class heatmaps, in head
groups at their own stride. By default cars are found at stride 2 (0.32 m cells), pedestrians
and cyclists at stride 1 (0.16 m), on a high-resolution path: a stem on the pseudo-image plus the
backbone features upsampled back to the pillar grid, as the PointPillars paper's separate network
for small objects. At every cell a group predicts:

    heatmap (one per class) · offset (2) · z (1) · log size (3) · sin, cos of the heading (2) · IoU (1)

Decoding needs no anchors and no rotated NMS for duplicates: sigmoid, 3x3 max-pool peaks, the top
``topk`` per group, scores rectified with the predicted IoU (``score^(1-a) * iou^a`` per class),
then the same class-agnostic NMS the anchor model uses for the rare peaks of one object that
survive. :meth:`CenterPillar.detect` returns what ``PerceptNet.propose`` returns for PointPillars
(boxes, scores, labels, per-class probabilities, BEV features), so fusion, tracking, the ROS node
and the benchmark work unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from perceptnet.models.lidar_branch import Backbone2D, PillarFeatureNet, PointPillars, PointPillarsConfig, feature_map_size
from perceptnet.profiling import stage

REG_CHANNELS = 8          # offset x, y · z · log dx, dy, dz · sin, cos


@dataclass
class CenterPillarConfig(PointPillarsConfig):
    # head groups: (class indices, stride); stride 1 is the pillar grid, 2 the backbone's output
    head_groups: Sequence[Sequence] = field(default_factory=lambda: (((0,), 2), ((1, 2), 1)))
    hires_channels: int = 64          # width of the stride-1 path
    head_channels: int = 64           # width of each group's shared head convolution
    gaussian_overlap: float = 0.1     # CenterNet heatmap radius (CenterPoint's KITTI setting)
    min_radius: int = 2               # cells
    max_objects: int = 128            # targets per group and frame
    code_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    iou_alpha: Sequence[float] = (0.5, 0.5, 0.5)   # score rectification per class (chosen on dev)
    topk: int = 500                   # peaks kept per group before thresholding


def group_grid(cfg: CenterPillarConfig, stride: int):
    """``(H, W)`` of a head group's maps: the pillar grid at stride 1, the backbone's at stride 2."""
    if stride == 1:
        nx, ny = cfg.grid_size
        return ny, nx
    if stride == 2:
        return feature_map_size(cfg)
    raise ValueError(f"head stride must be 1 or 2, got {stride}")


def _conv(cin, cout, k=3, eps=1e-5, momentum=0.1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout, eps=eps, momentum=momentum),
                         nn.ReLU(inplace=True))


class CenterGroupHead(nn.Module):
    """One group's maps from its features: a shared 3x3 convolution, then 1x1 outputs."""

    def __init__(self, cin: int, num_classes: int, channels: int, eps=1e-5, momentum=0.1):
        super().__init__()
        self.shared = _conv(cin, channels, eps=eps, momentum=momentum)
        self.heatmap = nn.Conv2d(channels, num_classes, 1)
        self.reg = nn.Conv2d(channels, REG_CHANNELS, 1)
        self.iou = nn.Conv2d(channels, 1, 1)
        nn.init.constant_(self.heatmap.bias, -2.19)          # CenterNet: initial probability 0.1

    def forward(self, x):
        x = self.shared(x)
        return self.heatmap(x), self.reg(x), self.iou(x)


class CenterPillar(PointPillars):
    """PointPillars' pillars and backbone, CenterPoint-style heads per group (see the module doc)."""

    def __init__(self, cfg: CenterPillarConfig | None = None):
        nn.Module.__init__(self)
        self.cfg = c = cfg or CenterPillarConfig()
        self.pfn = PillarFeatureNet(c)
        self.backbone = Backbone2D(c.pillar_feat_channels, layer_nums=c.backbone_layer_nums,
                                   pad_multiple=c.bev_pad_multiple, eps=c.norm_eps, momentum=c.norm_momentum)
        kw = dict(eps=c.norm_eps, momentum=c.norm_momentum)
        self.groups = [(tuple(int(i) for i in classes), int(stride)) for classes, stride in c.head_groups]
        self.needs_hires = any(s == 1 for _, s in self.groups)
        if self.needs_hires:
            h = c.hires_channels
            self.stem = _conv(c.pillar_feat_channels, h, **kw)
            self.up = nn.Sequential(nn.ConvTranspose2d(self.backbone.out_channels, h, 2, stride=2, bias=False),
                                    nn.BatchNorm2d(h, eps=c.norm_eps, momentum=c.norm_momentum), nn.ReLU(inplace=True))
            self.fuse = _conv(2 * h, h, **kw)
        self.heads = nn.ModuleList([
            CenterGroupHead(c.hires_channels if s == 1 else self.backbone.out_channels, len(classes), c.head_channels, **kw)
            for classes, s in self.groups])
        self.dense_backend = None

    def dense(self, bev: torch.Tensor) -> dict:
        """Backbone and heads on a BEV pseudo-image: ``{bev_features, heatmap_g, reg_g, iou_g}`` per
        group g (or the ``dense_backend`` stand-in)."""
        with stage("dense"):
            if self.dense_backend is not None:
                return self.dense_backend(bev)
            features = self.backbone(bev)
            out = {"bev_features": features}
            hires = None
            if self.needs_hires:
                ny, nx = bev.shape[-2:]
                up = self.up(features)[..., :ny, :nx]
                hires = self.fuse(torch.cat([self.stem(bev), up], dim=1))
            for g, ((_, stride), head) in enumerate(zip(self.groups, self.heads)):
                hm, reg, iou = head(hires if stride == 1 else features)
                out[f"heatmap_{g}"], out[f"reg_{g}"], out[f"iou_{g}"] = hm, reg, iou
            return out

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def detect(self, points: torch.Tensor, score_threshold: float = 0.1, nms_iou: float = 0.01,
               max_detections: int = 100, rotated_nms: bool = True, class_agnostic: bool = True, **_) -> dict:
        """One frame's detections in ``PerceptNet.propose``'s format: ``boxes (N,7), scores, labels,
        class_probs (N, C), features (N, 384), bev_features``."""
        from perceptnet.models.perceptnet import gather_bev_features
        from perceptnet.models.postprocess import nms_bev

        out = self([points])
        with stage("decode"):
            det = decode_center(out, self.cfg, self.groups, score_threshold)
        with stage("nms"):
            keep = nms_bev(det["boxes"], det["scores"], None if class_agnostic else det["labels"], nms_iou,
                           rotated=rotated_nms)[:max_detections]
        det = {k: v[keep] for k, v in det.items()}
        with stage("gather"):
            det["features"] = gather_bev_features(out["bev_features"], det["boxes"], self.cfg)
        det["bev_features"] = out["bev_features"]
        return det


def decode_center(out: dict, cfg: CenterPillarConfig, groups, score_threshold: float = 0.1) -> dict:
    """Detections of one frame (batch 1) from the head maps, best first: ``boxes (N,7), scores (N,)
    (IoU-rectified), labels (N,), class_probs (N, C)``. A detection's class probabilities are the
    heatmaps at its peak cell for its own group's classes, and for another group's at the cell
    under its center on that group's grid."""
    x0, y0 = cfg.pc_range[0], cfg.pc_range[1]
    vx, vy = cfg.voxel_size[0], cfg.voxel_size[1]
    alpha = torch.as_tensor(cfg.iou_alpha, dtype=torch.float32)
    heats = [torch.sigmoid(out[f"heatmap_{g}"][0].float()) for g in range(len(groups))]
    boxes, scores, labels, probs = [], [], [], []
    for g, (classes, stride) in enumerate(groups):
        heat = heats[g]
        C, H, W = heat.shape
        peaks = heat * (F.max_pool2d(heat[None], 3, stride=1, padding=1)[0] == heat)
        k = min(cfg.topk, C * H * W)
        score, idx = torch.topk(peaks.reshape(-1), k)
        cls, cell = idx // (H * W), idx % (H * W)
        row, col = cell // W, cell % W
        reg = out[f"reg_{g}"][0].float()[:, row, col]                          # (8, k)
        iou = torch.sigmoid(out[f"iou_{g}"][0, 0].float()[row, col]).clamp(0, 1)
        u, v = col.float() + reg[0], row.float() + reg[1]                      # center in this grid's cells
        dims = torch.exp(reg[3:6].clamp(max=5.0))
        box = torch.stack([x0 + u * (vx * stride), y0 + v * (vy * stride), reg[2], dims[0], dims[1], dims[2],
                           torch.atan2(reg[6], reg[7])], dim=1)
        label = torch.as_tensor(classes, device=heat.device)[cls]
        p = box.new_zeros((k, cfg.num_classes))
        for g2, (classes2, stride2) in enumerate(groups):
            heat2 = heats[g2]
            if g2 == g:
                r2, c2 = row, col
            else:
                c2 = (u * stride / stride2).floor().long().clamp(0, heat2.shape[2] - 1)
                r2 = (v * stride / stride2).floor().long().clamp(0, heat2.shape[1] - 1)
            for j, c in enumerate(classes2):
                p[:, c] = heat2[j, r2, c2]
        a = alpha.to(heat.device)[label]
        rectified = score.pow(1 - a) * iou.pow(a)
        keep = rectified >= score_threshold
        boxes.append(box[keep])
        scores.append(rectified[keep])
        labels.append(label[keep])
        probs.append(p[keep])
    boxes, scores, labels, probs = torch.cat(boxes), torch.cat(scores), torch.cat(labels), torch.cat(probs)
    order = torch.sort(scores, descending=True, stable=True).indices
    return {"boxes": boxes[order], "scores": scores[order], "labels": labels[order], "class_probs": probs[order]}


def build_centerpillar_config(model_cfg: dict, **overrides) -> CenterPillarConfig:
    """A :class:`CenterPillarConfig` from the YAML ``model:`` section (lists -> tuples)."""
    merged = {k: v for k, v in {**model_cfg, **overrides}.items() if k != "type"}
    if "head_groups" in merged:
        merged["head_groups"] = tuple((tuple(g["classes"]), int(g["stride"])) if isinstance(g, dict) else
                                      (tuple(g[0]), int(g[1])) for g in merged["head_groups"])
    return CenterPillarConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in merged.items()})
