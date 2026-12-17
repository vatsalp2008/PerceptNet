"""PointPillars LiDAR branch — pure PyTorch (no spconv / custom CUDA).

PointPillars operates on a *dense* BEV pseudo-image, so it needs no sparse 3D
convolution library. Keeping it pure PyTorch means the module imports and runs a
forward pass on CPU/MPS (shape-testable here) while still training on a CUDA box.
See ADR-002.

Pipeline (Module 3 of the spec):
  1. Pillar Feature Net : group points into BEV pillars, augment to 9-d features,
     PointNet MLP -> max-pool -> one 64-d vector per pillar.
  2. Scatter           : place pillar vectors back onto the BEV grid -> pseudo-image.
  3. Backbone (2D CNN) : SECOND/SSD-style top-down + upsample, multi-scale concat.
  4. Anchor head       : per-location class scores, 7-d box regression, direction.

Box code is the canonical ``[x, y, z, dx, dy, dz, heading]`` (LiDAR frame).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from perceptnet.profiling import stage


def float32_reciprocal(value: float) -> float:
    """``1 / value`` rounded as float32 arithmetic rounds it (exact as a Python float)."""
    import numpy as np

    return float(np.float32(1.0) / np.float32(value))


@dataclass
class PointPillarsConfig:
    num_point_features: int = 4                       # x, y, z, intensity
    voxel_size: Sequence[float] = (0.16, 0.16, 4.0)
    pc_range: Sequence[float] = (0.0, -40.0, -3.0, 70.4, 40.0, 1.0)  # xmin..zmax
    max_points_per_pillar: int = 100
    max_pillars: int = 12000
    pillar_feat_channels: int = 64
    num_classes: int = 3
    num_rotations: int = 2                            # 0 and 90 degrees
    # anchor dimensions [dx, dy, dz] and z-center per class (Car, Ped, Cyclist)
    anchor_sizes: Sequence[Sequence[float]] = field(
        default_factory=lambda: [[3.9, 1.6, 1.56], [0.8, 0.6, 1.73], [1.76, 0.6, 1.73]]
    )
    anchor_z: Sequence[float] = (-1.0, -0.6, -0.6)
    anchor_rotations: Sequence[float] = (0.0, 1.5707963)
    # Direction classifier (SECOND/OpenPCDet): the box regressor's heading term is
    # trained with a sin-difference loss, which is blind to a pi flip; a 2-bin
    # classifier picks the half-turn. ``dir_offset`` rotates the bin boundary away
    # from 0/pi, where KITTI headings cluster, so boxes rarely sit on the boundary.
    dir_offset: float = 0.78539
    num_dir_bins: int = 2
    # Details where PointPillars implementations differ. The defaults reproduce the first
    # PerceptNet model; configs/kitti_pointpillars.yaml selects the values of the paper
    # and OpenPCDet's reference implementation (ADR-002).
    backbone_layer_nums: Sequence[int] = (2, 4, 4)   # 3x3 convs after each block's strided conv
    # Pad the pseudo-image to a multiple of this before the backbone, so every up-sampled
    # branch lands exactly on the first block's grid (8 = the backbone's total stride). 0
    # resizes the branches instead, which shifts the deepest features when the grid is
    # not a multiple of 8 (the spec's 80 m y-range gives 500 pillars).
    bev_pad_multiple: int = 0
    pfn_center_z: bool = False         # add the point's z offset from the pillar center (10 features)
    pfn_mask_after_relu: bool = True   # zero padded slots after the ReLU (False: as OpenPCDet)
    norm_eps: float = 1e-5             # BatchNorm eps / momentum (OpenPCDet: 1e-3 / 0.01)
    norm_momentum: float = 0.1
    # Run the PFN once over every frame's pillars ("batch", as OpenPCDet), so its BatchNorm
    # statistics in training come from the whole batch; "frame" (the first models) runs it per
    # frame, where with 100 mostly empty slots per pillar BatchNorm acts like instance
    # normalization. Evaluation (running statistics) gives the same output either way.
    pfn_batch_norm: str = "frame"
    # Regress each box's ground-plane velocity (vx, vy) as two more box numbers (nuScenes,
    # ADR-013). They are predicted directly, not relative to the anchor.
    velocity: bool = False

    @property
    def box_code_size(self) -> int:
        """Numbers per box: x, y, z, l, w, h, heading, then vx, vy with ``velocity``."""
        return 9 if self.velocity else 7

    @property
    def grid_size(self):
        """(nx, ny) — pseudo-image width (x) and height (y)."""
        nx = int(round((self.pc_range[3] - self.pc_range[0]) / self.voxel_size[0]))
        ny = int(round((self.pc_range[4] - self.pc_range[1]) / self.voxel_size[1]))
        return nx, ny

    @property
    def num_anchors_per_loc(self) -> int:
        return self.num_classes * self.num_rotations


def feature_map_size(cfg: PointPillarsConfig):
    """``(H, W)`` of the head's output maps for this config.

    ``Backbone2D`` downsamples by 2 in its first block (3x3 conv, stride 2, padding 1
    -> ``ceil(n / 2)``) and upsamples every branch back to that resolution, so the
    head runs at half the pillar-grid resolution. Lets data workers build anchors and
    targets without running the network.
    """
    nx, ny = cfg.grid_size
    return (ny + 1) // 2, (nx + 1) // 2


# --------------------------------------------------------------------------- #
# 1. Pillarization (pure indexing — unit-tested)
# --------------------------------------------------------------------------- #
def points_to_pillars(points: torch.Tensor, cfg: PointPillarsConfig):
    """Group an ``(N, C)`` point cloud into pillars.

    Returns:
        voxels: ``(P, max_points, C)``
        coords: ``(P, 2)`` integer ``(iy, ix)`` BEV grid indices
        num_points: ``(P,)`` valid points per pillar (clamped to ``max_points``)

    Runs where the points are on CUDA (so only the raw cloud crosses the bus, not the
    much larger pillar tensor), otherwise on CPU: index-heavy ``unique``/scatter are
    unreliable on MPS. The model moves the returned pillars to its device.
    """
    points = torch.as_tensor(points, dtype=torch.float32)
    if points.device.type != "cuda":
        points = points.cpu()
    dev = points.device
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    vx, vy = cfg.voxel_size[0], cfg.voxel_size[1]
    nx, ny = cfg.grid_size
    C = points.shape[1]

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    in_range = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (z >= z0) & (z < z1)
    pts = points[in_range]
    if len(pts) == 0:
        return (
            torch.zeros((0, cfg.max_points_per_pillar, C), device=dev),
            torch.zeros((0, 2), dtype=torch.long, device=dev),
            torch.zeros((0,), dtype=torch.long, device=dev),
        )

    # multiply by the float32 reciprocal, written out: what PyTorch does on CUDA for a division by
    # a Python number, so CPU, CUDA and the TensorRT plugin assign boundary points alike (ADR-010)
    ix = ((pts[:, 0] - x0) * float32_reciprocal(vx)).floor().long().clamp(0, nx - 1)
    iy = ((pts[:, 1] - y0) * float32_reciprocal(vy)).floor().long().clamp(0, ny - 1)
    keys = iy * nx + ix

    unique_keys, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    P = len(unique_keys)

    # within-pillar slot index for each point (stable sort by pillar)
    order = torch.argsort(inverse, stable=True)
    sorted_inv = inverse[order]
    group_start = torch.zeros(P, dtype=torch.long, device=dev)
    group_start[1:] = torch.cumsum(counts, 0)[:-1]
    within = torch.arange(len(pts), device=dev) - group_start[sorted_inv]
    keep = within < cfg.max_points_per_pillar

    voxels = torch.zeros((P, cfg.max_points_per_pillar, C), device=dev)
    sel = order[keep]
    voxels[sorted_inv[keep], within[keep]] = pts[sel]

    num_points = counts.clamp(max=cfg.max_points_per_pillar)
    coords = torch.stack([unique_keys // nx, unique_keys % nx], dim=1)  # (iy, ix)

    # cap the number of pillars: the densest, equal counts by cell index (unique keys, so the same
    # pillars on every device, as the TensorRT plugin must pick them; ADR-010)
    if P > cfg.max_pillars:
        key = (cfg.max_points_per_pillar - num_points) * (nx * ny) + unique_keys
        top = torch.argsort(key)[: cfg.max_pillars]
        voxels, coords, num_points = voxels[top], coords[top], num_points[top]
    return voxels, coords, num_points


class PillarFeatureNet(nn.Module):
    """Augment per-point features to 9-d (10-d with ``pfn_center_z``), run a PointNet
    MLP, max-pool per pillar."""

    def __init__(self, cfg: PointPillarsConfig):
        super().__init__()
        self.cfg = cfg
        # + xc,yc,zc (cluster) + xp,yp (center) [+ zp]
        in_ch = cfg.num_point_features + 5 + int(cfg.pfn_center_z)
        self.linear = nn.Linear(in_ch, cfg.pillar_feat_channels, bias=False)
        self.norm = nn.BatchNorm1d(cfg.pillar_feat_channels, eps=cfg.norm_eps, momentum=cfg.norm_momentum)

    def forward(self, voxels: torch.Tensor, coords: torch.Tensor, num_points: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        if voxels.shape[0] == 0:
            return torch.zeros((0, cfg.pillar_feat_channels), device=voxels.device)

        P, T, _ = voxels.shape
        xyz = voxels[:, :, :3]
        valid = (torch.arange(T, device=voxels.device)[None, :] < num_points[:, None]).float()  # (P,T)

        # cluster offset: distance from the mean of the pillar's points
        mean = (xyz * valid[..., None]).sum(1) / num_points.clamp(min=1)[:, None]
        f_cluster = xyz - mean[:, None, :]

        # pillar-center offset
        vx, vy = cfg.voxel_size[0], cfg.voxel_size[1]
        x0, y0 = cfg.pc_range[0], cfg.pc_range[1]
        cx = coords[:, 1].float() * vx + vx / 2 + x0
        cy = coords[:, 0].float() * vy + vy / 2 + y0
        center = [voxels[:, :, 0] - cx[:, None], voxels[:, :, 1] - cy[:, None]]
        if cfg.pfn_center_z:
            cz = cfg.pc_range[2] + cfg.voxel_size[2] / 2
            center.append(voxels[:, :, 2] - cz)
        f_center = torch.stack(center, dim=2)

        features = torch.cat([voxels, f_cluster, f_center], dim=2)   # (P, T, 9 or 10)
        features = features * valid[..., None]                       # zero padded points

        x = self.linear(features)                                    # (P, T, C)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x = F.relu(x)
        if cfg.pfn_mask_after_relu:
            x = x * valid[..., None]                                 # re-mask after activation
        return x.max(dim=1).values                                   # (P, C)


def scatter_to_bev(pillar_features: torch.Tensor, coords: torch.Tensor, batch_idx: torch.Tensor,
                   batch_size: int, nx: int, ny: int) -> torch.Tensor:
    """Scatter ``(P, C)`` pillar features onto a ``(B, C, ny, nx)`` pseudo-image."""
    C = pillar_features.shape[1]
    canvas = torch.zeros((batch_size, C, ny * nx), device=pillar_features.device, dtype=pillar_features.dtype)
    if pillar_features.shape[0] > 0:
        flat = coords[:, 0] * nx + coords[:, 1]                      # iy*nx + ix
        canvas[batch_idx, :, flat] = pillar_features
    return canvas.view(batch_size, C, ny, nx)


# --------------------------------------------------------------------------- #
# 3. Backbone
# --------------------------------------------------------------------------- #
def _conv_block(in_ch, out_ch, num_extra, stride, eps=1e-5, momentum=0.1):
    """A strided 3x3 conv followed by ``num_extra`` 3x3 convs, each with BN + ReLU."""
    layers = [nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
              nn.BatchNorm2d(out_ch, eps=eps, momentum=momentum), nn.ReLU(inplace=True)]
    for _ in range(num_extra):
        layers += [nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                   nn.BatchNorm2d(out_ch, eps=eps, momentum=momentum), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


def _deconv_block(in_ch, out_ch, stride, eps=1e-5, momentum=0.1):
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, stride, stride=stride, bias=False),
        nn.BatchNorm2d(out_ch, eps=eps, momentum=momentum), nn.ReLU(inplace=True),
    )


class Backbone2D(nn.Module):
    """SECOND/SSD-style top-down backbone with upsampled multi-scale concatenation.

    Three blocks at strides 2, 4 and 8, each a strided conv plus ``layer_nums[i]`` more
    3x3 convs (the paper and OpenPCDet use 3, 5, 5), up-sampled back to stride 2 and
    concatenated. With ``pad_multiple=8`` the input is zero-padded to a multiple of 8, so
    all three branches come out on exactly the same grid, and the output is cropped back
    to ``ceil(H / 2) x ceil(W / 2)``. With ``pad_multiple=0`` the deeper branches are
    resized to the first one's grid instead, which misaligns them by up to a cell or two
    when the input is not a multiple of 8.
    """

    def __init__(self, in_channels: int = 64, layer_nums: Sequence[int] = (2, 4, 4), pad_multiple: int = 0,
                 eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        n1, n2, n3 = layer_nums
        self.pad_multiple = int(pad_multiple)
        self.block1 = _conv_block(in_channels, 64, n1, stride=2, eps=eps, momentum=momentum)
        self.block2 = _conv_block(64, 128, n2, stride=2, eps=eps, momentum=momentum)
        self.block3 = _conv_block(128, 256, n3, stride=2, eps=eps, momentum=momentum)
        self.up1 = _deconv_block(64, 128, stride=1, eps=eps, momentum=momentum)
        self.up2 = _deconv_block(128, 128, stride=2, eps=eps, momentum=momentum)
        self.up3 = _deconv_block(256, 128, stride=4, eps=eps, momentum=momentum)
        self.out_channels = 384

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        if self.pad_multiple:
            m = self.pad_multiple
            x = F.pad(x, (0, (-W) % m, 0, (-H) % m))          # zeros beyond the far x / y edges
        x1 = self.block1(x)
        x2 = self.block2(x1)
        x3 = self.block3(x2)
        u1 = self.up1(x1)
        if self.pad_multiple:
            out = torch.cat([u1, self.up2(x2), self.up3(x3)], dim=1)
            return out[..., : (H + 1) // 2, : (W + 1) // 2]
        size = u1.shape[-2:]
        u2 = F.interpolate(self.up2(x2), size=size, mode="bilinear", align_corners=False)
        u3 = F.interpolate(self.up3(x3), size=size, mode="bilinear", align_corners=False)
        return torch.cat([u1, u2, u3], dim=1)


# --------------------------------------------------------------------------- #
# 4. Anchor head + anchors
# --------------------------------------------------------------------------- #
class AnchorHead(nn.Module):
    """1x1 conv head producing class / box / direction maps."""

    def __init__(self, in_channels: int, cfg: PointPillarsConfig):
        super().__init__()
        self.cfg = cfg
        n_anchor = cfg.num_anchors_per_loc
        self.conv_cls = nn.Conv2d(in_channels, n_anchor * cfg.num_classes, 1)
        self.conv_box = nn.Conv2d(in_channels, n_anchor * cfg.box_code_size, 1)
        self.conv_dir = nn.Conv2d(in_channels, n_anchor * cfg.num_dir_bins, 1)
        self.init_weights()

    def init_weights(self, prior_prob: float = 0.01) -> None:
        """Focal-loss prior (RetinaNet): start every anchor at ~1% foreground.

        Without it the ~300k anchors each start at p=0.5 and the background term of
        the focal loss swamps the first updates (loss in the thousands).
        """
        nn.init.constant_(self.conv_cls.bias, -math.log((1 - prior_prob) / prior_prob))
        nn.init.normal_(self.conv_box.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.conv_box.bias)

    def forward(self, x: torch.Tensor) -> dict:
        return {
            "cls_preds": self.conv_cls(x),
            "box_preds": self.conv_box(x),
            "dir_preds": self.conv_dir(x),
        }


def generate_anchors(feature_h: int, feature_w: int, cfg: PointPillarsConfig) -> torch.Tensor:
    """Generate anchors over a feature map.

    Returns ``(feature_h * feature_w * num_anchors_per_loc, 7)`` boxes in the LiDAR
    frame (canonical box code).
    """
    x0, y0, _, x1, y1, _ = cfg.pc_range
    xs = torch.linspace(x0, x1, feature_w)
    ys = torch.linspace(y0, y1, feature_h)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")          # (H, W)

    anchors = []
    for size, z in zip(cfg.anchor_sizes, cfg.anchor_z):
        for rot in cfg.anchor_rotations:
            a = torch.stack(
                [
                    grid_x, grid_y, torch.full_like(grid_x, z),
                    torch.full_like(grid_x, size[0]),
                    torch.full_like(grid_x, size[1]),
                    torch.full_like(grid_x, size[2]),
                    torch.full_like(grid_x, rot),
                ],
                dim=-1,
            )
            anchors.append(a.reshape(-1, 7))
    # interleave per location: (H*W, num_anchors, 7) -> (H*W*num_anchors, 7)
    return torch.stack(anchors, dim=1).reshape(-1, 7)


def anchor_class_ids(feature_h: int, feature_w: int, cfg: PointPillarsConfig) -> torch.Tensor:
    """Class index of every anchor from :func:`generate_anchors` (same order).

    Within a location anchors run class-major (class 0 at each rotation, then class 1,
    ...), so the class of flat anchor ``i`` is ``(i % A) // num_rotations``.
    """
    per_loc = torch.arange(cfg.num_anchors_per_loc) // cfg.num_rotations
    return per_loc.repeat(feature_h * feature_w)


def limit_period(val, offset: float = 0.5, period: float = math.pi):
    """Wrap ``val`` into ``[-offset * period, (1 - offset) * period)``. Multiplies by the float32
    reciprocal of ``period``, as PyTorch does on CUDA, so every device and the TensorRT plugins
    agree (ADR-010)."""
    return val - torch.floor(val * float32_reciprocal(period) + offset) * period


def direction_targets(headings: torch.Tensor, dir_offset: float = 0.78539, num_bins: int = 2) -> torch.Tensor:
    """Direction-bin class for each heading (target of the direction classifier)."""
    period = 2 * math.pi / num_bins
    offset_rot = limit_period(headings - dir_offset, 0.0, 2 * math.pi)
    return torch.floor(offset_rot / period).long().clamp(0, num_bins - 1)


def apply_direction(boxes: torch.Tensor, dir_logits: torch.Tensor, dir_offset: float = 0.78539,
                    num_bins: int = 2) -> torch.Tensor:
    """Resolve the half-turn ambiguity of decoded headings with the direction classifier.

    The heading is first folded into one bin-width ``[dir_offset, dir_offset + period)``
    and then moved into the predicted bin; the result is wrapped to ``[-pi, pi)``.
    """
    if len(boxes) == 0:
        return boxes
    period = 2 * math.pi / num_bins
    dir_labels = dir_logits.argmax(dim=-1).to(boxes.dtype)
    rot = limit_period(boxes[:, 6] - dir_offset, 0.0, period)
    heading = rot + dir_offset + period * dir_labels
    boxes = boxes.clone()
    boxes[:, 6] = limit_period(heading, 0.5, 2 * math.pi)
    return boxes


def decode_box_predictions(box_preds: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Decode SECOND-style box residuals to absolute boxes.

    Args:
        box_preds: ``(num_anchors, 7)`` residuals ``(dx, dy, dz, dl, dw, dh, dtheta)``, or
            ``(num_anchors, 9)`` with a velocity ``(vx, vy)`` predicted directly (returned as is).
        anchors: ``(num_anchors, 7)`` anchor boxes.
    """
    xa, ya, za, dxa, dya, dza, ra = anchors.unbind(-1)
    diag = torch.sqrt(dxa ** 2 + dya ** 2)
    extra = box_preds[..., 7:]
    tx, ty, tz, tdx, tdy, tdz, tr = box_preds[..., :7].unbind(-1)
    x = tx * diag + xa
    y = ty * diag + ya
    z = tz * dza + za
    dx = torch.exp(tdx) * dxa
    dy = torch.exp(tdy) * dya
    dz = torch.exp(tdz) * dza
    r = tr + ra
    boxes = torch.stack([x, y, z, dx, dy, dz, r], dim=-1)
    return torch.cat([boxes, extra], dim=-1) if extra.shape[-1] else boxes


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class PointPillars(nn.Module):
    """End-to-end PointPillars LiDAR detector (untrained — see Status in README)."""

    def __init__(self, cfg: PointPillarsConfig | None = None):
        super().__init__()
        self.cfg = cfg or PointPillarsConfig()
        self.pfn = PillarFeatureNet(self.cfg)
        c = self.cfg
        self.backbone = Backbone2D(c.pillar_feat_channels, layer_nums=c.backbone_layer_nums,
                                   pad_multiple=c.bev_pad_multiple, eps=c.norm_eps, momentum=c.norm_momentum)
        self.head = AnchorHead(self.backbone.out_channels, self.cfg)
        # Optional replacement for backbone + head (e.g. a TensorRT engine, ADR-004):
        # a callable ``bev (B, C, ny, nx) -> {cls_preds, box_preds, dir_preds,
        # bev_features}``. Pillarization and scatter always stay in PyTorch.
        self.dense_backend = None

    def pseudo_image(self, points_list: List[torch.Tensor]) -> torch.Tensor:
        """Pillarize + PointNet + scatter: point clouds -> ``(B, C, ny, nx)`` BEV image."""
        cfg = self.cfg
        nx, ny = cfg.grid_size
        device = next(self.parameters()).device
        all_vox, all_num, all_feats, all_coords, all_batch = [], [], [], [], []
        for b, points in enumerate(points_list):
            with stage("pillarize"):
                voxels, coords, num_points = points_to_pillars(points, cfg)   # on CUDA if the points are
                voxels = voxels.to(device)
                coords = coords.to(device)
                num_points = num_points.to(device)
            if cfg.pfn_batch_norm == "batch":
                all_vox.append(voxels)
                all_num.append(num_points)
            else:
                with stage("pfn"):
                    all_feats.append(self.pfn(voxels, coords, num_points))
            all_coords.append(coords)
            all_batch.append(torch.full((len(coords),), b, dtype=torch.long, device=device))
        coords = torch.cat(all_coords, 0)
        if cfg.pfn_batch_norm == "batch":                 # one PFN pass: BatchNorm over the whole batch
            with stage("pfn"):
                feats = self.pfn(torch.cat(all_vox, 0), coords, torch.cat(all_num, 0))
        else:
            feats = torch.cat(all_feats, 0)
        with stage("scatter"):
            return scatter_to_bev(feats, coords, torch.cat(all_batch, 0), len(points_list), nx, ny)

    def dense(self, bev: torch.Tensor) -> dict:
        """Backbone + head on a BEV pseudo-image (or the ``dense_backend`` stand-in)."""
        with stage("dense"):
            if self.dense_backend is not None:
                return self.dense_backend(bev)
            features = self.backbone(bev)
            out = self.head(features)
            out["bev_features"] = features            # exposed for the fusion head
            return out

    def forward(self, points_list: List[torch.Tensor]) -> dict:
        """Args: list of ``(N_i, C)`` point clouds (one per batch element)."""
        return self.dense(self.pseudo_image(points_list))

    def get_anchors(self, feature_h: int, feature_w: int) -> torch.Tensor:
        return generate_anchors(feature_h, feature_w, self.cfg)
