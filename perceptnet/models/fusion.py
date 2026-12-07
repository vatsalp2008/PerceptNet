"""ROI-based late fusion (Module 4).

Camera-guided, LiDAR-refined fusion that mirrors the production Mobileye/Waymo
approach (ADR-001):

  1. Project each 3D LiDAR proposal's box corners into the image to get a 2D ROI.
  2. ROIAlign the camera FPN features at that ROI -> a fixed 7x7 grid -> image vector.
  3. Concatenate [LiDAR feature (128) | image feature (64)] and refine with an MLP
     into a class score + 3D box refinement.

Modality dropout: if the camera is unavailable the image features are zero-filled and
a flag is passed, so the same head runs LiDAR-only with no architecture change
(ADR-006). The projection geometry and the dropout path are pure and unit-tested; the
MLP is untrained (shape-tested).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn

from perceptnet.data.calibration import Calibration
from perceptnet.geometry.boxes import _CORNER_TEMPLATE, boxes_to_corners_3d


def boxes_lidar_to_image_rois(
    boxes: np.ndarray, calib: Calibration, image_shape: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D LiDAR boxes to 2D image ROIs.

    Args:
        boxes: ``(N, 7)`` canonical LiDAR boxes.
        calib: frame calibration.
        image_shape: ``(height, width)``.

    Returns:
        ``(rois (N,4) xyxy clipped to image, valid (N,) bool)``. A box is invalid if
        none of its corners are in front of the camera.
    """
    boxes = np.atleast_2d(np.asarray(boxes, dtype=np.float64))
    n = len(boxes)
    h, w = image_shape[:2]
    if n == 0:
        return np.zeros((0, 4)), np.zeros((0,), dtype=bool)

    corners = boxes_to_corners_3d(boxes).reshape(-1, 3)        # (N*8, 3)
    uv, depth = calib.velo_to_image(corners)
    uv = uv.reshape(n, 8, 2)
    depth = depth.reshape(n, 8)

    # min / max over the corners in front of the camera, vectorized over boxes
    front = depth > 1e-3                                         # (N, 8)
    any_front = front.any(axis=1)
    lo = np.where(front[..., None], uv, np.inf).min(axis=1)     # (N, 2)
    hi = np.where(front[..., None], uv, -np.inf).max(axis=1)
    rois = np.zeros((n, 4))
    rois[any_front] = np.concatenate([lo, hi], axis=1)[any_front]
    rois[:, [0, 2]] = np.clip(rois[:, [0, 2]], 0, w - 1)
    rois[:, [1, 3]] = np.clip(rois[:, [1, 3]], 0, h - 1)
    valid = any_front & (rois[:, 2] > rois[:, 0]) & (rois[:, 3] > rois[:, 1])
    rois[~any_front] = 0.0
    return rois, valid


_DEVICE_TEMPLATES = {}


def _corner_template(device) -> torch.Tensor:
    """The unit box corners on ``device``, copied there once: a copy from the host inside a CUDA
    graph capture would fail (:class:`perceptnet.models.fusion_stage.FusionStage`)."""
    key = str(device)
    if key not in _DEVICE_TEMPLATES:
        _DEVICE_TEMPLATES[key] = torch.as_tensor(_CORNER_TEMPLATE, device=device)
    return _DEVICE_TEMPLATES[key]


def boxes_lidar_to_image_rois_torch(boxes: torch.Tensor, calib: Optional[Calibration], image_shape: Tuple[int, int],
                                    matrices=None):
    """:func:`boxes_lidar_to_image_rois` computed with torch where ``boxes`` are (the GPU, so the
    fusion stage never copies boxes back to the host, plan P4), in the same float64 steps. GPU and
    CPU matrix products may round the last bit of a float64 differently; the ROIs are float32 by
    the time ROIAlign reads them. Returns ``(rois (N, 4) float64, valid (N,) bool)`` on that device.
    ``matrices``: ``calib.device_matrices(device)`` already on the device (then ``calib`` may be
    None); with them nothing is copied from the host, so the call can be captured in a CUDA graph."""
    b = boxes.detach().to(torch.float64)
    dev, n = b.device, len(b)
    h, w = image_shape[:2]
    if n == 0:
        return torch.zeros((0, 4), dtype=torch.float64, device=dev), torch.zeros(0, dtype=torch.bool, device=dev)
    # boxes_to_corners_3d: template * size, rotated about z (einsum's sums: c x + (-s) y + 0 z), moved
    corners = _corner_template(dev)[None] * b[:, None, 3:6]                                  # (N, 8, 3)
    c, s = torch.cos(b[:, 6])[:, None], torch.sin(b[:, 6])[:, None]
    x, y, z = corners[..., 0], corners[..., 1], corners[..., 2]
    corners = torch.stack([c * x + (-s) * y, s * x + c * y, z], dim=-1) + b[:, None, :3]
    m1, p2 = matrices if matrices is not None else calib.device_matrices(dev)
    pts = corners.reshape(-1, 3)
    ones = torch.ones((len(pts), 1), dtype=torch.float64, device=dev)
    rect = (m1 @ torch.cat([pts, ones], 1).T).T[:, :3]
    img = (p2 @ torch.cat([rect, ones], 1).T).T
    depth = img[:, 2]
    safe = torch.where(depth.abs() < 1e-6, torch.full_like(depth, 1e-6), depth)
    uv = (img[:, :2] / safe[:, None]).reshape(n, 8, 2)
    depth = depth.reshape(n, 8)
    front = depth > 1e-3
    any_front = front.any(dim=1)
    inf = uv.new_full((), float("inf"))                 # a fill on the device, not a host copy
    lo = torch.where(front[..., None], uv, inf).amin(dim=1)
    hi = torch.where(front[..., None], uv, -inf).amax(dim=1)
    rois = torch.where(any_front[:, None], torch.cat([lo, hi], dim=1), torch.zeros_like(lo).repeat(1, 2))
    rois = torch.stack([rois[:, 0].clamp(0, w - 1), rois[:, 1].clamp(0, h - 1),
                        rois[:, 2].clamp(0, w - 1), rois[:, 3].clamp(0, h - 1)], dim=1)
    valid = any_front & (rois[:, 2] > rois[:, 0]) & (rois[:, 3] > rois[:, 1])
    return torch.where(any_front[:, None], rois, torch.zeros_like(rois)), valid


def roi_align_features(
    feature_map: torch.Tensor, rois: torch.Tensor, output_size: int = 7, spatial_scale: float = 1 / 8.0
) -> torch.Tensor:
    """ROIAlign image features for a set of ROIs.

    Args:
        feature_map: ``(1, C, H, W)`` FPN map.
        rois: ``(N, 4)`` xyxy in *image* pixel coords.
        output_size: square output side (spec: 7).
        spatial_scale: image-pixel -> feature-map scale (1/stride of the FPN level).

    Returns:
        ``(N, C, output_size, output_size)``.
    """
    from torchvision.ops import roi_align

    rois = torch.as_tensor(rois, dtype=feature_map.dtype, device=feature_map.device).reshape(-1, 4)
    batch_index = torch.zeros((len(rois), 1), dtype=feature_map.dtype, device=feature_map.device)
    rois_b = torch.cat([batch_index, rois], dim=1)            # (N, 5): [batch, x1,y1,x2,y2]
    return roi_align(feature_map, rois_b, output_size=output_size, spatial_scale=spatial_scale, aligned=True)


class ROIFusionHead(nn.Module):
    """Fuse per-proposal LiDAR and image features -> class + box refinement."""

    def __init__(
        self,
        lidar_channels: int = 384,
        image_channels: int = 64,
        roi_size: int = 7,
        lidar_feat_dim: int = 128,
        image_feat_dim: int = 64,
        num_classes: int = 3,
    ):
        super().__init__()
        self.roi_size = roi_size
        self.image_channels = image_channels
        self.image_feat_dim = image_feat_dim
        self.lidar_proj = nn.Linear(lidar_channels, lidar_feat_dim)
        self.image_proj = nn.Linear(image_channels * roi_size * roi_size, image_feat_dim)
        fused_dim = lidar_feat_dim + image_feat_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 64), nn.ReLU(inplace=True),
        )
        self.cls_head = nn.Linear(64, num_classes)
        self.box_head = nn.Linear(64, 7)        # box refinement residual
        # start as the identity refinement: the head can only move a proposal once it has
        # learned to, instead of perturbing every LiDAR box from the first step
        nn.init.zeros_(self.box_head.weight)
        nn.init.zeros_(self.box_head.bias)

    def forward(
        self,
        lidar_feats: torch.Tensor,
        roi_image_feats: Optional[torch.Tensor] = None,
        camera_available: bool = True,
        image_valid: Optional[torch.Tensor] = None,
    ) -> dict:
        """Args:
            lidar_feats: ``(N, lidar_channels)`` per-proposal LiDAR features.
            roi_image_feats: ``(N, C, roi, roi)`` ROIAligned image features, or ``None``.
            camera_available: when False (or features missing), image branch is
                zero-filled (modality dropout).
            image_valid: optional ``(N,)`` bool; proposals whose box does not project
                into the image get a zero image vector too (same contract per box).
        """
        n = lidar_feats.shape[0]
        lidar_vec = self.lidar_proj(lidar_feats)

        if camera_available and roi_image_feats is not None:
            img_vec = self.image_proj(roi_image_feats.reshape(n, -1))
            if image_valid is not None:
                img_vec = img_vec * torch.as_tensor(image_valid, device=img_vec.device).reshape(n, 1).to(img_vec.dtype)
        else:
            img_vec = torch.zeros((n, self.image_feat_dim), device=lidar_feats.device, dtype=lidar_feats.dtype)

        fused = self.fusion(torch.cat([lidar_vec, img_vec], dim=1))
        return {"cls_logits": self.cls_head(fused), "box_refine": self.box_head(fused)}
