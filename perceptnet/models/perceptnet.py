"""Unified PerceptNet model — LiDAR proposals, optionally refined with camera features.

Two stages:

1. **Proposals** (:meth:`PerceptNet.propose`): PointPillars head -> score threshold ->
   box decoding -> direction classifier -> BEV NMS. This alone is the LiDAR-only
   detector (``modality="lidar_only"``).
2. **ROI fusion** (:meth:`PerceptNet.refine`): for each proposal, the BEV feature under
   its center plus the camera FPN features ROIAligned over its projected 2D box go
   through :class:`ROIFusionHead`, which re-scores the proposal and regresses a box
   residual relative to it (``modality="fusion"``). With no camera (or for proposals
   outside the image) the image features are zero-filled — the modality-dropout path
   of ADR-006, which the head is trained for.

``modality="camera_only"`` would need a monocular 3D fallback (spec Module 4, a
stretch goal) and is rejected rather than silently running LiDAR.

The stage methods are separate so training can call them with gradients: the
fusion-head trainer runs :meth:`propose` / :meth:`image_features` under ``no_grad``
(frozen branches) and :meth:`refine` with gradients.
"""

from __future__ import annotations

from typing import Optional

import torch

from perceptnet.data.calibration import Calibration
from perceptnet.models.fusion import ROIFusionHead, boxes_lidar_to_image_rois, roi_align_features
from perceptnet.models.lidar_branch import PointPillars, decode_box_predictions, generate_anchors
from perceptnet.models.postprocess import decode_detections
from perceptnet.profiling import stage

MODALITIES = ("fusion", "lidar_only", "camera_only")


def gather_bev_features(bev_features: torch.Tensor, boxes: torch.Tensor, cfg) -> torch.Tensor:
    """Sample the BEV feature vector under each box center.

    Args:
        bev_features: ``(1, C, H, W)``.
        boxes: ``(N, 7)`` canonical boxes (uses x, y).
        cfg: PointPillarsConfig (for the point-cloud range).

    Returns:
        ``(N, C)`` features.
    """
    _, C, H, W = bev_features.shape
    if len(boxes) == 0:
        return torch.zeros((0, C), device=bev_features.device)
    x0, y0, _, x1, y1, _ = cfg.pc_range
    ix = ((boxes[:, 0] - x0) / (x1 - x0) * W).long().clamp(0, W - 1)
    iy = ((boxes[:, 1] - y0) / (y1 - y0) * H).long().clamp(0, H - 1)
    return bev_features[0, :, iy, ix].transpose(0, 1)        # (N, C)


def flatten_head(out: dict, cfg):
    """``(B, A*c, H, W)`` head maps -> per-anchor ``(B*H*W*A, c)`` tensors.

    Row order is batch, then row, column, anchor — the order of
    :func:`generate_anchors` repeated per batch element.
    """
    H, W = out["cls_preds"].shape[-2:]

    def flat(t, last):
        return t.permute(0, 2, 3, 1).reshape(-1, last)

    return (flat(out["cls_preds"], cfg.num_classes), flat(out["box_preds"], 7),
            flat(out["dir_preds"], cfg.num_dir_bins), H, W)


SCORE_FUSION = ("geometric", "head", "first_stage")


class PerceptNet:
    """Inference wrapper over the LiDAR branch, camera branch and fusion head.

    Args:
        lidar_model: trained :class:`PointPillars`.
        fusion_head: :class:`ROIFusionHead` (required for ``modality="fusion"``).
        camera_branch: :class:`~perceptnet.models.camera_branch.CameraBranch`, or None.
        score_threshold, nms_iou, nms_pre, max_detections: first-stage post-processing.
        fpn_level, fpn_stride: camera feature map used for ROIAlign.
        score_fusion: how the second stage scores a proposal. ``"geometric"`` (default):
            per class, the geometric mean of the first-stage and fusion-head
            probabilities, so an uninformative head leaves the LiDAR ranking intact and
            image evidence re-ranks and re-labels on top of it. ``"head"``: the head's
            probabilities alone. ``"first_stage"``: LiDAR scores, refined boxes only.
        top_k: deprecated alias of ``max_detections``.
    """

    def __init__(
        self,
        lidar_model: PointPillars,
        fusion_head: Optional[ROIFusionHead] = None,
        camera_branch=None,
        score_threshold: float = 0.1,
        nms_iou: float = 0.01,
        nms_pre: int = 1000,
        max_detections: int = 100,
        rotated_nms: bool = True,
        class_agnostic_nms: bool = True,
        fpn_level: str = "p3",
        fpn_stride: int = 8,
        score_fusion: str = "geometric",
        top_k: Optional[int] = None,
    ):
        if score_fusion not in SCORE_FUSION:
            raise ValueError(f"score_fusion must be one of {SCORE_FUSION}, got {score_fusion!r}")
        self.score_fusion = score_fusion
        self.lidar = lidar_model
        self.fusion = fusion_head
        self.camera = camera_branch
        self.cfg = lidar_model.cfg
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        self.nms_pre = nms_pre
        self.max_detections = top_k if top_k is not None else max_detections
        self.rotated_nms = rotated_nms
        self.class_agnostic_nms = class_agnostic_nms
        self.fpn_level = fpn_level
        self.fpn_stride = fpn_stride
        self._anchors = {}

    @classmethod
    def from_config(cls, lidar_model, post_cfg: Optional[dict] = None, **kwargs) -> "PerceptNet":
        """Build with the YAML ``postprocess:`` section as keyword arguments."""
        return cls(lidar_model, **{**(post_cfg or {}), **kwargs})

    @property
    def device(self):
        return next(self.lidar.parameters()).device

    def _get_anchors(self, H: int, W: int, device) -> torch.Tensor:
        key = (H, W, str(device))
        if key not in self._anchors:
            self._anchors[key] = generate_anchors(H, W, self.cfg).to(device)
        return self._anchors[key]

    # ------------------------------------------------------------------ #
    # Stage 1: LiDAR proposals
    # ------------------------------------------------------------------ #
    def propose(self, points) -> dict:
        """First-stage detections for one frame.

        Returns ``{boxes (N,7), scores (N,), labels (N,), class_probs (N, C),
        features (N, C_bev), bev_features}``; ``class_probs`` are the first stage's
        per-class probabilities at each detection's anchor.
        """
        points = torch.as_tensor(points, dtype=torch.float32)
        out = self.lidar([points])
        cls, box, dirs, H, W = flatten_head(out, self.cfg)
        anchors = self._get_anchors(H, W, cls.device)
        det = decode_detections(
            cls, box, dirs, anchors,
            score_threshold=self.score_threshold, nms_pre=self.nms_pre, nms_iou=self.nms_iou,
            max_detections=self.max_detections, dir_offset=self.cfg.dir_offset,
            num_dir_bins=self.cfg.num_dir_bins, rotated_nms=self.rotated_nms,
            class_agnostic=self.class_agnostic_nms,
        )
        with stage("gather"):
            det["class_probs"] = torch.sigmoid(cls[det["anchor_idx"]])
            det["features"] = gather_bev_features(out["bev_features"], det["boxes"], self.cfg)
        det["bev_features"] = out["bev_features"]       # for extra boxes (training jitter)
        return det

    # ------------------------------------------------------------------ #
    # Stage 2: camera ROI features + fusion head
    # ------------------------------------------------------------------ #
    def image_features(self, image, calib: Calibration, boxes: torch.Tensor, image_shape=None):
        """ROIAligned camera features for each box: ``(roi_feats (N,C,r,r), valid (N,))``.

        ``image`` is the dataset's ``(3, H, W)`` RGB float tensor; ``valid`` is False for
        boxes that do not project into the image (their features are zero-filled).
        """
        if image_shape is None:
            image_shape = tuple(torch.as_tensor(image).shape[-2:])
        with stage("camera"):
            fpn = self.camera.features_from_tensor(image)
        fmap = fpn[self.fpn_level]
        with stage("roi"):
            rois, valid = boxes_lidar_to_image_rois(boxes.detach().cpu().numpy(), calib, image_shape)
            roi_size = self.fusion.roi_size if self.fusion is not None else 7
            feats = roi_align_features(fmap, torch.as_tensor(rois), output_size=roi_size,
                                       spatial_scale=1.0 / self.fpn_stride)
            return feats, torch.as_tensor(valid, device=feats.device)

    def refine(self, proposals: dict, roi_feats=None, image_valid=None) -> dict:
        """Run the fusion head (with gradients if enabled by the caller)."""
        camera_available = roi_feats is not None
        with stage("head"):
            return self.fusion(proposals["features"], roi_feats, camera_available=camera_available,
                               image_valid=image_valid)

    def decode_refined(self, proposals: dict, fused: dict, score_fusion: Optional[str] = None) -> dict:
        """Apply the head's re-scoring (see ``score_fusion``) and box residuals."""
        boxes = proposals["boxes"]
        if len(boxes) == 0:
            return {"boxes": boxes, "scores": proposals["scores"], "labels": proposals["labels"]}
        mode = score_fusion or getattr(self, "score_fusion", "geometric")
        head = torch.sigmoid(fused["cls_logits"])
        first = proposals.get("class_probs")
        if first is None or mode == "head":
            probs = head
        elif mode == "first_stage":
            probs = first.to(head.dtype)
        else:
            probs = torch.sqrt(first.to(head.dtype).clamp(min=0) * head)
        scores, labels = probs.max(dim=1)
        refined = decode_box_predictions(fused["box_refine"], boxes)
        return {"boxes": refined, "scores": scores, "labels": labels}

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def camera_only(self, image, calib: Calibration, conf: float = 0.05) -> dict:
        """Monocular fallback: YOLO 2D detections lifted to 3D with class size priors
        (:mod:`perceptnet.models.mono3d`), kept inside the LiDAR branch's range."""
        from perceptnet.models.mono3d import lift_boxes_2d, map_class_names

        if self.camera is None or image is None or calib is None:
            raise ValueError("camera_only needs the camera branch, an image and its calibration")
        img = torch.as_tensor(image)
        bgr = img.permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()[..., ::-1].copy()
        det = self.camera.detect(bgr, conf=conf)
        names = self.camera.yolo.names
        cls = map_class_names([names[int(c)] for c in det["labels"]])
        keep = cls >= 0
        boxes = lift_boxes_2d(det["boxes"][keep], cls[keep], calib)
        x0, y0, _, x1, y1, _ = self.cfg.pc_range
        inside = (boxes[:, 0] >= x0) & (boxes[:, 0] < x1) & (boxes[:, 1] >= y0) & (boxes[:, 1] < y1)
        dev = self.device
        return {"boxes": torch.as_tensor(boxes[inside], dtype=torch.float32, device=dev),
                "scores": torch.as_tensor(det["scores"][keep][inside], dtype=torch.float32, device=dev),
                "labels": torch.as_tensor(cls[keep][inside], dtype=torch.long, device=dev),
                "modality": "camera_only", "camera_used": True, "proposals": None}

    @torch.no_grad()
    def predict(
        self,
        points,
        image=None,
        calib: Optional[Calibration] = None,
        modality: str = "fusion",
        image_shape=None,
    ) -> dict:
        """Run the pipeline on one frame.

        Returns ``{boxes (N,7), scores (N,), labels (N,), modality, camera_used,
        proposals}`` where ``proposals`` holds the first-stage result. For
        ``modality="fusion"`` without a usable camera the head runs with zero image
        features (``camera_used=False``); with an empty point cloud (LiDAR outage) and
        a usable camera it falls back to ``camera_only`` (the returned ``modality``
        says which path ran).
        """
        if modality not in MODALITIES:
            raise ValueError(f"unknown modality {modality!r}; expected one of {MODALITIES}")
        camera_ready = self.camera is not None and image is not None and calib is not None
        no_lidar = points is None or len(points) == 0
        if modality == "camera_only" or (modality == "fusion" and no_lidar and camera_ready):
            with stage("camera_only"):
                return self.camera_only(image, calib)

        with stage("propose"):
            proposals = self.propose(points)
        if modality == "lidar_only" or self.fusion is None:
            return {"boxes": proposals["boxes"], "scores": proposals["scores"],
                    "labels": proposals["labels"], "modality": "lidar_only",
                    "camera_used": False, "proposals": proposals}

        camera_used = self.camera is not None and image is not None and calib is not None
        roi_feats = valid = None
        with stage("fusion"):
            if camera_used and len(proposals["boxes"]) > 0:
                roi_feats, valid = self.image_features(image, calib, proposals["boxes"], image_shape)
            fused = self.refine(proposals, roi_feats, valid)
            with stage("refine_decode"):
                out = self.decode_refined(proposals, fused)
        out.update({"modality": "fusion", "camera_used": camera_used, "proposals": proposals,
                    "cls_logits": fused["cls_logits"], "box_refine": fused["box_refine"]})
        return out
