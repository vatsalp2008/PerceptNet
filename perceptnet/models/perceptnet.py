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
from perceptnet.models.camera_branch import image_hw, is_hwc_uint8
from perceptnet.models.fusion import ROIFusionHead, boxes_lidar_to_image_rois_torch, roi_align_features
from perceptnet.models.lidar_branch import PointPillars, decode_box_predictions, float32_reciprocal, generate_anchors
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
    # the float32 reciprocal written out (PyTorch's CUDA behaviour) and .long()'s truncation: the
    # same cell on every device and in the TensorRT plugin (ADR-010)
    ix = ((boxes[:, 0] - x0) * float32_reciprocal(x1 - x0) * W).long().clamp(0, W - 1)
    iy = ((boxes[:, 1] - y0) * float32_reciprocal(y1 - y0) * H).long().clamp(0, H - 1)
    return bev_features[0, :, iy, ix].transpose(0, 1)        # (N, C)


def flatten_head(out: dict, cfg):
    """``(B, A*c, H, W)`` head maps -> per-anchor ``(B*H*W*A, c)`` tensors.

    Row order is batch, then row, column, anchor — the order of
    :func:`generate_anchors` repeated per batch element.
    """
    H, W = out["cls_preds"].shape[-2:]

    def flat(t, last):
        return t.permute(0, 2, 3, 1).reshape(-1, last)

    return (flat(out["cls_preds"], cfg.num_classes), flat(out["box_preds"], getattr(cfg, "box_code_size", 7)),
            flat(out["dir_preds"], cfg.num_dir_bins), H, W)


SCORE_FUSION = ("geometric", "head", "first_stage")
BOX_SOURCES = ("refined", "lidar")
PASSTHROUGH = "passthrough"
# the per-class settings the dev selection chooses among (scripts/select_fusion_policy.py)
POLICY_PRESETS = {"geometric": {"score": "geometric", "box": "refined"}, "head": {"score": "head", "box": "refined"},
                  "first_stage": {"score": "first_stage", "box": "refined"}, "passthrough": PASSTHROUGH}


def parse_class_policy(policy: Optional[dict], classes) -> Optional[dict]:
    """``{class index: {"score": ..., "box": ...} | "passthrough"}`` from a config's
    ``class_policy`` keyed by class name (None: one ``score_fusion`` for every class)."""
    if not policy:
        return None
    out = {}
    for name, spec in policy.items():
        if name not in classes:
            raise KeyError(f"class_policy names {name!r}, not one of {list(classes)}")
        if spec == PASSTHROUGH:
            out[classes.index(name)] = PASSTHROUGH
            continue
        score, box = spec.get("score", "geometric"), spec.get("box", "refined")
        if score not in SCORE_FUSION or box not in BOX_SOURCES or set(spec) - {"score", "box"}:
            raise ValueError(f"class_policy {name}: {spec} (score in {SCORE_FUSION}, box in {BOX_SOURCES})")
        out[classes.index(name)] = {"score": score, "box": box}
    return out


# what each class's tracker takes (plan A4b): the published detections, or the head's plain
# re-scoring (no class policy: ``score_fusion`` and refined boxes for every class, v1.0.0's)
TRACKER_SOURCES = ("detections", "plain")


def parse_tracker_input(spec: Optional[dict], classes) -> Optional[dict]:
    """``{class index: "plain"}`` from a config's ``tracker_input`` keyed by class name; classes
    it leaves out (or maps to ``detections``) give the tracker the published detections. None:
    every class does."""
    if not spec:
        return None
    out = {}
    for name, source in spec.items():
        if name not in classes:
            raise KeyError(f"tracker_input names {name!r}, not one of {list(classes)}")
        if source not in TRACKER_SOURCES:
            raise ValueError(f"tracker_input {name}: {source!r}, not one of {TRACKER_SOURCES}")
        if source != "detections":
            out[classes.index(name)] = source
    return out or None


_POLICY_MASKS = {}


def _policy_masks(specs, device):
    """Per class: does its detection keep the LiDAR box, and is the class passed through. Device
    tensors made once per policy and device: a copy from the host inside a CUDA graph capture
    would fail (:class:`perceptnet.models.fusion_stage.FusionStage`)."""
    key = (tuple(s if s == PASSTHROUGH else (s["score"], s["box"]) for s in specs), str(device))
    if key not in _POLICY_MASKS:
        _POLICY_MASKS[key] = (
            torch.tensor([s == PASSTHROUGH or s["box"] == "lidar" for s in specs], device=device),
            torch.tensor([s == PASSTHROUGH for s in specs], device=device))
    return _POLICY_MASKS[key]


TRACKER_KEYS = ("trk_scores_pub", "trk_plain_boxes", "trk_plain_scores", "trk_plain_labels")


def join_tracker_rows(published: dict, parts: dict) -> dict:
    """The tracker's ``{boxes, scores, labels}``: the published rows, then the plain re-scoring's
    (:meth:`PerceptNet.tracker_parts`)."""
    return {"boxes": torch.cat([published["boxes"], parts["trk_plain_boxes"]]),
            "scores": torch.cat([parts["trk_scores_pub"], parts["trk_plain_scores"]]),
            "labels": torch.cat([published["labels"], parts["trk_plain_labels"]])}


_CLASS_MASKS = {}


def _class_mask(classes: tuple, n_cls: int, device) -> torch.Tensor:
    """``(n_cls,)`` bool device tensor, True for ``classes``; made once per set and device."""
    key = (classes, n_cls, str(device))
    if key not in _CLASS_MASKS:
        mask = torch.zeros(n_cls, dtype=torch.bool)
        mask[list(classes)] = True
        _CLASS_MASKS[key] = mask.to(device)
    return _CLASS_MASKS[key]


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
        class_policy, no_camera: per-class scoring (:func:`parse_class_policy`) and the mode
            without an image, see :meth:`decode_refined`.
        tracker_input: per class, what the tracker takes (:func:`parse_tracker_input`), see
            :meth:`tracker_detections`.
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
        class_policy: Optional[dict] = None,
        no_camera: str = "head",
        tracker_input: Optional[dict] = None,
    ):
        if score_fusion not in SCORE_FUSION:
            raise ValueError(f"score_fusion must be one of {SCORE_FUSION}, got {score_fusion!r}")
        if no_camera not in ("head", "lidar"):
            raise ValueError(f"no_camera must be 'head' or 'lidar', got {no_camera!r}")
        self.score_fusion = score_fusion
        self.class_policy = class_policy        # parse_class_policy's output, or None
        self.tracker_input = tracker_input      # parse_tracker_input's output, or None
        self.no_camera = no_camera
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
        self.overlap_camera = True     # on CUDA, run the camera on a side stream during the LiDAR stage
        self.lidar_engine = None       # TRTLidarE2E: the whole LiDAR stage in one TensorRT engine (P3.4)
        # with that engine on CUDA, the second stage runs at a fixed size from a CUDA graph (P4)
        self.use_fusion_stage = True
        self.fusion_cuda_graph = True
        self.fusion_stage = None       # FusionStage, made at first use
        self._anchors = {}
        self._side_stream = None

    @classmethod
    def from_config(cls, lidar_model, post_cfg: Optional[dict] = None, **kwargs) -> "PerceptNet":
        """Build with the YAML ``postprocess:`` section as keyword arguments."""
        return cls(lidar_model, **{**(post_cfg or {}), **kwargs})

    @property
    def device(self):
        return next(self.lidar.parameters()).device

    def use_lidar_engine(self, engine) -> None:
        """Run the LiDAR stage (pillars, network, decoding, NMS, BEV features) in an end-to-end
        TensorRT engine (``TRTLidarE2E``), or in PyTorch again with ``None``. The engine must have
        been built with this model's post-processing: its sidecar records the settings."""
        if engine is not None:
            if not (self.rotated_nms and self.class_agnostic_nms):
                raise ValueError("the end-to-end engine implements class-agnostic rotated NMS only")
            mine = {"score_threshold": self.score_threshold, "nms_pre": self.nms_pre, "nms_iou": self.nms_iou,
                    "max_detections": self.max_detections}
            theirs = (getattr(engine, "meta", None) or {}).get("postprocess")
            if theirs is None:
                raise ValueError("the engine has no sidecar recording its post-processing; rebuild it")
            differ = {k: (theirs.get(k), v) for k, v in mine.items() if theirs.get(k) != v}
            if differ:
                raise ValueError(f"the engine was built with other post-processing (engine, model): {differ}")
            built_from = engine.meta.get("weights")
            if built_from:                  # the engine replaces the LiDAR model: same weights, or wrong features
                from perceptnet.models.builder import state_dict_digest

                if state_dict_digest(self.lidar.state_dict())[:len(built_from)] != built_from:
                    raise ValueError("the engine was built from other LiDAR weights than this model's; rebuild it "
                                     "(scripts/build_engines.py)")
        self.lidar_engine = engine

    def _get_anchors(self, H: int, W: int, device) -> torch.Tensor:
        key = (H, W, str(device))
        if key not in self._anchors:
            self._anchors[key] = generate_anchors(H, W, self.cfg).to(device)
        return self._anchors[key]

    # ------------------------------------------------------------------ #
    # Stage 1: LiDAR proposals
    # ------------------------------------------------------------------ #
    def propose(self, points, keep=None) -> dict:
        """First-stage detections for one frame.

        Returns ``{boxes (N,7), scores (N,), labels (N,), class_probs (N, C),
        features (N, C_bev), bev_features}``; ``class_probs`` are the first stage's
        per-class probabilities at each detection's anchor. ``keep``: see :meth:`predict`.
        """
        points = torch.as_tensor(points, dtype=torch.float32)
        if self.lidar_engine is not None:
            return self._propose_engine(points, keep)
        if keep is not None:
            points = points[keep.to(points.device)]
        if hasattr(self.lidar, "detect"):               # a detector with its own decoding (CenterPillar)
            return self.lidar.detect(points.to(self.device), score_threshold=self.score_threshold,
                                     nms_iou=self.nms_iou, nms_pre=self.nms_pre, max_detections=self.max_detections,
                                     rotated_nms=self.rotated_nms, class_agnostic=self.class_agnostic_nms)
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

    def _propose_engine(self, points: torch.Tensor, keep=None) -> dict:
        """:meth:`propose` through the end-to-end engine: the same detections and features (ADR-010),
        with one host synchronization, for the number of detections."""
        from perceptnet.models.fusion_stage import engine_proposals

        with stage("lidar_engine"):
            out = self._run_engine(points, keep)
        return engine_proposals(out)

    def _run_engine(self, points, keep=None) -> dict:
        points = torch.as_tensor(points, dtype=torch.float32).to(self.device)
        return self.lidar_engine(points) if keep is None else self.lidar_engine(points, keep=keep)

    # ------------------------------------------------------------------ #
    # Stage 2: camera ROI features + fusion head
    # ------------------------------------------------------------------ #
    def camera_features(self, image) -> dict:
        """Start the camera network on ``image``; :meth:`image_features` takes the result.

        On CUDA (with ``overlap_camera``) it runs on a side stream after the work already
        queued, so it overlaps with whatever the default stream does next (the LiDAR stage in
        :meth:`predict`); its outputs are the same as on the default stream.
        """
        dev = self.device
        if not (self.overlap_camera and dev.type == "cuda"):
            with stage("camera"):
                return {"fmap": self.camera.features_from_tensor(image)[self.fpn_level], "stream": None}
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(device=dev)
        self._side_stream.wait_stream(torch.cuda.current_stream(dev))
        with stage("camera"), torch.cuda.stream(self._side_stream):
            fmap = self.camera.features_from_tensor(image)[self.fpn_level]
        return {"fmap": fmap, "stream": self._side_stream}

    def image_features(self, image, calib: Calibration, boxes: torch.Tensor, image_shape=None, camera=None):
        """ROIAligned camera features for each box: ``(roi_feats (N,C,r,r), valid (N,))``.

        ``image`` is the dataset's ``(3, H, W)`` RGB float tensor; ``valid`` is False for
        boxes that do not project into the image (their features are zero-filled).
        ``camera``: the image's :meth:`camera_features`, if already started.
        """
        if image_shape is None:
            image_shape = image_hw(image)
        camera = camera if camera is not None else self.camera_features(image)
        fmap = self._camera_map(camera)
        with stage("roi"):
            # projected where the boxes are: on the GPU nothing is copied back to the host (plan P4)
            rois, valid = boxes_lidar_to_image_rois_torch(boxes, calib, image_shape)
            roi_size = self.fusion.roi_size if self.fusion is not None else 7
            feats = roi_align_features(fmap, rois, output_size=roi_size, spatial_scale=1.0 / self.fpn_stride)
            return feats, valid.to(feats.device)

    @staticmethod
    def _camera_map(camera: dict) -> torch.Tensor:
        """The camera's feature map, once the stream it was computed on is done (kept alive for
        the current one)."""
        fmap = camera["fmap"]
        if camera["stream"] is not None:                  # wait for the side stream, keep its output alive
            main = torch.cuda.current_stream(fmap.device)
            main.wait_stream(camera["stream"])
            fmap.record_stream(main)
        return fmap

    def _fusion_stage_ready(self) -> bool:
        """The fixed-size second stage applies: the end-to-end engine's padded proposals, on CUDA."""
        return (self.use_fusion_stage and self.lidar_engine is not None and self.fusion is not None
                and self.device.type == "cuda")

    def _get_fusion_stage(self):
        from perceptnet.models.fusion_stage import FusionStage

        if self.fusion_stage is None:
            self.fusion_stage = FusionStage(self, cuda_graph=self.fusion_cuda_graph)
        return self.fusion_stage

    def _predict_fixed(self, points, image, calib: Calibration, image_shape, camera: dict, keep=None) -> dict:
        """:meth:`predict` with a camera through the end-to-end engine and :class:`FusionStage`. The
        engine's padded proposals stay on the GPU through the second stage; the frame's one host
        synchronization reads the detection count at the end."""
        from perceptnet.models.fusion_stage import count, engine_proposals, take_detections

        if image_shape is None:
            image_shape = image_hw(image)
        with stage("propose"), stage("lidar_engine"):
            raw = self._run_engine(points, keep)
        with stage("fusion"):
            padded = self._get_fusion_stage()(raw, self._camera_map(camera), calib, image_shape)
        n = count(padded)
        out = take_detections(padded, n)
        out.update({"modality": "fusion", "camera_used": True, "proposals": engine_proposals(raw, n)})
        return out

    def refine(self, proposals: dict, roi_feats=None, image_valid=None) -> dict:
        """Run the fusion head (with gradients if enabled by the caller)."""
        camera_available = roi_feats is not None
        with stage("head"):
            return self.fusion(proposals["features"], roi_feats, camera_available=camera_available,
                               image_valid=image_valid)

    def decode_refined(self, proposals: dict, fused: dict, score_fusion: Optional[str] = None,
                       class_policy="default", camera_used: bool = True) -> dict:
        """Apply the head's re-scoring and box residuals.

        Without a class policy every class is scored by ``score_fusion`` and gets the refined
        box. A class policy (:func:`parse_class_policy`) sets, per class, the score
        (``geometric`` / ``head`` / ``first_stage``) and the box (``refined`` / ``lidar``) that a
        detection of that class gets. A ``passthrough`` class keeps its LiDAR proposals exactly
        (box, score, label) and no other proposal can be relabelled into it, so the fused
        output of that class is the LiDAR-only one. With ``camera_used=False`` and
        ``no_camera="lidar"`` every proposal passes through.
        """
        boxes = proposals["boxes"]
        policy = getattr(self, "class_policy", None) if class_policy == "default" else class_policy
        if len(boxes) == 0 or (not camera_used and getattr(self, "no_camera", "head") == "lidar"):
            return {"boxes": boxes, "scores": proposals["scores"], "labels": proposals["labels"]}
        head = torch.sigmoid(fused["cls_logits"])
        first = proposals.get("class_probs")

        def probs_for(mode):
            if first is None or mode == "head":
                return head
            if mode == "first_stage":
                return first.to(head.dtype)
            return torch.sqrt(first.to(head.dtype).clamp(min=0) * head)

        refined = decode_box_predictions(fused["box_refine"], boxes)
        if not policy:
            scores, labels = probs_for(score_fusion or getattr(self, "score_fusion", "geometric")).max(dim=1)
            return {"boxes": refined, "scores": scores, "labels": labels}
        # per class: column c of the score matrix comes from class c's score mode
        default = {"score": score_fusion or getattr(self, "score_fusion", "geometric"), "box": "refined"}
        n_cls = head.shape[1]
        specs = [policy.get(c, default) for c in range(n_cls)]
        cache = {}
        probs = torch.stack([cache.setdefault(s["score"], probs_for(s["score"]))[:, c] if s != PASSTHROUGH
                             else torch.full_like(head[:, c], -1.0) for c, s in enumerate(specs)], 1)
        scores, labels = probs.max(dim=1)                 # passthrough classes never win (score -1)
        use_lidar_box, passthrough = _policy_masks(specs, boxes.device)
        out_boxes = torch.where(use_lidar_box[labels][:, None], boxes, refined)
        lidar_labels = proposals["labels"]
        passed = passthrough[lidar_labels]
        out_boxes = torch.where(passed[:, None], boxes, out_boxes)
        scores = torch.where(passed, proposals["scores"].to(scores.dtype), scores)
        labels = torch.where(passed, lidar_labels, labels)
        return {"boxes": out_boxes, "scores": scores, "labels": labels}

    @torch.no_grad()
    def tracker_detections(self, out: dict) -> dict:
        """What the tracker takes for the frame :meth:`predict` returned as ``out``: ``{boxes,
        scores, labels}``.

        Classes with a ``plain`` tracker input take their rows of the head's plain re-scoring,
        decoded from the head outputs ``out`` already holds (no second head pass); the other
        classes take the published rows. The plain decode needs the image: without it (or without
        the second stage) every class takes the published detections, since only fused
        detections were compared (A4b). Rows that belong to the other source get score -1, so a
        score threshold drops them; nothing is indexed on the device, so nothing waits for the
        host. The fixed-size stage computes them in its CUDA graph and hands them over as
        ``out["tracker"]`` (:func:`perceptnet.models.fusion_stage.take_detections`).
        """
        if out.get("tracker") is not None:
            return out["tracker"]
        published = {k: out[k] for k in ("boxes", "scores", "labels")}
        if not getattr(self, "tracker_input", None) or out.get("cls_logits") is None \
                or out.get("proposals") is None or not out.get("camera_used", False) or len(published["boxes"]) == 0:
            return published
        return join_tracker_rows(published, self.tracker_parts(out["proposals"], published, out))

    def tracker_parts(self, proposals: dict, published: dict, fused: dict) -> dict:
        """The tracker's rows besides the published boxes and labels, one per proposal (fixed
        shapes, no host synchronization, so it can be captured in a CUDA graph): the published
        scores with the plain classes' rows at -1, and the plain re-scoring with the other classes'
        rows at -1 (``TRACKER_KEYS``)."""
        plain = self.decode_refined(proposals, fused, class_policy=None, camera_used=True)
        n_cls = fused["cls_logits"].shape[1]
        takes_plain = _class_mask(tuple(sorted(self.tracker_input)), n_cls, published["labels"].device)
        off = published["scores"].new_full((), -1.0, dtype=torch.float32)   # a fill, not a copy from the host
        return {"trk_scores_pub": torch.where(takes_plain[published["labels"]], off, published["scores"].float()),
                "trk_plain_boxes": plain["boxes"].to(published["boxes"].dtype),
                "trk_plain_scores": torch.where(takes_plain[plain["labels"]], plain["scores"].float(), off),
                "trk_plain_labels": plain["labels"].to(published["labels"].dtype)}

    @torch.no_grad()
    def warm_up_second_stage(self, image, calib: Calibration, image_shape) -> None:
        """Run the second stage once on synthetic proposals in front of the camera: ROI projection,
        ROIAlign, the fusion head and its decoding. Their one-time GPU set-up (kernel loading,
        cuBLAS handles) then happens here, not on the first real scan with detections. An end-to-end
        LiDAR engine has its score threshold built in, so a synthetic scan gives it no proposals and
        a warm-up through predict() never reaches the second stage."""
        if self.fusion is None or self.camera is None or calib is None:
            return
        dev, n = self.device, 8
        boxes = torch.zeros((n, 7), device=dev)
        boxes[:, 0] = torch.linspace(8.0, 40.0, n, device=dev)
        boxes[:, 1] = torch.linspace(-3.0, 3.0, n, device=dev)
        boxes[:, 2] = -0.8
        boxes[:, 3:6] = torch.tensor([3.9, 1.6, 1.56], device=dev)
        C = self.cfg.num_classes
        proposals = {"boxes": boxes, "scores": torch.full((n,), 0.5, device=dev),
                     "labels": torch.zeros(n, dtype=torch.long, device=dev),
                     "class_probs": torch.full((n, C), 1.0 / C, device=dev),
                     "features": torch.zeros((n, self.fusion.lidar_proj.in_features), device=dev)}
        roi_feats, valid = self.image_features(image, calib, boxes, image_shape)
        self.decode_refined(proposals, self.refine(proposals, roi_feats, valid), camera_used=True)
        if self._fusion_stage_ready():
            # the fixed-size stage too: its CUDA graph for this image size is captured here
            engine = self.lidar_engine
            raw = {k: torch.zeros_like(engine.buffers[k]) for k in engine.outputs}
            raw["boxes"][:n] = boxes
            raw["scores"][:n], raw["class_probs"][:n] = 0.5, 1.0 / C
            raw["n_detections"].fill_(n)
            self._get_fusion_stage()(raw, self._camera_map(self.camera_features(image)), calib, image_shape)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def camera_only(self, image, calib: Calibration, conf: float = 0.05) -> dict:
        """Monocular fallback: YOLO 2D detections lifted to 3D with class size priors
        (:mod:`perceptnet.models.mono3d`), kept inside the LiDAR branch's range."""
        from perceptnet.models.mono3d import lift_boxes_2d, map_class_names

        if self.camera is None or image is None or calib is None:
            raise ValueError("camera_only needs the camera branch, an image and its calibration")
        img = torch.as_tensor(image)
        if is_hwc_uint8(img):
            bgr = img.cpu().numpy()[..., ::-1].copy()
        else:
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
        keep=None,
    ) -> dict:
        """Run the pipeline on one frame.

        ``keep``: an optional ``(N,)`` bool mask over ``points`` (the ROS node's camera-view crop,
        computed on the GPU): only those points are detected on. The end-to-end engine compacts
        them on the device, so their count never waits for the host; otherwise they are indexed.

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

        camera_used = self.camera is not None and image is not None and calib is not None
        camera = None
        if camera_used and modality == "fusion" and self.fusion is not None:
            camera = self.camera_features(image)         # needs no proposals: overlaps the LiDAR stage
            if self._fusion_stage_ready():
                return self._predict_fixed(points, image, calib, image_shape, camera, keep)
        with stage("propose"):
            proposals = self.propose(points, keep)
        if modality == "lidar_only" or self.fusion is None:
            out = {"boxes": proposals["boxes"], "scores": proposals["scores"],
                   "labels": proposals["labels"], "modality": "lidar_only",
                   "camera_used": False, "proposals": proposals}
            if "velocity" in proposals:                 # a nuScenes model's (vx, vy) per box (ADR-013)
                out["velocity"] = proposals["velocity"]
            return out

        roi_feats = valid = None
        with stage("fusion"):
            if camera_used and len(proposals["boxes"]) > 0:
                roi_feats, valid = self.image_features(image, calib, proposals["boxes"], image_shape, camera=camera)
            fused = self.refine(proposals, roi_feats, valid)
            with stage("refine_decode"):
                out = self.decode_refined(proposals, fused, camera_used=roi_feats is not None)
        out.update({"modality": "fusion", "camera_used": camera_used, "proposals": proposals,
                    "cls_logits": fused["cls_logits"], "box_refine": fused["box_refine"]})
        return out
