"""Camera branch — YOLO v8 2D detection + FPN feature extraction.

Two responsibilities (Module 2):
  - run a (pretrained or fine-tuned) YOLO v8 detector for 2D boxes, and
  - tap the neck's multi-scale feature maps (P3/P4/P5) for the fusion head.

The feature tap uses a **forward-pre-hook on the Detect layer** (its input is exactly
the list of FPN maps), rather than indexing into ``model.model[i]``. Ultralytics
renumbers internal layers across versions, so hooking the well-known Detect module is
the stable way to grab features (ADR / pitfall: Ultralytics internals churn). Weights
download on first use, so construction and inference are network-bound, not import-bound.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from perceptnet.utils import get_device

PAD_VALUE = 114.0 / 255.0          # Ultralytics' letterbox gray
_LUTS = {}


def is_hwc_uint8(image) -> bool:
    """An ``(H, W, 3)`` uint8 RGB tensor, as decoded (the ROS node's format): the camera uploads
    the bytes and converts them on the GPU."""
    import torch

    return isinstance(image, torch.Tensor) and image.dtype == torch.uint8 and image.dim() == 3 and image.shape[-1] == 3


def image_hw(image) -> Tuple[int, int]:
    """``(H, W)`` of a ``(3, H, W)`` / ``(1, 3, H, W)`` float image or an ``(H, W, 3)`` uint8 one."""
    import torch

    shape = tuple(torch.as_tensor(image).shape)
    return shape[:2] if is_hwc_uint8(image) else shape[-2:]


def _byte_lut(dtype, device):
    """The 256 values a byte becomes, computed on the CPU exactly as ``rgb_to_tensor`` and the
    float path do (``float() / 255.0``, then the network's dtype): a gather from it on the GPU
    gives the same input, bit for bit, whatever the GPU's division does."""
    import torch

    key = (dtype, str(device))
    if key not in _LUTS:
        _LUTS[key] = (torch.arange(256, dtype=torch.uint8).float() / 255.0).to(dtype).to(device)
    return _LUTS[key]


def network_input(image, dtype, device):
    """The camera network's input for ``image``: ``(1, 3, H', W')`` in ``dtype`` on ``device``, padded
    at the bottom and right to multiples of 32 with Ultralytics' gray.

    ``image``: a ``(3, H, W)`` / ``(1, 3, H, W)`` float tensor in [0, 1] (KITTIDataset's format),
    cast before the copy so the transfer moves half the bytes in FP16; or an ``(H, W, 3)`` uint8
    tensor (pinned memory makes its copy asynchronous), uploaded as bytes and converted on the
    device through :func:`_byte_lut`, which gives the same values as the float path.
    """
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(image)
    if is_hwc_uint8(x):
        x = x.to(device, non_blocking=True)
        x = _byte_lut(dtype, device)[x.long()].permute(2, 0, 1)[None]
    else:
        x = x[None] if x.dim() == 3 else x
        x = x.to(dtype).to(device)            # cast first: FP16 halves the host -> GPU copy
    h, w = x.shape[-2:]
    pad_h, pad_w = (-h) % 32, (-w) % 32
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), value=PAD_VALUE)
    return x.contiguous()


class CameraBranch:
    """Wraps an Ultralytics YOLO v8 model with FPN feature capture.

    Args:
        weights: model weights. Default ``yolov8n.pt`` keeps the smoke test light;
            the training config (``configs/fusion.yaml``) uses ``yolov8m.pt`` per spec.
        device: torch device string; ``None`` auto-selects (CUDA > MPS > CPU).
        capture_features: register the FPN hook (set False for detection-only use).
    """

    def __init__(self, weights: str = "yolov8n.pt", device: Optional[str] = None, capture_features: bool = True,
                 half: bool = False):
        from ultralytics import YOLO

        self.device = str(get_device(device or "auto"))
        # FP16 inference on CUDA only. One setting for both paths: Ultralytics' predictor
        # casts the (shared) network to its own precision, so detect() passes it too.
        self.half = bool(half) and self.device.startswith("cuda")
        self.yolo = YOLO(weights)
        # optional TensorRT engine of the backbone + neck (see use_tensorrt)
        self.trt = None
        self.trt_hw = None
        self.trt_level = None
        self._features: Optional[List] = None
        self._hook_handle = None
        if capture_features:
            self._register_feature_hook()

    # ------------------------------------------------------------------ #
    def _register_feature_hook(self) -> None:
        detect_layer = self.yolo.model.model[-1]      # the Detect head

        def _capture(_module, inputs):
            # Detect receives a list of FPN feature maps [P3, P4, P5].
            self._features = list(inputs[0])

        self._hook_handle = detect_layer.register_forward_pre_hook(_capture)

    @property
    def fpn_channels(self) -> Optional[List[int]]:
        if self._features is None:
            return None
        return [f.shape[1] for f in self._features]

    # ------------------------------------------------------------------ #
    def detect(self, image, conf: float = 0.25, iou: float = 0.45, imgsz: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Run detection on a single image (path / numpy HWC BGR / torch CHW).

        ``imgsz`` defaults to the weights' training size (Ultralytics keeps it in the
        checkpoint: 1248 for the KITTI fine-tune). Returns ``{boxes (N,4) xyxy,
        scores (N,), labels (N,)}`` as NumPy arrays.
        """
        kw = {"imgsz": imgsz} if imgsz else {}
        results = self.yolo.predict(image, conf=conf, iou=iou, device=self.device, verbose=False,
                                    half=self.half, **kw)
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return {"boxes": np.zeros((0, 4)), "scores": np.zeros((0,)), "labels": np.zeros((0,), dtype=int)}
        return {
            "boxes": r.boxes.xyxy.cpu().numpy(),
            "scores": r.boxes.conf.cpu().numpy(),
            "labels": r.boxes.cls.cpu().numpy().astype(int),
        }

    def extract_features(self, image) -> Dict[str, "np.ndarray"]:
        """Run a forward pass and return the captured FPN maps as ``{p3, p4, p5}``.

        Maps are ordered by decreasing resolution (P3 finest). Requires
        ``capture_features=True``.
        """
        if self._hook_handle is None:
            raise RuntimeError("CameraBranch was built with capture_features=False")
        self._features = None
        self.yolo.predict(image, device=self.device, verbose=False)
        if not self._features:
            raise RuntimeError("FPN features were not captured; check the Detect hook")
        feats = sorted(self._features, key=lambda f: f.shape[-1], reverse=True)
        return {name: f for name, f in zip(("p3", "p4", "p5"), feats)}

    def use_tensorrt(self, engine_path, image_hw=(384, 1248), level: str = "p3") -> None:
        """Serve ``level`` from a TensorRT engine built by
        :func:`perceptnet.optimization.export_onnx.export_camera_neck` (+ ``build_engine``)
        whenever the padded input is ``image_hw``; other sizes run in PyTorch."""
        from perceptnet.optimization.trt_runtime import TRTBackboneHead

        self.trt = TRTBackboneHead(engine_path, device=self.device)
        self.trt_hw, self.trt_level = tuple(image_hw), level

    def features_from_tensor(self, image) -> Dict[str, "torch.Tensor"]:
        """Pixel-aligned FPN maps ``{p3, p4, p5}`` for an RGB image tensor in ``[0, 1]``.

        ``predict()`` letterboxes (resizes + pads) the input, so its feature maps are
        in letterboxed coordinates and an ROI projected into the *original* image
        would pool the wrong place. Here the image is only padded at the bottom/right
        to a multiple of 32 (gray, like Ultralytics' letterbox fill) and run through
        the network directly: P3 cell ``(i, j)`` covers original pixels
        ``[8i, 8i+8) x [8j, 8j+8)``, so ROIAlign with ``spatial_scale=1/8`` is exact.

        Args:
            image: ``(3, H, W)`` or ``(1, 3, H, W)`` float tensor, RGB, values in [0, 1]
                (the KITTIDataset ``image`` format), or an ``(H, W, 3)`` uint8 RGB tensor as
                decoded, converted on the device to the same values (:func:`network_input`).
        """
        import torch

        if self._hook_handle is None:
            raise RuntimeError("CameraBranch was built with capture_features=False")
        net = self.yolo.model
        dtype = torch.float16 if self.half else torch.float32
        if not getattr(self, "_net_ready", False) or next(net.parameters()).dtype != dtype:
            net.to(self.device, dtype).eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self._net_ready = True
        x = network_input(image, dtype, self.device)
        if self.trt is not None and tuple(x.shape[-2:]) == self.trt_hw and x.shape[0] == 1:
            return {self.trt_level: self.trt(x)[self.trt_level]}
        self._features = None
        with torch.no_grad():
            net(x)
        if not self._features:
            raise RuntimeError("FPN features were not captured; check the Detect hook")
        feats = sorted(self._features, key=lambda f: f.shape[-1], reverse=True)
        return {name: f.float() for name, f in zip(("p3", "p4", "p5"), feats)}

    def detections_from_tensor(self, image, conf: float = 0.05, iou: float = 0.45,
                               max_det: int = 300) -> Dict[str, np.ndarray]:
        """2D detections from the network's own pass on the padded image, the pass that gives
        :meth:`features_from_tensor` its maps (box painting, plan A8): ``{boxes (N, 4) xyxy in the
        original image's pixels, scores (N,), labels (N,)}``, per-class NMS at ``iou``.

        Unlike :meth:`detect` (Ultralytics' predictor, which letterboxes) nothing is resized: the
        image is only padded at the bottom and right, so boxes are already in its pixels, and the
        FPN maps of the same pass stay in ``self._features`` for the fusion head. Boxes differ
        from :meth:`detect`'s by a pixel or two, from the resizing.
        """
        import torch

        try:                                          # Ultralytics moved it after 8.2
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:  # pragma: no cover - depends on the installed Ultralytics
            from ultralytics.utils.ops import non_max_suppression

        if self._hook_handle is None:
            raise RuntimeError("CameraBranch was built with capture_features=False")
        net = self.yolo.model
        dtype = torch.float16 if self.half else torch.float32
        if not getattr(self, "_net_ready", False) or next(net.parameters()).dtype != dtype:
            net.to(self.device, dtype).eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self._net_ready = True
        h, w = image_hw(image)
        x = network_input(image, dtype, self.device)
        self._features = None
        with torch.no_grad():
            out = net(x)
            preds = out[0] if isinstance(out, (list, tuple)) else out
            det = non_max_suppression(preds.float(), conf_thres=conf, iou_thres=iou, max_det=max_det)[0]
        det = det.cpu().numpy()
        boxes = det[:, :4].astype(np.float64)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)       # padding lies outside the image
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return {"boxes": boxes, "scores": det[:, 4].astype(np.float64), "labels": det[:, 5].astype(int)}

    def __call__(self, image, conf: float = 0.25) -> Tuple[Dict, Dict]:
        """Return ``(detections, fpn_features)`` from a single forward pass."""
        self._features = None
        results = self.yolo.predict(image, conf=conf, device=self.device, verbose=False)
        r = results[0]
        dets = (
            {"boxes": np.zeros((0, 4)), "scores": np.zeros((0,)), "labels": np.zeros((0,), dtype=int)}
            if r.boxes is None or len(r.boxes) == 0
            else {
                "boxes": r.boxes.xyxy.cpu().numpy(),
                "scores": r.boxes.conf.cpu().numpy(),
                "labels": r.boxes.cls.cpu().numpy().astype(int),
            }
        )
        feats = {}
        if self._features:
            ordered = sorted(self._features, key=lambda f: f.shape[-1], reverse=True)
            feats = {name: f for name, f in zip(("p3", "p4", "p5"), ordered)}
        return dets, feats

    def __del__(self):
        if getattr(self, "_hook_handle", None) is not None:
            self._hook_handle.remove()
