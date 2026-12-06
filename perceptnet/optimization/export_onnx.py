"""Export the PointPillars backbone + detection head to ONNX, verified against
ONNX Runtime on CPU.

Only the dense part of the network (BEV pseudo-image -> detection maps) is exported.
The pillarization / scatter step stays in Python pre-processing **outside** the ONNX
graph: it depends on dynamic point counts and uses scatter ops that TensorRT ingests
poorly (ADR-004). The camera branch (Ultralytics) exports through its own
``yolo export format=onnx`` path.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from perceptnet.models.lidar_branch import PointPillars


OUTPUT_NAMES = ("cls_preds", "box_preds", "dir_preds", "bev_features")


def dense_output_names(model, with_features: bool = True) -> list:
    """The dense part's outputs, named as ``model.dense`` names them: a TensorRT engine of it
    returns the same dict. PointPillars: ``cls_preds, box_preds, dir_preds[, bev_features]``;
    CenterPillar: ``bev_features`` and each group's ``heatmap_g, reg_g, iou_g``."""
    if hasattr(model, "groups"):                       # CenterPillar
        return ["bev_features"] + [f"{k}_{g}" for g in range(len(model.groups)) for k in ("heatmap", "reg", "iou")]
    return list(OUTPUT_NAMES if with_features else OUTPUT_NAMES[:3])


class BackboneHead(nn.Module):
    """ONNX-friendly wrapper: BEV pseudo-image in, head maps (+ backbone features) out.

    ``with_features`` adds the backbone output, which the fusion head samples per
    proposal, so a TensorRT engine can stand in for the whole dense part of the model.
    For CenterPillar the outputs are its :meth:`dense` dict in :func:`dense_output_names`' order.
    The modules keep their names (``/backbone/...``, ``/head/...``; CenterPillar's ``/stem/``,
    ``/up/``, ``/fuse/``, ``/heads.N/``), which the INT8 recipe selects layers by.
    """

    def __init__(self, model: PointPillars, with_features: bool = False):
        super().__init__()
        self.names = dense_output_names(model, with_features)
        self.backbone = model.backbone
        self.center = hasattr(model, "groups")
        if self.center:
            self.groups = model.groups
            self.heads = model.heads
            if model.needs_hires:
                self.stem, self.up, self.fuse = model.stem, model.up, model.fuse
        else:
            self.head = model.head

    def forward(self, bev: torch.Tensor):
        feats = self.backbone(bev)
        if not self.center:
            out = self.head(feats)
            out["bev_features"] = feats
        else:                                          # CenterPillar.dense, on the same modules
            out = {"bev_features": feats}
            hires = None
            if hasattr(self, "stem"):
                ny, nx = bev.shape[-2:]
                hires = self.fuse(torch.cat([self.stem(bev), self.up(feats)[..., :ny, :nx]], dim=1))
            for g, ((_, stride), head) in enumerate(zip(self.groups, self.heads)):
                out[f"heatmap_{g}"], out[f"reg_{g}"], out[f"iou_{g}"] = head(hires if stride == 1 else feats)
        return tuple(out[n] for n in self.names)


class HalfBackboneHead(BackboneHead):
    """FP16 variant for strongly typed TensorRT (>= 11): the graph itself computes in
    half precision, with FP32 at the input/output boundary (casts inside the graph)."""

    def forward(self, bev: torch.Tensor):
        outs = super().forward(bev.half())
        return tuple(o.float() for o in outs)


def export_backbone_head(
    model: PointPillars,
    output_path: str,
    grid_size: Optional[Tuple[int, int]] = None,
    opset: int = 17,
    dynamic_batch: bool = False,
    with_features: bool = False,
    half: bool = False,
) -> str:
    """Export ``model``'s backbone+head to ONNX. Returns the output path.

    ``half=True`` exports an FP16-compute graph (needs the model on CUDA, where half
    convolutions run); the model's own parameters are left in FP32.
    """
    if half:
        import copy

        device = next(model.parameters()).device
        wrapper = HalfBackboneHead(copy.deepcopy(model).half(), with_features).eval().to(device)
    else:
        wrapper = BackboneHead(model, with_features).eval()
    nx, ny = grid_size or model.cfg.grid_size
    dummy = torch.randn(1, model.cfg.pillar_feat_channels, ny, nx, device=next(wrapper.parameters()).device)

    names = dense_output_names(model, with_features)
    dynamic_axes = {n: {0: "batch"} for n in ["bev"] + names} if dynamic_batch else None
    kwargs = dict(
        opset_version=opset,
        input_names=["bev"],
        output_names=names,
        dynamic_axes=dynamic_axes,
    )
    # Use the legacy TorchScript exporter (stable for conv/bn/convtranspose/resize and
    # free of the onnxscript dependency the new dynamo exporter pulls in). Fall back
    # for torch versions that don't accept the `dynamo` kwarg.
    try:
        torch.onnx.export(wrapper, dummy, output_path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, output_path, **kwargs)
    return output_path


def verify_onnx(onnx_path: str, model: PointPillars, grid_size: Optional[Tuple[int, int]] = None,
                atol: float = 1e-3) -> bool:
    """Check the ONNX graph matches PyTorch on a random BEV input (CPU)."""
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    with_features = "bev_features" in [o.name for o in sess.get_outputs()]
    wrapper = BackboneHead(model, with_features).eval()
    nx, ny = grid_size or model.cfg.grid_size
    dummy = torch.randn(1, model.cfg.pillar_feat_channels, ny, nx)

    with torch.no_grad():
        torch_out = wrapper(dummy)

    ort_out = sess.run(None, {"bev": dummy.numpy()})

    return all(
        np.allclose(t.numpy(), o, atol=atol)
        for t, o in zip(torch_out, ort_out)
    )


# --------------------------------------------------------------------------- #
# Camera branch: YOLO v8 backbone + neck -> one FPN map (TensorRT camera engine)
# --------------------------------------------------------------------------- #
FPN_INDEX = {"p3": 0, "p4": 1, "p5": 2}


class YoloNeck(nn.Module):
    """Ultralytics YOLO v8 ``DetectionModel`` up to (not including) the Detect head,
    returning one FPN map. At batch 1 the PyTorch network is launch-bound (~170 small
    layers dispatched from Python), which a TensorRT engine of this graph removes."""

    def __init__(self, det_model, level: str = "p3", half: bool = False):
        super().__init__()
        self.layers = det_model.model
        self.save = set(det_model.save)
        self.index = FPN_INDEX[level]
        self.half = half

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image.half() if self.half else image
        detect = self.layers[-1]
        y = []
        for m in self.layers:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if m is detect:                     # its inputs are the FPN maps [P3, P4, P5]
                return x[self.index].float()
            x = m(x)
            y.append(x if m.i in self.save else None)
        raise RuntimeError("no Detect layer found")


def export_camera_neck(camera, output_path: str, image_hw=(384, 1248), level: str = "p3",
                       half: bool = False, opset: int = 17) -> str:
    """Export a :class:`~perceptnet.models.camera_branch.CameraBranch`'s backbone + neck
    (fixed input ``(1, 3, H, W)``, RGB in [0, 1], already padded to a multiple of 32)."""
    import copy

    net = camera.yolo.model
    device = next(net.parameters()).device
    model = copy.deepcopy(net).float().eval()
    if half:
        model = model.half()
    wrapper = YoloNeck(model, level, half).eval().to(device)
    dummy = torch.rand(1, 3, *image_hw, device=device)
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, dummy, output_path, dynamo=False, opset_version=opset,
                              input_names=["image"], output_names=[level])
        except TypeError:
            torch.onnx.export(wrapper, dummy, output_path, opset_version=opset,
                              input_names=["image"], output_names=[level])
    return output_path
