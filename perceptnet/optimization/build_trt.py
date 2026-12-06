"""Build TensorRT engines (FP32 / FP16 / INT8) from the backbone+head ONNX (ADR-004).

**GPU-only.** TensorRT has no macOS wheels, so the import is guarded: this module imports
anywhere, and the build functions raise a clear error without TensorRT.

Two TensorRT generations are supported:

* **TensorRT <= 10** ("weakly typed"): FP16 / INT8 are builder flags, and INT8 uses
  post-training calibration (:class:`BEVEntropyCalibrator`).
* **TensorRT >= 11** ("strongly typed", needs compute capability >= 7.5): the ONNX graph
  carries the precision. FP16 comes from a half-precision export
  (``export_backbone_head(half=True)``); INT8 from explicit quantize/dequantize nodes
  inserted by NVIDIA ModelOpt (:func:`quantize_onnx_int8`).

Either way INT8 is calibrated on BEV pseudo-images from *training* frames — never the
validation frames the mAP drop is then measured on. Device memory comes from PyTorch
tensors, so no pycuda is needed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

try:
    import tensorrt as trt

    _HAS_TRT = True
except ImportError:  # pragma: no cover - expected off the GPU box
    trt = None
    _HAS_TRT = False


def tensorrt_available() -> bool:
    return _HAS_TRT


def strongly_typed() -> bool:
    """TensorRT >= 11 dropped the FP16/INT8 builder flags and implicit INT8 calibration:
    precision comes from the ONNX graph itself (FP16 casts, INT8 Q/DQ nodes)."""
    return _HAS_TRT and not hasattr(trt.BuilderFlag, "FP16")


def _require_trt():
    if not _HAS_TRT:
        raise RuntimeError(
            "TensorRT is not installed. Engines are built on the CUDA box "
            "(pip install tensorrt-cu12; see cluster/explorer/setup_env.sh)."
        )


if _HAS_TRT and hasattr(trt, "IInt8EntropyCalibrator2"):    # TensorRT <= 10 only

    class BEVEntropyCalibrator(trt.IInt8EntropyCalibrator2):
        """Feeds pre-computed BEV pseudo-images (CUDA tensors) to the INT8 calibrator."""

        def __init__(self, batches: List["torch.Tensor"], cache_file: Optional[str] = None):
            super().__init__()
            self.batches = [b.contiguous().float() for b in batches]
            self.index = 0
            self.cache_file = cache_file

        def get_batch_size(self) -> int:
            return int(self.batches[0].shape[0]) if self.batches else 1

        def get_batch(self, names):
            if self.index >= len(self.batches):
                return None
            t = self.batches[self.index]
            self.index += 1
            return [int(t.data_ptr())]

        def read_calibration_cache(self):
            if self.cache_file and Path(self.cache_file).exists():
                return Path(self.cache_file).read_bytes()
            return None

        def write_calibration_cache(self, cache):
            if self.cache_file:
                Path(self.cache_file).write_bytes(bytes(cache))

else:  # pragma: no cover
    BEVEntropyCalibrator = None


def build_engine(
    onnx_path: str,
    engine_path: str,
    precision: str = "fp16",
    workspace_gb: int = 4,
    int8_calibrator: Optional[object] = None,
    max_aux_streams: Optional[int] = None,
) -> str:
    """Build and serialize a TensorRT engine from an ONNX file.

    Args:
        onnx_path: source ONNX model.
        engine_path: output ``.trt`` path.
        precision: ``"fp32"``, ``"fp16"``, or ``"int8"`` (INT8 also enables FP16, so
            layers without an INT8 kernel fall back to FP16 rather than FP32).
        workspace_gb: builder workspace in GiB.
        int8_calibrator: a ``trt.IInt8Calibrator`` (required for ``"int8"``).
        max_aux_streams: auxiliary streams TensorRT may run layers on (``0``: one stream, a fixed
            execution order; ``None``: TensorRT's choice).

    Returns:
        ``engine_path`` on success.
    """
    _require_trt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    if strongly_typed():
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    elif int(trt.__version__.split(".")[0]) >= 10:
        flags = 0
    else:
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"failed to parse ONNX:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    if max_aux_streams is not None:
        config.max_aux_streams = max_aux_streams
    if strongly_typed():
        pass                    # precision is encoded in the ONNX (see quantize_onnx_int8 / half export)
    elif precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        if int8_calibrator is None:
            raise ValueError("int8 precision requires an int8_calibrator")
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        config.int8_calibrator = int8_calibrator
    elif precision != "fp32":
        raise ValueError(f"unknown precision {precision!r}")

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    Path(engine_path).parent.mkdir(parents=True, exist_ok=True)
    Path(engine_path).write_bytes(bytes(serialized))
    return engine_path


def calibration_batches(model, point_clouds: Iterable["torch.Tensor"]) -> List["torch.Tensor"]:
    """BEV pseudo-images for INT8 calibration, computed with the model's own PillarFeatureNet."""
    import torch

    out = []
    with torch.no_grad():
        for pts in point_clouds:
            out.append(model.pseudo_image([pts]).contiguous())
    return out


HIGH_PRECISION_PREFIXES = ("/head/",)


def dense_onnx(model, precision: str, workdir, calib_clouds=(), calib_max: int = 128,
               int8_method: str = "entropy", reuse: bool = False, int8_keep=()) -> Path:
    """The backbone + head ONNX (with the BEV features) an engine of ``precision`` is built from.

    FP32 is the plain export. Under strongly typed TensorRT, FP16 is a half-precision export (the
    model must be on CUDA) and INT8 the FP32 graph with ModelOpt Q/DQ nodes, calibrated on BEV
    pseudo-images of ``calib_clouds`` (training scans, at most ``calib_max``). Weakly typed
    TensorRT takes the FP32 graph and precision flags. Files already in ``workdir`` are kept when
    ``reuse`` (the caller vouches they come from the same weights). ``int8_keep``: name prefixes of
    more nodes to keep in FP16 besides :data:`HIGH_PRECISION_PREFIXES` (mixed-precision INT8).
    """
    import torch

    from perceptnet.optimization.export_onnx import export_backbone_head

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    onnx32 = workdir / "pointpillars_dense_fp32.onnx"
    if not (reuse and onnx32.exists()):
        device = next(model.parameters()).device
        export_backbone_head(model.cpu(), str(onnx32), with_features=True)
        model.to(device)
    if precision == "fp32" or not strongly_typed():
        return onnx32
    if precision == "fp16":
        out = workdir / "pointpillars_dense_fp16.onnx"
        if not (reuse and out.exists()):
            export_backbone_head(model, str(out), with_features=True, half=True)
        return out
    if precision == "int8":
        out = workdir / "pointpillars_dense_int8_qdq.onnx"
        if not (reuse and out.exists()):
            batches = calibration_batches(model, [c.cuda() for c in calib_clouds])
            if not batches:
                raise ValueError("INT8 needs calibration scans from the training split")
            calib = torch.cat(batches[:calib_max]).cpu().numpy()
            print(f"quantizing ONNX to INT8 Q/DQ ({int8_method} calibration) on {len(calib)} train frames ...",
                  flush=True)
            quantize_onnx_int8(str(onnx32), str(out), calib, method=int8_method,
                               keep_high_precision=HIGH_PRECISION_PREFIXES + tuple(int8_keep))
        return out
    raise ValueError(f"unknown precision {precision!r}")


def quantize_onnx_int8(onnx_path: str, output_path: str, calibration_bev, method: str = "entropy",
                       keep_high_precision=HIGH_PRECISION_PREFIXES) -> str:
    """Insert INT8 Q/DQ nodes with NVIDIA ModelOpt (explicit quantization for TensorRT >= 10).

    ``calibration_bev`` is an ``(N, C, H, W)`` float32 array of BEV pseudo-images from
    training frames. Nodes whose names start with ``keep_high_precision`` stay FP16: by
    default the detection head's output convolutions. Quantizing them took Car 3D AP
    (IoU 0.7, the most localization-sensitive metric) from 65 to 13 on 300 val frames.
    ``method``: ``entropy`` (KL-optimal ranges, which clip rare outliers; TensorRT's own
    calibrator) or ``max``. On the full val split ``max`` cost 2.4-3.1 Car AP and
    ``entropy`` 0.65 (ADR-004).
    """
    import numpy as np
    import onnx
    import onnxruntime
    from modelopt.onnx.quantization import quantize

    if hasattr(onnxruntime, "preload_dlls"):
        # CUDA and cuDNN from the NVIDIA pip packages PyTorch uses: without them on the library path
        # the CUDA provider fails to load and calibration falls back to the CPU (minutes, not seconds)
        try:
            onnxruntime.preload_dlls()
        except Exception:                     # calibration still works on the CPU
            pass

    exclude = [n.name for n in onnx.load(str(onnx_path)).graph.node
               if any(n.name.startswith(p) for p in keep_high_precision)] or None
    # Calibrate with ONNX Runtime on CUDA (CPU fallback); ModelOpt's default list also tries
    # the TensorRT provider, which fails on GPUs TensorRT does not support. Layers left
    # unquantized run in FP16 (ModelOpt's default high-precision type).
    quantize(onnx_path=str(onnx_path), quantize_mode="int8",
             calibration_data={"bev": np.ascontiguousarray(calibration_bev, dtype=np.float32)},
             calibration_method=method, calibration_eps=["cuda:0", "cpu"], nodes_to_exclude=exclude,
             output_path=str(output_path))
    return str(output_path)
