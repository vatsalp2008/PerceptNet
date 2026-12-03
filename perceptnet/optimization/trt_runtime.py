"""Run a serialized TensorRT engine as the PointPillars dense backend.

    runner = TRTBackboneHead("outputs/trt/pointpillars_fp16.trt")
    model.dense_backend = runner           # model.forward now runs backbone+head in TensorRT

Inputs and outputs are CUDA ``torch`` tensors (no host copies, no pycuda). The engine
runs on its own CUDA stream (TensorRT adds synchronizations on the legacy default
stream), fenced against the current PyTorch stream on both sides, so it still orders
correctly with the PyTorch pre-processing before it and the decoding after it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch

from perceptnet.optimization.build_trt import _require_trt

_TORCH_DTYPES = {}


def _torch_dtype(trt_dtype):
    import tensorrt as trt

    if not _TORCH_DTYPES:
        _TORCH_DTYPES.update({trt.float32: torch.float32, trt.float16: torch.float16,
                              trt.int32: torch.int32, trt.int8: torch.int8, trt.bool: torch.bool})
    return _TORCH_DTYPES[trt_dtype]


class TRTBackboneHead:
    """Callable ``bev (B, C, ny, nx) -> {cls_preds, box_preds, dir_preds[, bev_features]}``."""

    def __init__(self, engine_path, device: str = "cuda"):
        _require_trt()
        import tensorrt as trt

        self.device = torch.device(device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not deserialize TensorRT engine {engine_path}")
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs).append(name)
        self._buffers: Dict[str, torch.Tensor] = {}
        self.stream = torch.cuda.Stream(device=self.device)

    def __call__(self, bev: torch.Tensor) -> dict:
        name = self.inputs[0]
        bev = bev.to(self.device, torch.float32).contiguous()
        if tuple(self.context.get_tensor_shape(name)) != tuple(bev.shape):
            self.context.set_input_shape(name, tuple(bev.shape))
        self.context.set_tensor_address(name, int(bev.data_ptr()))
        result = {}
        for out in self.outputs:
            shape = tuple(self.context.get_tensor_shape(out))
            buf = self._buffers.get(out)
            if buf is None or tuple(buf.shape) != shape:
                buf = torch.empty(shape, dtype=_torch_dtype(self.engine.get_tensor_dtype(out)), device=self.device)
                self._buffers[out] = buf
            self.context.set_tensor_address(out, int(buf.data_ptr()))
            result[out] = buf
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)                  # the BEV input is complete
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        bev.record_stream(self.stream)                    # keep the input alive until TensorRT has read it
        current.wait_stream(self.stream)                  # outputs are complete before PyTorch reads them
        # outputs are reused buffers: hand out views the caller may keep until the next call
        return {k: v.float() for k, v in result.items()}
