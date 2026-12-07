"""Run serialized TensorRT engines: the PointPillars dense backend, or the whole LiDAR stage.

    runner = TRTBackboneHead("outputs/trt/pointpillars_fp16.trt")
    model.dense_backend = runner           # model.forward now runs backbone+head in TensorRT

    net.use_lidar_engine(TRTLidarE2E("outputs/trt/pointpillars_e2e_fp16.trt"))
                                           # points -> detections in one engine (TRTLidarE2E, below)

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


class TRTLidarE2E:
    """Callable ``points (N, 4) -> padded detections``: the end-to-end LiDAR engine (plan P3.4,
    :mod:`perceptnet.optimization.e2e_engine`).

    Points are copied into a fixed device buffer and the engine runs on its own stream, replayed
    from a CUDA graph captured after the first call (``cuda_graph=True``). The outputs are fixed
    buffers too: the returned tensors (``boxes``, ``scores``, ``labels``, ``class_probs``,
    ``features``, ``n_detections``) stay valid until the next call, rows past ``n_detections``
    being padding. Nothing here waits for the GPU; reading ``n_detections`` on the host does.
    """

    def __init__(self, engine_path, device: str = "cuda", cuda_graph: bool = True):
        _require_trt()
        import tensorrt as trt

        from perceptnet.optimization.e2e_engine import INPUTS, OUTPUTS, read_meta
        from perceptnet.optimization.plugins import load_plugins

        load_plugins()                                    # before deserializing: the engine holds plugin layers
        self.device = torch.device(device)
        self.meta = read_meta(engine_path) or {}
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not deserialize TensorRT engine {engine_path}")
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        if sorted(names) != sorted(INPUTS + OUTPUTS):
            raise ValueError(f"{engine_path} is not an end-to-end LiDAR engine (tensors {names})")
        self.context = self.engine.create_execution_context()
        self.buffers: Dict[str, torch.Tensor] = {}
        for name in names:
            shape = tuple(self.engine.get_tensor_shape(name))
            # the points buffer has one spare row past what the engine reads: the masked load
            # (__call__'s keep) sends the points it drops there
            alloc = (shape[0] + 1, *shape[1:]) if name == "points" else shape
            buf = torch.zeros(alloc, dtype=_torch_dtype(self.engine.get_tensor_dtype(name)), device=self.device)
            self.buffers[name] = buf[: shape[0]] if name == "points" else buf
            self.context.set_tensor_address(name, int(buf.data_ptr()))
            if name == "points":
                self._points_with_spare = buf
        self.outputs = OUTPUTS
        self.capacity = int(self.buffers["points"].shape[0])
        self.stream = torch.cuda.Stream(device=self.device)
        self.cuda_graph = cuda_graph
        self._graph = None

    def __call__(self, points, keep=None) -> dict:
        """Detect in ``points (N, 4)``. ``keep``: an optional ``(N,)`` bool mask on the points'
        device (the ROS node's camera-view crop): only those points are loaded, in their order,
        compacted on the device, so their count never travels to the host; the engine sees
        exactly what ``points[keep]`` would give it."""
        points = torch.as_tensor(points, dtype=torch.float32)
        n = int(points.shape[0])
        if keep is not None and n > self.capacity:       # too many to stage whole: compact first (a host sync)
            points, keep = points[keep.to(points.device)], None
            n = int(points.shape[0])
        if n > self.capacity:
            raise ValueError(f"{n} points exceed the engine's capacity of {self.capacity}")
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)                  # the points (and the mask) are complete
        with torch.cuda.stream(self.stream):
            if keep is None:
                if n:
                    self.buffers["points"][:n].copy_(points[:, :4], non_blocking=True)
                self.buffers["n_points"].fill_(n)
            else:
                keep = keep.to(self.device)
                slot = torch.where(keep, torch.cumsum(keep, 0) - 1, self.capacity)    # dropped: the spare row
                self._points_with_spare.index_copy_(0, slot, points[:, :4].to(self.device))
                self.buffers["n_points"].copy_(keep.sum(dtype=torch.int32).reshape(1))
                keep.record_stream(self.stream)
            if self._graph is not None:
                self._graph.replay()
            else:
                if not self.context.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError("TensorRT execution failed")
                if self.cuda_graph:                       # the first run initialized everything: capture
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=self.stream):
                        self.context.execute_async_v3(self.stream.cuda_stream)
                    self._graph = graph
        if points.is_cuda:
            points.record_stream(self.stream)             # keep the input alive until it is copied
        current.wait_stream(self.stream)                  # outputs are complete before PyTorch reads them
        return {name: self.buffers[name] for name in self.outputs}


def attach_lidar_engine(net, engine_path, device: str = "cuda") -> str:
    """Give PerceptNet ``net`` the LiDAR engine at ``engine_path``: an end-to-end engine (it has a
    sidecar saying so) runs the whole LiDAR stage, a dense one the backbone and head. Returns
    ``"e2e"`` or ``"dense"``."""
    from perceptnet.optimization.e2e_engine import is_e2e_engine

    if is_e2e_engine(engine_path):
        net.use_lidar_engine(TRTLidarE2E(engine_path, device=device))
        return "e2e"
    net.lidar.dense_backend = TRTBackboneHead(engine_path, device=device)
    return "dense"
