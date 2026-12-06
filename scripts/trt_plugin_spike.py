#!/usr/bin/env python
"""P3.0 feasibility spike: our own TensorRT plugin library, end to end (plan P3, ADR-010).

    csrc/trt_plugins/build.sh && python scripts/trt_plugin_spike.py

Checks, on this machine's GPU and TensorRT:
1. the library loads into TensorRT's plugin registry;
2. an engine built around the plugin computes y = scale * x, in FP32 and FP16;
3. the engine survives serialization (deserialized with the library loaded);
4. execute_async_v3 can be captured in a CUDA graph and replayed with new input data;
5. the plugin's time per call.
Exits 1 on any failure. Run it in every environment the plugins must work in (the cluster
venv, the ROS image).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def build(trt, logger, dtype, scale, n):
    from perceptnet.optimization.plugins import plugin_layer

    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    x = network.add_input("x", dtype, (1, n))
    y = plugin_layer(network, "Scale", [x], scale=scale).get_output(0)
    y.name = "y"
    network.mark_output(y)
    blob = builder.build_serialized_network(network, builder.create_builder_config())
    if blob is None:
        raise RuntimeError("engine build failed")
    return bytes(blob)


def main() -> int:
    import tensorrt as trt
    import torch

    from perceptnet.optimization.plugins import library_fingerprint, library_path, load_plugins

    print(f"TensorRT {trt.__version__}, torch {torch.__version__}, {torch.cuda.get_device_name(0)}; "
          f"library {library_path()} ({library_fingerprint()})")
    load_plugins()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    ok = True
    for dtype, tdt, tol in ((trt.float32, torch.float32, 0.0), (trt.float16, torch.float16, 1e-3)):
        n, scale = 1 << 20, 2.5
        engine = runtime.deserialize_cuda_engine(build(trt, logger, dtype, scale, n))
        ctx = engine.create_execution_context()
        x = torch.randn(1, n, device="cuda", dtype=tdt)
        y = torch.empty_like(x)
        ctx.set_tensor_address("x", x.data_ptr())
        ctx.set_tensor_address("y", y.data_ptr())
        stream = torch.cuda.Stream()
        ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        err = (y.float() - x.float() * scale).abs().max().item()
        good = err <= tol * scale * x.float().abs().max().item()
        print(f"{str(tdt):14s} engine run: max |error| {err:.3g} -> {'ok' if good else 'WRONG'}")
        ok &= good
        # CUDA graph: capture one execution, then replay it on new input data in the same buffer
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ctx.execute_async_v3(stream.cuda_stream)
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        err = (y.float() - x.float() * scale).abs().max().item()
        good = err <= tol * scale * x.float().abs().max().item()
        print(f"{str(tdt):14s} CUDA graph replay: max |error| {err:.3g} -> {'ok' if good else 'WRONG'}")
        ok &= good
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(200):
            graph.replay()
        torch.cuda.synchronize()
        print(f"{str(tdt):14s} {n} elements: {1e3 * (time.perf_counter() - t) / 200:.3f} ms per graph replay")
    print("spike: PASS" if ok else "spike: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
