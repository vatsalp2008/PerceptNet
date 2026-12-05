#!/usr/bin/env python
"""Build the TensorRT engines the ROS node and the benchmark run, for this GPU (ADR-004, ADR-011).

    python scripts/build_engines.py [--lidar-checkpoint ...] [--fusion-checkpoint ...] \\
        [--precision fp16] [--engine-dir outputs/trt]

Writes ``pointpillars_<precision>.trt`` (PointPillars backbone + head) and, when a fusion head
with a camera is given, ``yolo_neck_fp16.trt`` (the YOLO backbone + neck that feeds it, from the
camera weights the head was trained with). Engines are specific to the GPU and TensorRT version
that built them, which is why releases ship weights, never engines. Existing engines are reused
only if they were built from the same weights. INT8 needs calibration frames: use
scripts/benchmark.py --data-root for it.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.models.builder import build_lidar, build_perceptnet  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", default=str(REPO / "checkpoints" / "pointpillars" / "pointpillars.pth"))
    p.add_argument("--fusion-checkpoint", default=str(REPO / "checkpoints" / "fusion" / "fusion_head.pth"),
                   help="its camera gets an engine too ('' to skip)")
    p.add_argument("--camera-weights", default=None, help="default: the ones the fusion head was trained with")
    p.add_argument("--precision", default="fp16", choices=["fp32", "fp16"])
    p.add_argument("--engine-dir", default=str(REPO / "outputs" / "trt"))
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args(argv)

    from perceptnet.optimization.build_trt import tensorrt_available
    if not (torch.cuda.is_available() and tensorrt_available()):
        raise SystemExit("TensorRT engines need a CUDA GPU and TensorRT (requirements-gpu.txt)")
    for path in (args.lidar_checkpoint, args.fusion_checkpoint):
        if path and not Path(path).exists():
            raise SystemExit(f"{path} not found: run `make weights` for the released models")
    spec = importlib.util.spec_from_file_location("benchmark", REPO / "scripts" / "benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    engine_dir = Path(args.engine_dir)
    lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
    lidar = build_lidar(lcfg, args.lidar_checkpoint, "cuda")
    bench.build_trt_engines(lidar, [f"trt-{args.precision}"], engine_dir, calib_clouds=[], rebuild=args.rebuild)
    built = [engine_dir / f"pointpillars_{args.precision}.trt"]
    if args.fusion_checkpoint:
        fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
        model = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint,
                                 camera_weights=args.camera_weights, device="cuda")
        if model.camera is not None:
            built.append(bench.build_camera_engine(model.camera, engine_dir, half=True))
    for engine in built:
        print(f"{engine}  ({engine.stat().st_size / 1e6:.1f} MB)")
    print("use them in the ROS node with -p use_tensorrt:=true "
          + " ".join(f"-p {'lidar' if e.name.startswith('pointpillars') else 'camera'}_engine:={e}" for e in built))


if __name__ == "__main__":
    main()
