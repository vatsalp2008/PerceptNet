#!/usr/bin/env python
"""Build the TensorRT engines the ROS node and the benchmark run, for this GPU (ADR-004, ADR-011).

    python scripts/build_engines.py [--lidar-checkpoint ...] [--fusion-checkpoint ...] \\
        [--precision fp16] [--engine-dir outputs/trt]

Writes ``pointpillars_<precision>.trt`` (PointPillars backbone + head), with the plugin library
built (``make plugins``) also ``pointpillars_e2e_<precision>.trt`` (the whole LiDAR stage, points
to detections, ADR-010), and, when a fusion head with a camera is given, ``yolo_neck_fp16.trt``
(the YOLO backbone + neck that feeds it, from the camera weights the head was trained with). Engines are specific to the GPU and TensorRT version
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
    p.add_argument("--no-e2e", action="store_true", help="skip the end-to-end engine (built when the plugin "
                                                          "library exists)")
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
    from perceptnet.optimization.plugins import library_path
    if not args.no_e2e and library_path().is_file():
        from perceptnet.optimization.e2e_engine import build_e2e_engine

        built.insert(0, build_e2e_engine(lidar, lcfg.get("postprocess", {}), args.precision, engine_dir,
                                         rebuild=args.rebuild))
    elif not args.no_e2e:
        print(f"no plugin library at {library_path()} (make plugins): end-to-end engine skipped")
    if args.fusion_checkpoint:
        fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
        model = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint,
                                 camera_weights=args.camera_weights, device="cuda")
        if model.camera is not None:
            built.append(bench.build_camera_engine(model.camera, engine_dir, half=True))
    for engine in built:
        print(f"{engine}  ({engine.stat().st_size / 1e6:.1f} MB)")
    lidar_engine = built[0]                       # the end-to-end engine when there is one
    camera = [e for e in built if e.name.startswith("yolo")]
    print(f"use them in the ROS node with -p use_tensorrt:=true -p lidar_engine:={lidar_engine}"
          + "".join(f" -p camera_engine:={e}" for e in camera))


if __name__ == "__main__":
    main()
