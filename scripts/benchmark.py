#!/usr/bin/env python
"""Inference benchmark: PyTorch CPU / GPU vs TensorRT FP32 / FP16 / INT8 (spec Module 6).

    python scripts/benchmark.py --lidar-checkpoint checkpoints/pointpillars/pointpillars.pth \\
        --data-root data/kitti                      # full table on the val split (GPU box)
    python scripts/benchmark.py                     # PyTorch only, random clouds (any machine)

For every backend it measures
  * end-to-end latency per frame: points -> pillars -> backbone/head -> decode -> NMS
    (p50/p95/p99, FPS; spec protocol: 50 warm-up runs, 500 timed runs on the GPU),
  * dense latency: backbone + head alone on a BEV pseudo-image (what TensorRT replaces),
  * accuracy: 3D AP (Moderate, R40) on val frames, and the drop vs. PyTorch FP32.
TensorRT engines are built from the ONNX export (with backbone features, so fusion can use
them too) and cached under ``--engine-dir``; INT8 is calibrated on *train* frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_dataset import KITTIDataset, read_split  # noqa: E402
from perceptnet.evaluation.runner import evaluate_model  # noqa: E402
from perceptnet.models.builder import build_lidar  # noqa: E402
from perceptnet.models.perceptnet import PerceptNet  # noqa: E402
from perceptnet.optimization.benchmark import benchmark_latency  # noqa: E402
from perceptnet.utils import seed_everything  # noqa: E402

ALL_BACKENDS = ("torch-cpu", "torch-gpu", "trt-fp32", "trt-fp16", "trt-int8")
E2E_BACKENDS = ("trt-e2e-fp32", "trt-e2e-fp16", "trt-e2e-int8")  # the whole LiDAR stage in one engine (P3.4)


def random_clouds(cfg, n_frames=8, n_points=20000):
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    out = []
    for _ in range(n_frames):
        c = torch.rand(n_points, 4)
        c[:, 0] = c[:, 0] * (x1 - x0) + x0
        c[:, 1] = c[:, 1] * (y1 - y0) + y0
        c[:, 2] = c[:, 2] * (z1 - z0) + z0
        out.append(c)
    return out


def weights_fingerprint(model) -> str:
    """Short hash of a model's weights: engines on disk are reused only for the same weights."""
    h = hashlib.sha1()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def build_trt_engines(model, backends, engine_dir: Path, calib_clouds, rebuild=False, calib_max=128,
                      int8_method: str = "entropy", int8_keep=()):
    """Export ONNX, build the requested engines; returns ``{backend: TRTBackboneHead}``.

    TensorRT >= 11 is strongly typed: FP16 needs a half-precision ONNX and INT8 a
    ModelOpt-quantized (Q/DQ) ONNX. Older TensorRT uses builder flags + a calibrator.
    Files already in ``engine_dir`` are reused only if they were built from the same
    weights and INT8 recipe (``weights.sha1``); otherwise everything is rebuilt.
    """
    from perceptnet.optimization.build_trt import (HIGH_PRECISION_PREFIXES, BEVEntropyCalibrator, build_engine,
                                                   calibration_batches, dense_onnx, strongly_typed)
    from perceptnet.optimization.trt_runtime import TRTBackboneHead

    engine_dir.mkdir(parents=True, exist_ok=True)
    # weights + INT8 recipe: a changed quantization setup rebuilds too
    stamp = engine_dir / "weights.sha1"
    fingerprint = (f"{weights_fingerprint(model)} int8={int8_method}x{calib_max},"
                   f"fp16:{','.join(HIGH_PRECISION_PREFIXES + tuple(int8_keep))}")
    if not rebuild and (not stamp.exists() or stamp.read_text().strip() != fingerprint):
        if any(engine_dir.glob("*.onnx")) or any(engine_dir.glob("*.trt")):
            print(f"{engine_dir} holds engines built from other weights: rebuilding", flush=True)
        rebuild = True
    if rebuild:
        stamp.unlink(missing_ok=True)
        (engine_dir / "int8_calibration.cache").unlink(missing_ok=True)
    typed = strongly_typed()
    runners = {}
    for b in backends:
        if not b.startswith("trt-") or b.startswith("trt-e2e-"):
            continue
        precision = b.split("-")[1]
        engine = engine_dir / f"pointpillars_{precision}.trt"
        if rebuild or not engine.exists():
            calibrator = None
            if precision == "int8" and not typed:
                batches = calibration_batches(model, [c.cuda() for c in calib_clouds])
                calibrator = BEVEntropyCalibrator(batches, str(engine_dir / "int8_calibration.cache"))
            # the dense ONNX files were checked against the weights above (the stamp)
            onnx_in = dense_onnx(model, precision, engine_dir, calib_clouds, calib_max, int8_method,
                                 reuse=not rebuild, int8_keep=int8_keep)
            print(f"building {engine.name} (TensorRT {'strongly' if typed else 'weakly'} typed) ...", flush=True)
            build_engine(str(onnx_in), str(engine), precision, int8_calibrator=calibrator)
        runners[b] = TRTBackboneHead(engine)
    stamp.write_text(fingerprint + "\n")
    return runners


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--lidar-checkpoint", default=None)
    p.add_argument("--data-root", default=None, help="KITTI root; omit for random clouds (latency only)")
    p.add_argument("--backends", nargs="+", default=None, choices=ALL_BACKENDS + E2E_BACKENDS,
                   help="default: all, the end-to-end ones when the plugin library is built (make plugins)")
    p.add_argument("--latency-frames", type=int, default=50, help="val frames cycled through for latency")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--runs", type=int, default=500)
    p.add_argument("--cpu-runs", type=int, default=20, help="timed runs for the (slow) CPU backend")
    p.add_argument("--eval-frames", type=int, default=0, help="val frames for AP (0 = whole split, -1 = skip)")
    p.add_argument("--calib-frames", type=int, default=200, help="train frames loaded for INT8 calibration")
    p.add_argument("--int8-calib-max", type=int, default=128,
                   help="BEV pseudo-images (of --calib-frames) the INT8 quantizer calibrates on")
    p.add_argument("--int8-calib", default="entropy", choices=["max", "entropy"],
                   help="ModelOpt INT8 calibration: entropy (KL) ranges that clip outliers, or per-tensor max "
                        "(ADR-004: on the full val split max lost 2-3 Car AP, entropy 0.65)")
    p.add_argument("--int8-keep-fp16", nargs="*", default=[], metavar="PREFIX",
                   help="ONNX node-name prefixes kept in FP16 in INT8 engines, besides the head's output "
                        "convolutions (mixed precision, e.g. /backbone/block1/ /backbone/up1/)")
    p.add_argument("--engine-dir", default=str(REPO / "outputs" / "trt"))
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--pipeline", action="store_true",
                   help="also time the full pipeline per stage (camera, LiDAR, fusion, tracking)")
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--fusion-checkpoint", default=None, help="for --pipeline (untrained head if omitted)")
    p.add_argument("--camera-weights", default=None, help="for --pipeline (default: the head's own)")
    p.add_argument("--out", default=None, help="default: outputs/benchmark/benchmark.json "
                                               "(--node: outputs/benchmark/node_<drive>_<modality>.json)")
    node = p.add_argument_group("--node: the ROS node's per-scan work, offline on a KITTI tracking drive (no ROS)")
    node.add_argument("--node", action="store_true")
    node.add_argument("--tracking-root", default=str(REPO / "data" / "kitti_tracking"))
    node.add_argument("--seq", default="0015", help="tracking drive (the ROS replay's is 0015)")
    node.add_argument("--modality", choices=["fusion", "lidar_only"], default=None,
                      help="default: fusion with --fusion-checkpoint, else lidar_only")
    node.add_argument("--lidar-engine", default=None, help="TensorRT engine for the LiDAR network, as the node's")
    node.add_argument("--camera-engine", default=None, help="TensorRT engine for the camera network")
    node.add_argument("--passes", type=int, default=3, help="passes over the drive (blocks; stalls are flagged)")
    node.add_argument("--max-frames", type=int, default=0)
    node.add_argument("--node-warmup", type=int, default=20, help="first scans left out of the timing")
    node.add_argument("--no-debug-image", action="store_true", help="skip drawing the debug image")
    node.add_argument("--profile", action="store_true", help="also time the model's own stages (host + GPU)")
    node.add_argument("--cpu-fov-crop", action="store_true",
                      help="crop scans to the camera view on the CPU (NumPy), not the GPU")
    node.add_argument("--no-camera-overlap", action="store_true",
                      help="run the camera on the default stream after the LiDAR stage (the old order)")
    node.add_argument("--tracking-profile", default="tuned",
                      help="per-class tracker settings, as the node's (configs/tracking.yaml; '' = the spec's)")
    node.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    node.add_argument("--tracker-backend", choices=["reference", "batched"], default=None,
                      help="the trackers' implementation (the same tracks; default: the tracker's default)")
    node.add_argument("--threads-as-is", action="store_true",
                      help="keep the default thread pools (the node caps BLAS at one thread; this measures without)")
    args = p.parse_args(argv)
    if args.node:
        return node_mode(args)
    args.out = args.out or str(REPO / "outputs" / "benchmark" / "benchmark.json")

    seed_everything(0)
    lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
    classes = tuple(lcfg["dataset"]["classes"])
    cuda = torch.cuda.is_available()
    from perceptnet.optimization.plugins import library_path
    default = ALL_BACKENDS + (E2E_BACKENDS[1:] if library_path().is_file() else ())
    backends = list(args.backends or (default if cuda else ("torch-cpu",)))
    from perceptnet.optimization.build_trt import tensorrt_available
    if not (cuda and tensorrt_available()):
        dropped = [b for b in backends if b.startswith("trt-")]
        backends = [b for b in backends if not b.startswith("trt-")]
        if dropped:
            print(f"[warn] TensorRT/CUDA unavailable: skipping {dropped}")
    if not cuda:
        backends = [b for b in backends if b != "torch-gpu"]

    device = torch.device("cuda" if cuda else "cpu")
    model = build_lidar(lcfg, args.lidar_checkpoint, device)
    post = lcfg.get("postprocess", {})
    if args.data_root:
        fov = lcfg["dataset"].get("fov_only", True)
        val_ids = read_split(lcfg["dataset"]["val_split"])
        lat_ds = KITTIDataset(args.data_root, "training", classes=classes, fov_only=fov, load_image=False,
                              frame_ids=val_ids[: args.latency_frames])
        clouds = [lat_ds[i]["points"] for i in range(len(lat_ds))]
        calib_ds = KITTIDataset(args.data_root, "training", classes=classes, fov_only=fov, load_image=False,
                                frame_ids=read_split(lcfg["dataset"]["train_split"])[:: max(1, 3712 // args.calib_frames)][: args.calib_frames])
        calib_clouds = [calib_ds[i]["points"] for i in range(len(calib_ds))]
        eval_ds = None
        if args.eval_frames >= 0:
            ids = val_ids if args.eval_frames == 0 else \
                [val_ids[i] for i in np.linspace(0, len(val_ids) - 1, args.eval_frames).round().astype(int)]
            eval_ds = KITTIDataset(args.data_root, "training", classes=classes, fov_only=fov, load_image=False,
                                   frame_ids=ids)
    else:
        clouds = calib_clouds = random_clouds(model.cfg)
        eval_ds = None
        if args.lidar_checkpoint is None:
            print("[info] random weights + random clouds: latency only")

    trt_runners = build_trt_engines(model, backends, Path(args.engine_dir), calib_clouds, args.rebuild,
                                    calib_max=args.int8_calib_max, int8_method=args.int8_calib,
                                    int8_keep=args.int8_keep_fp16) \
        if any(b.startswith("trt-") for b in backends) else {}
    e2e_runners = {}
    for b in backends:
        if b.startswith("trt-e2e-"):
            from perceptnet.optimization.e2e_engine import build_e2e_engine
            from perceptnet.optimization.trt_runtime import TRTLidarE2E

            engine = build_e2e_engine(model, post, b.split("-")[2], args.engine_dir, calib_clouds,
                                      calib_max=args.int8_calib_max, int8_method=args.int8_calib, rebuild=args.rebuild,
                                      int8_keep=args.int8_keep_fp16)
            e2e_runners[b] = TRTLidarE2E(engine)

    results = {}
    for b in backends:
        on_cpu = b == "torch-cpu"
        m = build_lidar(lcfg, args.lidar_checkpoint, "cpu") if on_cpu else model
        m.dense_backend = trt_runners.get(b)
        net = PerceptNet.from_config(m, post)
        net.use_lidar_engine(e2e_runners.get(b))
        dev = torch.device("cpu") if on_cpu else device
        frames = [c.to(dev) for c in clouds]
        bev = m.pseudo_image([frames[0]]).detach()
        state = {"i": 0}

        def e2e():
            net.predict(frames[state["i"] % len(frames)], modality="lidar_only")
            state["i"] += 1

        warm, runs = (3, args.cpu_runs) if on_cpu else (args.warmup, args.runs)
        with torch.no_grad():
            e2e_stats = benchmark_latency(e2e, warm, runs, label=b)
            # an end-to-end engine has no separate backbone + head to time
            dense_stats = None if b in e2e_runners else benchmark_latency(lambda: m.dense(bev), warm, runs, label=b)
        row = {"end_to_end": e2e_stats, "dense": dense_stats}
        dense_text = f"dense p50 {dense_stats['p50_ms']:7.2f} ms" if dense_stats else "one engine, points to boxes"
        print(f"{b:12s} end-to-end p50 {e2e_stats['p50_ms']:7.2f} ms  p99 {e2e_stats['p99_ms']:7.2f} ms  "
              f"{e2e_stats['fps']:6.1f} FPS | {dense_text}", flush=True)
        if eval_ds is not None and not on_cpu:
            res, _ = evaluate_model(lambda s: net.predict(s["points"].to(dev), modality="lidar_only"), eval_ds,
                                    classes, metrics=("3d", "bev"), log_every=0,
                                    num_workers=4 if len(eval_ds) >= 100 else 0,
                                    interpolation="exact" if len(eval_ds) < 100 else "official")
            row["ap3d_moderate_R40"] = {c: res["3d"][c]["moderate"]["R40"] for c in classes}
            row["map3d_moderate_R40"] = float(np.mean(list(row["ap3d_moderate_R40"].values())))
            row["apbev_moderate_R40"] = {c: res["bev"][c]["moderate"]["R40"] for c in classes}
            print(f"{'':12s} 3D AP (Mod, R40): {row['ap3d_moderate_R40']}  mAP {row['map3d_moderate_R40']:.2f} | "
                  f"BEV AP {row['apbev_moderate_R40']}", flush=True)
        results[b] = row
        m.dense_backend = None
        net.use_lidar_engine(None)

    print("\n" + format_table(results, classes))
    pipeline = None
    if args.pipeline and cuda and args.data_root:
        from perceptnet.models.builder import build_perceptnet

        fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
        pnet = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint, use_camera=True,
                                camera_weights=args.camera_weights, device=device)
        fastest = deployable_backend(results)

        def deploy_lidar(on: bool):
            pnet.lidar.dense_backend = trt_runners.get(fastest) if on else None
            pnet.use_lidar_engine(e2e_runners.get(fastest) if on else None)

        deploy_lidar(True)
        img_ds = KITTIDataset(args.data_root, "training", classes=classes, fov_only=lcfg["dataset"].get("fov_only", True),
                              load_image=True, frame_ids=read_split(lcfg["dataset"]["val_split"])[: args.latency_frames])
        samples = [img_ds[i] for i in range(len(img_ds))]
        # the images as the ROS node passes them: the decoded bytes, pinned (the exact inverse of
        # the dataset's float conversion); the float tensors are timed too, for comparison
        frames = [(s["points"].to(device), s["image"].mul(255).round().to(torch.uint8).permute(1, 2, 0)
                   .contiguous().pin_memory(), s["calib"], s["image_shape"]) for s in samples]
        frames_float = [(s["points"].to(device), s["image"], s["calib"], s["image_shape"]) for s in samples]
        stats_torch_camera = pipeline_latency(pnet, frames, classes)
        camera_backend, stats, stats_float = "PyTorch FP32", stats_torch_camera, None
        if tensorrt_available():
            pnet.camera.use_tensorrt(build_camera_engine(pnet.camera, Path(args.engine_dir)))
            camera_backend, stats = "TensorRT FP16", pipeline_latency(pnet, frames, classes)
            stats_float = pipeline_latency(pnet, frames_float, classes)
        pipeline = {"lidar_backend": fastest, "lidar_backend_rule": DEPLOY_RULE,
                    "camera_backend": camera_backend, "stages": stats, "image_input": "uint8 HWC, pinned",
                    "stages_float_image": stats_float,
                    "stages_pytorch_camera": stats_torch_camera,
                    "fusion_checkpoint": args.fusion_checkpoint, "budget_ms": SPEC_BUDGET_MS}
        print("\n" + format_pipeline_table(stats, fastest, camera_backend))
        if stats_float is not None:
            print(f"camera stage from float images: p50 {stats_float['camera']['p50_ms']:.2f} ms "
                  f"(from pinned bytes: {stats['camera']['p50_ms']:.2f} ms)", flush=True)
        deploy_lidar(False)
        # accuracy of what is deployed: fusion AP with both engines (the LiDAR one feeds the
        # fusion head its BEV features too), with the camera engine alone, and in PyTorch
        if pnet.camera.trt is not None and args.eval_frames >= 0:
            val_ids = read_split(lcfg["dataset"]["val_split"])
            n = args.eval_frames or len(val_ids)
            ids = [val_ids[i] for i in np.linspace(0, len(val_ids) - 1, n).round().astype(int)]
            fds = KITTIDataset(args.data_root, "training", classes=classes,
                               fov_only=lcfg["dataset"].get("fov_only", True), load_image=True, frame_ids=ids)

            def fusion_ap():
                res, _ = evaluate_model(lambda s: pnet.predict(s["points"].to(device), s["image"], s["calib"],
                                                               modality="fusion", image_shape=s["image_shape"]),
                                        fds, classes, metrics=("3d",), log_every=0, num_workers=4 if len(fds) >= 100 else 0,
                                        interpolation="exact" if len(fds) < 100 else "official")
                return {c: res["3d"][c]["moderate"]["R40"] for c in classes}

            trt_cam = pnet.camera.trt
            ap_trt = fusion_ap()
            ap_deployed = ap_trt
            ap_unpadded = None
            if fastest in trt_runners or fastest in e2e_runners:
                deploy_lidar(True)
                ap_deployed = fusion_ap()
                if pnet._fusion_stage_ready():         # the same, through the unpadded second stage
                    pnet.use_fusion_stage = False
                    ap_unpadded = fusion_ap()
                    pnet.use_fusion_stage = True
                deploy_lidar(False)
            pnet.camera.trt = None
            ap_torch = fusion_ap()
            pnet.camera.trt = trt_cam
            pipeline["fusion_ap3d_moderate_R40"] = {"pytorch_camera": ap_torch, "tensorrt_camera": ap_trt,
                                                    "deployed": ap_deployed, "frames": len(fds),
                                                    "deployed_unpadded_second_stage": ap_unpadded}
            print(f"fusion 3D AP (Mod, R40) on {len(fds)} frames: PyTorch camera {ap_torch} | "
                  f"TensorRT FP16 camera {ap_trt} | deployed ({fastest} LiDAR + FP16 camera) {ap_deployed}"
                  + (f" | the same, unpadded second stage {ap_unpadded}" if ap_unpadded is not None else ""),
                  flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"gpu": torch.cuda.get_device_name(0) if cuda else None, "torch": torch.__version__,
            "frames_latency": len(clouds), "eval_frames": len(eval_ds) if eval_ds is not None else 0,
            "eval_split": lcfg["dataset"]["val_split"], "int8_calibration": args.int8_calib,
            "int8_keep_fp16": args.int8_keep_fp16}
    try:
        import tensorrt as trt
        meta["tensorrt"] = trt.__version__
    except ImportError:
        pass
    out.write_text(json.dumps({"meta": meta, "results": results, "pipeline": pipeline}, indent=2))
    print(f"wrote {out}")


SPEC_BUDGET_MS = {"camera": 5.0, "lidar": 15.0, "fusion+tracking": 5.0, "end_to_end": 25.0}


def node_mode(args) -> dict:
    """``--node``: perceptnet/optimization/node_benchmark.py on one tracking drive."""
    from perceptnet import profiling
    from perceptnet.data.kitti_tracking import KittiTrackingSequence
    from perceptnet.models.builder import build_perceptnet
    from perceptnet.optimization.node_benchmark import describe_model_stages, format_node_table, run_node_benchmark
    from perceptnet.utils import get_device

    if args.profile:
        profiling.enable(True)
    if not args.threads_as_is:                 # as the node does (perceptnet/ros2/perceptnet_node.py)
        from perceptnet.utils import limit_cpu_threads

        limit_cpu_threads()
    lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
    modality = args.modality or ("fusion" if args.fusion_checkpoint else "lidar_only")
    fusion = modality == "fusion"
    fcfg = yaml.safe_load(Path(args.fusion_config).read_text()) if fusion else None
    device = get_device()
    model = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint if fusion else None,
                             use_camera=fusion, camera_weights=args.camera_weights, device=device)
    model.overlap_camera = not args.no_camera_overlap
    engines = []
    if args.lidar_engine:
        from perceptnet.optimization.trt_runtime import attach_lidar_engine

        kind = attach_lidar_engine(model, args.lidar_engine)
        print(f"LiDAR engine ({'points to detections' if kind == 'e2e' else 'backbone + head'}): {args.lidar_engine}")
        engines.append(args.lidar_engine)
    if args.camera_engine and model.camera is not None:
        model.camera.use_tensorrt(args.camera_engine)
        engines.append(args.camera_engine)
    seq = KittiTrackingSequence(args.tracking_root, args.seq, fov_only=False)
    from perceptnet.ros2.pipeline import CLASS_NAMES, make_publisher
    from perceptnet.tracking.tracker import load_tracking_profile

    tracker_configs = (load_tracking_profile(args.tracking_config, args.tracking_profile, CLASS_NAMES)
                       if args.tracking_profile else None)
    publisher_factory = ((lambda: make_publisher(args.tracking_config, args.tracking_profile, tracker_configs))
                         if args.tracking_profile else None)
    result = run_node_benchmark(model, seq, modality, passes=args.passes, warmup=args.node_warmup,
                                draw_debug=not args.no_debug_image, max_frames=args.max_frames, engines=engines,
                                gpu_fov_crop=not args.cpu_fov_crop, tracker_backend=args.tracker_backend,
                                tracker_configs=tracker_configs, publisher_factory=publisher_factory)
    result.update({"tracking_profile": args.tracking_profile or "spec","lidar_checkpoint": args.lidar_checkpoint and Path(args.lidar_checkpoint).name,
                   "fusion_checkpoint": args.fusion_checkpoint and Path(args.fusion_checkpoint).name,
                   "lidar_engine": args.lidar_engine and Path(args.lidar_engine).name,
                   "camera_engine": args.camera_engine and Path(args.camera_engine).name})
    result["camera_overlap"] = model.overlap_camera
    result["gpu_fov_crop"] = not args.cpu_fov_crop
    print(format_node_table(result))
    print(f"tracks digest {result['tracks_sha256'][:16]} (camera overlap {'on' if model.overlap_camera else 'off'})")
    detail = describe_model_stages(result)
    if detail:
        print("\n" + detail)
    out = Path(args.out or REPO / "outputs" / "benchmark" / f"node_{seq.seq}_{modality}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out}")
    return result


def build_camera_engine(camera, engine_dir: Path, half: bool = True, image_hw=(384, 1248)) -> Path:
    """TensorRT engine of the YOLO backbone + neck (P3), cached per camera weights."""
    from perceptnet.optimization.build_trt import build_engine
    from perceptnet.optimization.export_onnx import export_camera_neck

    engine_dir.mkdir(parents=True, exist_ok=True)
    tag = "fp16" if half else "fp32"
    engine, stamp = engine_dir / f"yolo_neck_{tag}.trt", engine_dir / f"yolo_neck_{tag}.sha1"
    fingerprint = f"{weights_fingerprint(camera.yolo.model)} {image_hw}"
    if not (engine.exists() and stamp.exists() and stamp.read_text().strip() == fingerprint):
        onnx_path = engine_dir / f"yolo_neck_{tag}.onnx"
        print(f"building {engine.name} (YOLO backbone + neck, {tag}) ...", flush=True)
        export_camera_neck(camera, str(onnx_path), image_hw=image_hw, half=half)
        build_engine(str(onnx_path), str(engine), tag)
        stamp.write_text(fingerprint + "\n")
    return engine


MAX_AP_DROP = 1.0            # ADR-004: a lower precision ships only if no class's Moderate 3D AP drops a point
MIN_SPEEDUP = 0.10           # ... and only if it is at least this much faster end to end
PRECISION = ("torch-gpu", "trt-fp32", "trt-e2e-fp32", "trt-fp16", "trt-e2e-fp16", "trt-int8",
             "trt-e2e-int8")                                                           # most precise first
DEPLOY_RULE = (f"most precise GPU backend whose Moderate 3D AP is within {MAX_AP_DROP} of PyTorch FP32 on every "
               f"class; a less precise one within that limit replaces it only when at least {MIN_SPEEDUP:.0%} faster "
               f"end to end")


def deployable_backend(results: dict, max_drop: float = MAX_AP_DROP, min_speedup: float = MIN_SPEEDUP) -> str:
    """The LiDAR backend the pipeline would ship (ADR-004). Among the GPU backends whose Moderate
    3D AP stays within ``max_drop`` points of PyTorch FP32 on every class (all of them when AP was
    not measured), start from the most precise and step down a precision only when that is at least
    ``min_speedup`` faster end to end than the current choice. Until 2026-12-06 only Car was bounded;
    with pre- and post-processing in one engine INT8 became 20% faster than FP16 at the cost of 1.5
    AP on pedestrians and cyclists, and the project chose to bound every class."""
    gpu = [b for b in results if b != "torch-cpu"]
    base = results.get("torch-gpu", {}).get("ap3d_moderate_R40")
    if base:
        ok = [b for b in gpu if "ap3d_moderate_R40" in results[b]
              and all(base[c] - results[b]["ap3d_moderate_R40"][c] < max_drop for c in base)]
        gpu = ok or gpu
    p50 = {b: results[b]["end_to_end"]["p50_ms"] for b in gpu}
    order = sorted(gpu, key=lambda b: PRECISION.index(b) if b in PRECISION else len(PRECISION))
    pick = order[0]
    for b in order[1:]:
        if p50[b] < p50[pick] * (1.0 - min_speedup):
            pick = b
    return pick


def pipeline_latency(net, frames, classes, warmup=20, runs=300, score_threshold=0.3) -> dict:
    """Per-stage latency of the full pipeline on real frames (spec Module 6 budget), through the
    model's own stage methods, as :meth:`PerceptNet.predict` runs them.

    ``frames``: ``(points on GPU, image, calib, image_shape)``, the image either the decoded
    ``(H, W, 3)`` bytes (pinned, as the ROS node passes them) or a ``(3, H, W)`` float CPU tensor. Stages
    run one after another, each fenced with a CUDA sync: camera (image upload + YOLO
    FPN), LiDAR (the end-to-end engine, or pillars -> dense part -> decode -> NMS), fusion (ROI
    projection, ROIAlign, head and re-scoring on the GPU; with the end-to-end engine, the
    fixed-size stage replayed from its CUDA graph and the detection count read, then the tracker's
    input: with a ``tracker_input``, the head's plain re-scoring decoded too), tracking (one packed
    copy to the host, then the per-class AB3DMOT update). The warm-up covers every frame
    once, so one-time work (a CUDA graph per image size) is never timed.
    """
    import itertools
    import time

    from perceptnet.models.fusion_stage import count, engine_proposals, take_detections
    from perceptnet.tracking.tracker import Tracker

    ids = itertools.count()
    trackers = [Tracker(iou_threshold=0.1, max_age=3, id_source=ids) for _ in classes]
    times = {k: [] for k in ("camera", "lidar", "fusion", "tracking", "end_to_end")}
    fixed = net._fusion_stage_ready()
    warmup = max(warmup, len(frames))

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    with torch.no_grad():
        for i in range(warmup + runs):
            pts, img, calib, shape = frames[i % len(frames)]
            t0 = sync()
            fmap = net._camera_map(net.camera_features(img))
            t1 = sync()
            if fixed:
                raw = net.lidar_engine(pts)
            else:
                props = net.propose(pts)
            t2 = sync()
            if fixed:
                padded = net._get_fusion_stage()(raw, fmap, calib, shape)
                n = count(padded)
                out = {**take_detections(padded, n), "proposals": engine_proposals(raw, n)}
            else:
                feats, valid = net.image_features(img, calib, props["boxes"], shape,
                                                  camera={"fmap": fmap, "stream": None})
                fused = net.refine(props, feats, valid)
                out = {**net.decode_refined(props, fused, camera_used=True), **fused, "proposals": props}
            det = net.tracker_detections({**out, "camera_used": True})   # the head's tracker input (A4b)
            t3 = sync()
            packed = torch.cat([det["boxes"].float(), det["scores"].float()[:, None],
                                det["labels"][:, None].float()], 1).cpu().numpy()
            keep = packed[:, 7] >= score_threshold
            boxes, scores, labels = packed[keep, :7], packed[keep, 7], packed[keep, 8].astype(np.int64)
            for k, tr in enumerate(trackers):
                m = labels == k
                tr.update(boxes[m], scores[m], labels[m])
            t4 = time.perf_counter()
            if i >= warmup:
                for k, dt in zip(times, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                    times[k].append(dt * 1000.0)
    stats = {}
    for k, v in times.items():
        v = np.asarray(v)
        stats[k] = {"p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95)),
                    "p99_ms": float(np.percentile(v, 99)), "mean_ms": float(v.mean())}
    stats["end_to_end"]["fps"] = 1000.0 / stats["end_to_end"]["mean_ms"]
    return stats


def format_pipeline_table(stats: dict, lidar_backend: str, camera_backend: str = "PyTorch FP32") -> str:
    rows = [(f"Camera branch (YOLO v8m FPN, {camera_backend})", "camera", "< 5"),
            (f"LiDAR branch ({lidar_backend})", "lidar", "< 15"),
            ("Fusion head (ROI + MLP + re-scoring)", "fusion", "< 5 with tracking"),
            ("Tracking (AB3DMOT, per class)", "tracking", "(in the fusion budget)"),
            ("**End-to-end (sequential)**", "end_to_end", "< 25")]
    lines = ["| Stage | p50 (ms) | p95 (ms) | p99 (ms) | spec budget (ms) |", "|---|---|---|---|---|"]
    for label, k, budget in rows:
        r = stats[k]
        lines.append(f"| {label} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {budget} |")
    fps = stats["end_to_end"]["fps"]
    lines.append(f"| FPS (end-to-end, mean) | {fps:.1f} | | | > 40 |")
    return "\n".join(lines)


def format_table(results: dict, classes) -> str:
    names = list(results)
    base = results.get("torch-gpu", {}).get("map3d_moderate_R40")
    base_car = results.get("torch-gpu", {}).get("ap3d_moderate_R40", {}).get("Car")

    def cell(b, fn):
        try:
            return fn(results[b])
        except (KeyError, TypeError):
            return "—"

    rows = [
        ("Latency p50 (ms)", lambda r: f"{r['end_to_end']['p50_ms']:.1f}"),
        ("Latency p95 (ms)", lambda r: f"{r['end_to_end']['p95_ms']:.1f}"),
        ("Latency p99 (ms)", lambda r: f"{r['end_to_end']['p99_ms']:.1f}"),
        ("FPS", lambda r: f"{r['end_to_end']['fps']:.1f}"),
        ("Backbone+head p50 (ms)", lambda r: f"{r['dense']['p50_ms']:.2f}"),
        ("3D AP Car Mod. (R40)", lambda r: f"{r['ap3d_moderate_R40']['Car']:.2f}"),
        ("3D mAP Mod. (R40)", lambda r: f"{r['map3d_moderate_R40']:.2f}"),
        ("BEV mAP Mod. (R40)", lambda r: f"{np.mean(list(r['apbev_moderate_R40'].values())):.2f}"),
        ("Car AP drop vs FP32", lambda r: f"{r['ap3d_moderate_R40']['Car'] - base_car:+.2f}" if base_car is not None else "—"),
        ("mAP drop vs FP32", lambda r: f"{r['map3d_moderate_R40'] - base:+.2f}" if base is not None else "—"),
    ]
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(cell(b, fn) for b in names) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
