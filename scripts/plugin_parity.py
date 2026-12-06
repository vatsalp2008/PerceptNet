#!/usr/bin/env python
"""Parity of the TensorRT plugins with their PyTorch specification (plan P3, ADR-010).

    python scripts/plugin_parity.py pillarize [--tracking-root /path/to/kitti_tracking --seq 0015]
    python scripts/plugin_parity.py pfn_scatter --checkpoint checkpoints/pointpillars/pointpillars.pth [...]

For each case, the plugin runs inside a TensorRT engine and every output is compared exactly
with perceptnet/optimization/plugin_reference.py. Cases are synthetic clouds (clustered, so the
pillar cap binds with ties at the cut), an empty cloud, one entirely out of range, and real KITTI
scans at the spec's settings. Exits 1 on any mismatch; prints the plugin's time per call.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

N_MAX = 1 << 18          # point capacity of the engine (a KITTI scan has ~120k)


def pillarize_engine(trt, logger, cfg, n_max):
    from perceptnet.optimization.plugins import plugin_layer

    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pts = network.add_input("points", trt.float32, (n_max, 4))
    n = network.add_input("n_points", trt.int32, (1,))
    nx, ny = cfg.grid_size
    layer = plugin_layer(network, "Pillarize", [pts, n], pc_range=list(cfg.pc_range), voxel_size=list(cfg.voxel_size[:2]),
                         nx=int(nx), ny=int(ny), max_points=int(cfg.max_points_per_pillar),
                         max_pillars=int(cfg.max_pillars))
    for i, name in enumerate(("order", "coords", "start", "count", "n_pillars")):
        t = layer.get_output(i)
        t.name = name
        network.mark_output(t)
    blob = builder.build_serialized_network(network, builder.create_builder_config())
    if blob is None:
        raise RuntimeError("engine build failed")
    return trt.Runtime(logger).deserialize_cuda_engine(bytes(blob))


def run_pillarize(engine, points_np, n_max):
    import torch

    ctx = engine.create_execution_context()
    pts = torch.zeros((n_max, 4), dtype=torch.float32, device="cuda")
    pts[: len(points_np)] = torch.from_numpy(points_np).cuda()
    n = torch.tensor([len(points_np)], dtype=torch.int32, device="cuda")
    outs = {name: torch.empty(tuple(engine.get_tensor_shape(name)), dtype=torch.int32, device="cuda")
            for name in ("order", "coords", "start", "count", "n_pillars")}
    ctx.set_tensor_address("points", pts.data_ptr())
    ctx.set_tensor_address("n_points", n.data_ptr())
    for name, t in outs.items():
        ctx.set_tensor_address(name, t.data_ptr())
    stream = torch.cuda.Stream()
    ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return pts, outs, ctx, stream


def scatter_engine(trt, logger, cfg, n_max, folded):
    """Pillarize -> PillarFeatureScatter, the folded weights as constants: points -> BEV canvas."""
    import numpy as np

    from perceptnet.optimization.plugins import plugin_layer

    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pts = network.add_input("points", trt.float32, (n_max, 4))
    n = network.add_input("n_points", trt.int32, (1,))
    nx, ny = cfg.grid_size
    pil = plugin_layer(network, "Pillarize", [pts, n], pc_range=list(cfg.pc_range), voxel_size=list(cfg.voxel_size[:2]),
                       nx=int(nx), ny=int(ny), max_points=int(cfg.max_points_per_pillar), max_pillars=int(cfg.max_pillars))
    w = np.ascontiguousarray(folded["weight"].detach().cpu().numpy().astype(np.float32))
    b = np.ascontiguousarray(folded["bias"].detach().cpu().numpy().astype(np.float32))
    wt = network.add_constant(tuple(w.shape), trt.Weights(w)).get_output(0)
    bt = network.add_constant(tuple(b.shape), trt.Weights(b)).get_output(0)
    sc = plugin_layer(network, "PillarFeatureScatter", [pts] + [pil.get_output(i) for i in range(5)] + [wt, bt],
                      pc_range=list(cfg.pc_range), voxel_size=list(cfg.voxel_size), nx=int(nx), ny=int(ny),
                      max_points=int(cfg.max_points_per_pillar), center_z=int(cfg.pfn_center_z),
                      mask_after_relu=int(cfg.pfn_mask_after_relu))
    canvas = sc.get_output(0)
    canvas.name = "canvas"
    network.mark_output(canvas)
    config = builder.create_builder_config()
    config.max_aux_streams = 0          # one stream: deterministic order, capturable in a CUDA graph
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    return trt.Runtime(logger).deserialize_cuda_engine(bytes(blob)), (w, b)


def check_scatter(engine, model, folded, cfg, points_np, n_max, label):
    """Canvas of the plugins vs the folded specification (tight) and the reference model (loose)."""
    import torch

    from perceptnet.optimization.plugin_reference import pfn_scatter, pillarize

    ctx = engine.create_execution_context()
    pts = torch.zeros((n_max, 4), dtype=torch.float32, device="cuda")
    pts[: len(points_np)] = torch.from_numpy(points_np).cuda()
    n = torch.tensor([len(points_np)], dtype=torch.int32, device="cuda")
    canvas = torch.empty(tuple(engine.get_tensor_shape("canvas")), dtype=torch.float32, device="cuda")
    for name, t in (("points", pts), ("n_points", n), ("canvas", canvas)):
        ctx.set_tensor_address(name, t.data_ptr())
    stream = torch.cuda.Stream()
    ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    with torch.no_grad():
        spec = pfn_scatter(pts, pillarize(pts, len(points_np), cfg), folded, cfg, cfg.pfn_mask_after_relu)
        ref = model.pseudo_image([pts[: len(points_np)]])[0]
    d_spec = (canvas[0] - spec).abs().max().item()
    d_ref = (canvas[0] - ref).abs().max().item()
    ok = d_spec <= 1e-4 and d_ref <= 1e-3
    print(f"{label:38s} {len(points_np):7d} points: max |canvas - spec| {d_spec:.2e}, |canvas - model| {d_ref:.2e} "
          f"-> {'ok' if ok else 'MISMATCH'}")
    return ok, ctx, stream, (pts, n, canvas)          # the buffers must outlive any capture of ctx


def check_pillarize(engine, cfg, points_np, n_max, label, quiet=False) -> bool:
    import torch

    from perceptnet.optimization.plugin_reference import pillarize

    pts, got, _, _ = run_pillarize(engine, points_np, n_max)
    want = pillarize(pts, len(points_np), cfg)
    m = want["n_pillars"]
    checks = {"n_pillars": int(got["n_pillars"][0]) == m,
              "order": torch.equal(got["order"].long(), want["order"]),
              "coords": torch.equal(got["coords"].long(), want["coords"]),
              "start": torch.equal(got["start"][:m].long(), want["start"][:m]),
              "count": torch.equal(got["count"].long(), want["count"])}
    ok = all(checks.values())
    if not (quiet and ok):
        print(f"{label:38s} {len(points_np):7d} points {m:6d} pillars: "
              f"{'ok' if ok else 'MISMATCH ' + ', '.join(k for k, v in checks.items() if not v)}")
    return ok


def main(argv=None) -> int:
    import numpy as np
    import tensorrt as trt
    import torch
    import yaml

    from perceptnet.models.lidar_branch import PointPillarsConfig
    from perceptnet.optimization.plugins import load_plugins
    from perceptnet.training import build_pointpillars_config

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("plugin", choices=["pillarize", "pfn_scatter"])
    p.add_argument("--checkpoint", default=str(REPO / "checkpoints" / "pointpillars" / "pointpillars.pth"),
                   help="pfn_scatter: weights whose pillar feature net is folded into the plugin")
    p.add_argument("--tracking-root", default=None, help="KITTI tracking root for real scans")
    p.add_argument("--seq", default="0015")
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--kitti-root", default=None,
                   help="pillarize: also check every frame of --split of the KITTI object set (an equality check)")
    p.add_argument("--split", default="val")
    args = p.parse_args(argv)
    load_plugins()
    logger = trt.Logger(trt.Logger.WARNING)
    spec = build_pointpillars_config(yaml.safe_load((REPO / "configs" / "kitti_pointpillars.yaml").read_text())["model"])
    small = PointPillarsConfig(pc_range=(0.0, -6.4, -3.0, 12.8, 6.4, 1.0), voxel_size=(0.16, 0.16, 4.0),
                               max_points_per_pillar=8, max_pillars=60)
    rng = np.random.default_rng(0)
    ok = True
    if args.plugin == "pfn_scatter":
        from perceptnet.data.kitti_tracking import KittiTrackingSequence
        from perceptnet.models.builder import build_lidar
        from perceptnet.optimization.plugin_reference import fold_pfn

        lcfg = yaml.safe_load((REPO / "configs" / "kitti_pointpillars.yaml").read_text())
        model = build_lidar(lcfg, args.checkpoint, "cuda")
        folded = fold_pfn(model.pfn)
        engine, _ = scatter_engine(trt, logger, spec, N_MAX, folded)
        seq = KittiTrackingSequence(args.tracking_root, args.seq, fov_only=True)
        frames = [f for f in seq.frames if seq.has_points(f)][: args.frames]
        for f in frames:
            good, ctx, stream, buffers = check_scatter(engine, model, folded, spec, seq.points(f), N_MAX,
                                                       f"KITTI {args.seq}/{f:06d}, camera view")
            ok &= good
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ctx.execute_async_v3(stream.cuda_stream)
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(200):
            graph.replay()
        torch.cuda.synchronize()
        print(f"Pillarize + PillarFeatureScatter: {1e3 * (time.perf_counter() - t) / 200:.3f} ms per scan (CUDA graph)")
        print("parity: PASS" if ok else "parity: FAIL")
        return 0 if ok else 1

    def clustered(n, centers=40):
        c = rng.uniform([0.0, -6.4], [12.8, 6.4], (centers, 2))
        xy = c[rng.integers(0, centers, n)] + rng.normal(0, 0.12, (n, 2))
        return np.c_[xy, rng.uniform(-3.2, 1.3, n), rng.random(n)].astype(np.float32)

    for cfg, name in ((small, "small grid, 60-pillar cap"),):
        engine = pillarize_engine(trt, logger, cfg, 8192)
        for n in (0, 1, 500, 3000, 8192):
            ok &= check_pillarize(engine, cfg, clustered(n), 8192, f"{name}, clustered")
        ok &= check_pillarize(engine, cfg, np.full((100, 4), 50.0, np.float32), 8192, f"{name}, all out of range")
    engine = pillarize_engine(trt, logger, spec, N_MAX)
    if args.kitti_root:
        from perceptnet.data.kitti_dataset import KITTIDataset, read_split

        data = KITTIDataset(args.kitti_root, "training", frame_ids=read_split(args.split), load_image=False)
        good = sum(check_pillarize(engine, spec, data.get_points(fid), N_MAX, f"KITTI {args.split} {fid}", quiet=True)
                   for fid in data.frame_ids)
        print(f"KITTI {args.split}: pillars identical on {good} of {len(data.frame_ids)} frames")
        ok &= good == len(data.frame_ids)
    if args.tracking_root:
        from perceptnet.data.kitti_tracking import KittiTrackingSequence

        seq = KittiTrackingSequence(args.tracking_root, args.seq, fov_only=True)
        for f in [f for f in seq.frames if seq.has_points(f)][: args.frames]:
            ok &= check_pillarize(engine, spec, seq.points(f), N_MAX, f"KITTI {args.seq}/{f:06d}, camera view")
        scan = seq.points([f for f in seq.frames if seq.has_points(f)][0])
    else:
        scan = clustered(120000)
    pts, outs, ctx, stream = run_pillarize(engine, scan, N_MAX)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        ctx.execute_async_v3(stream.cuda_stream)
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(200):
        graph.replay()
    torch.cuda.synchronize()
    print(f"Pillarize, {len(scan)} points, capacity {N_MAX}: {1e3 * (time.perf_counter() - t) / 200:.3f} ms per call "
          f"(CUDA graph)")
    print("parity: PASS" if ok else "parity: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
