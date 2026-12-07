#!/usr/bin/env python
"""Parity of the TensorRT plugins with their PyTorch specification (plan P3, ADR-010).

    python scripts/plugin_parity.py pillarize [--tracking-root /path/to/kitti_tracking --seq 0015]
    python scripts/plugin_parity.py pfn_scatter --checkpoint checkpoints/pointpillars/pointpillars.pth [...]
    python scripts/plugin_parity.py postprocess --checkpoint ... [--tracking-root ...] [--kitti-root ... --split val]
    python scripts/plugin_parity.py e2e --checkpoint ... --tracking-root ... [--precisions fp32 fp16]

For each case, the plugin runs inside a TensorRT engine and every output is compared exactly
with perceptnet/optimization/plugin_reference.py. Pillarize cases are synthetic clouds
(clustered, so the pillar cap binds with ties at the cut), an empty cloud, one entirely out of
range, and real KITTI scans at the spec's settings. Postprocess (AnchorTopK -> RotatedNMSGather)
cases are synthetic head maps (ties at the candidate cut, few or no candidates, heavy overlap,
non-finite values) and the trained model's maps on KITTI scans, also compared with the model's
own decode. The end-to-end engine (e2e, plan P3.4) must give bitwise identical outputs on every
run, padded as specified, without a host synchronization; its detections are compared with the
PyTorch model's (its accuracy is judged on AP by scripts/benchmark.py). Exits 1 on any mismatch;
prints the plugins' time per call.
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


CAND_OUTPUTS = ("cand_boxes", "cand_scores", "cand_labels", "cand_anchor", "cand_probs", "cand_n")
KEPT_OUTPUTS = ("keep", "n_keep", "boxes", "scores", "labels", "class_probs", "features")
MAP_INPUTS = ("cls_preds", "box_preds", "dir_preds", "bev_features")


def postprocess_engine(trt, logger, cfg, post, shapes, anchors):
    """AnchorTopK -> RotatedNMSGather on the head's maps and BEV features, the anchors a constant."""
    import numpy as np

    from perceptnet.optimization.plugin_reference import gather_fields
    from perceptnet.optimization.plugins import plugin_layer

    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    inputs = {name: network.add_input(name, trt.float32, tuple(shapes[name])) for name in MAP_INPUTS}
    a = np.ascontiguousarray(anchors.detach().cpu().numpy().astype(np.float32))
    const = network.add_constant(tuple(a.shape), trt.Weights(a)).get_output(0)
    topk = plugin_layer(network, "AnchorTopK", [inputs["cls_preds"], inputs["box_preds"], inputs["dir_preds"], const],
                        num_classes=int(cfg.num_classes), num_anchors=int(cfg.num_anchors_per_loc),
                        k=int(post["nms_pre"]), score_threshold=float(post["score_threshold"]),
                        dir_offset=float(cfg.dir_offset), num_dir_bins=int(cfg.num_dir_bins))
    nms = plugin_layer(network, "RotatedNMSGather", [topk.get_output(i) for i in (0, 1, 2, 4, 5)] + [inputs["bev_features"]],
                       iou_threshold=float(post["nms_iou"]), max_det=int(post["max_detections"]),
                       **gather_fields(cfg.pc_range))
    for layer, names in ((topk, CAND_OUTPUTS), (nms, KEPT_OUTPUTS)):
        for i, name in enumerate(names):
            t = layer.get_output(i)
            t.name = name
            network.mark_output(t)
    config = builder.create_builder_config()
    config.max_aux_streams = 0
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    return trt.Runtime(logger).deserialize_cuda_engine(bytes(blob))


class EngineRunner:
    """Fixed device buffers bound once, so the same context can also be captured in a CUDA graph."""

    def __init__(self, trt, engine):
        import torch

        types = {trt.float32: torch.float32, trt.int32: torch.int32}
        self.ctx = engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.buffers = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            self.buffers[name] = torch.zeros(tuple(engine.get_tensor_shape(name)),
                                             dtype=types[engine.get_tensor_dtype(name)], device="cuda")
            self.ctx.set_tensor_address(name, self.buffers[name].data_ptr())

    def __call__(self, inputs: dict) -> dict:
        import torch

        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for name, value in inputs.items():
                self.buffers[name].copy_(value)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.buffers

    def time_graph(self, replays=200) -> float:
        """Milliseconds per replay of the captured engine."""
        import torch

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(replays):
            graph.replay()
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t) / replays


def check_postprocess(runner, maps, anchors, cfg, post, label, quiet=False) -> dict:
    """The engine's candidates and kept rows vs the specification, and the kept rows vs the model's
    own decode (``decode_detections`` + ``gather_bev_features``, what ``PerceptNet.propose`` does)."""
    import torch

    from perceptnet.geometry.rotated_torch import pairwise_bev_iou
    from perceptnet.models.perceptnet import flatten_head, gather_bev_features
    from perceptnet.models.postprocess import decode_detections
    from perceptnet.optimization.plugin_reference import anchor_topk, rotated_nms_gather

    got = runner(maps)
    cls, box, dirs, _, _ = flatten_head(maps, cfg)
    cand = anchor_topk(cls, box, dirs, anchors, post["score_threshold"], post["nms_pre"], cfg.dir_offset, cfg.num_dir_bins)
    kept = rotated_nms_gather(cand, post["nms_iou"], post["max_detections"], maps["bev_features"], cfg)

    def same(a, b):
        return torch.equal(a.long(), b) if b.dtype == torch.long else torch.equal(a, b)

    n, m = cand["n"], kept["n"]
    cand_bad = [k for k, ok in (("n", int(got["cand_n"][0]) == n), ("anchor", same(got["cand_anchor"], cand["anchor"])),
                                ("labels", same(got["cand_labels"], cand["labels"])),
                                ("scores", same(got["cand_scores"], cand["scores"])),
                                ("boxes", same(got["cand_boxes"], cand["boxes"])),
                                ("class_probs", same(got["cand_probs"], cand["class_probs"]))) if not ok]
    keep_ok = int(got["n_keep"][0]) == m and same(got["keep"], kept["keep"])
    rows_bad = [k for k in ("boxes", "scores", "labels", "class_probs", "features") if not same(got[k], kept[k])]
    det = decode_detections(cls, box, dirs, anchors, score_threshold=post["score_threshold"], nms_pre=post["nms_pre"],
                            nms_iou=post["nms_iou"], max_detections=post["max_detections"], dir_offset=cfg.dir_offset,
                            num_dir_bins=cfg.num_dir_bins, rotated_nms=True, class_agnostic=True)
    d = len(det["boxes"])
    model_ok = (int(got["n_keep"][0]) == d and torch.equal(got["boxes"][:d], det["boxes"])
                and torch.equal(got["scores"][:d], det["scores"]) and torch.equal(got["labels"][:d].long(), det["labels"])
                and torch.equal(got["class_probs"][:d], torch.sigmoid(cls[det["anchor_idx"]]))
                and torch.equal(got["features"][:d], gather_bev_features(maps["bev_features"], det["boxes"], cfg)))
    result = {"cand": not cand_bad, "keep": keep_ok, "rows": not rows_bad, "model": model_ok, "n": n, "kept": m}
    if not keep_ok and not cand_bad and n > 1:
        iou = pairwise_bev_iou(cand["boxes"][:n])
        result["margin"] = (iou[iou > 0] - post["nms_iou"]).abs().min().item() if (iou > 0).any() else float("nan")
    ok = all(result[k] for k in ("cand", "keep", "rows", "model"))
    if not (quiet and ok):
        why = (["candidates: " + ", ".join(cand_bad)] if cand_bad else []) + ([] if keep_ok else ["keep"]) \
            + (["kept rows: " + ", ".join(rows_bad)] if rows_bad else []) + ([] if model_ok else ["model decode"])
        extra = f" (min |IoU - threshold| {result['margin']:.1e})" if "margin" in result else ""
        print(f"{label:38s} {n:5d} candidates {m:4d} kept: {'ok' if ok else 'MISMATCH ' + '; '.join(why) + extra}")
    return result


def synthetic_maps(kind, shapes, seed):
    """Head maps and BEV features (on the GPU) that stress one part of the post-processing."""
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)

    def normal(shape, scale=1.0, mean=0.0):
        return torch.randn(shape, generator=g, device="cuda") * scale + mean

    cls_shape = shapes["cls_preds"]
    maps = {"box_preds": normal(shapes["box_preds"], 0.3), "dir_preds": normal(shapes["dir_preds"]),
            "bev_features": normal(shapes["bev_features"])}
    if kind == "ties at the cut":                     # few distinct logits, many saturated to 1.0
        levels = torch.tensor([-4.0, -2.0, -1.0, 0.0, 1.0, 3.0, 25.0], device="cuda")
        maps["cls_preds"] = levels[torch.randint(0, len(levels), cls_shape, generator=g, device="cuda")]
    elif kind == "few candidates":
        cls = torch.full(cls_shape, -8.0, device="cuda")
        flat = cls.view(-1)
        pick = torch.randint(0, flat.numel(), (200,), generator=g, device="cuda")
        flat[pick] = normal((200,), 1.0, 1.0)
        maps["cls_preds"] = cls
    elif kind == "no candidates":
        maps["cls_preds"] = torch.full(cls_shape, -8.0, device="cuda")
    elif kind == "heavy overlap":                     # boxes are the anchors themselves
        maps["cls_preds"] = normal(cls_shape, 1.5, -1.0)
        maps["box_preds"] = torch.zeros(shapes["box_preds"], device="cuda")
    elif kind == "non-finite values":
        maps["cls_preds"] = normal(cls_shape, 1.5, -1.0)
        for name, count in (("cls_preds", 300), ("box_preds", 300), ("dir_preds", 300)):
            flat = maps[name].view(-1)
            pick = torch.randint(0, flat.numel(), (count,), generator=g, device="cuda")
            flat[pick] = torch.tensor([float("nan"), float("inf"), -float("inf")], device="cuda")[
                torch.randint(0, 3, (count,), generator=g, device="cuda")]
    else:
        raise ValueError(kind)
    return maps


def run_postprocess(args, trt, logger, spec) -> bool:
    import numpy as np
    import torch
    import yaml

    from perceptnet.models.builder import build_lidar

    lcfg = yaml.safe_load((REPO / "configs" / "kitti_pointpillars.yaml").read_text())
    post = lcfg["postprocess"]
    if post.get("rotated_nms") is False or post.get("class_agnostic_nms") is False:
        raise SystemExit("RotatedNMSGather implements class-agnostic rotated NMS")
    model = build_lidar(lcfg, args.checkpoint, "cuda").eval()

    def head_maps(points):
        with torch.no_grad():
            out = model([torch.from_numpy(np.ascontiguousarray(points)).cuda()])
        return {name: out[name].contiguous() for name in MAP_INPUTS}

    probe = head_maps(np.zeros((1, 4), np.float32) + np.float32([10.0, 0.0, -1.0, 0.5]))
    shapes = {name: tuple(t.shape) for name, t in probe.items()}
    H, W = shapes["cls_preds"][-2:]
    anchors = model.get_anchors(H, W).to("cuda")
    runner = EngineRunner(trt, postprocess_engine(trt, logger, spec, post, shapes, anchors))
    ok = True
    for i, kind in enumerate(("ties at the cut", "few candidates", "no candidates", "heavy overlap", "non-finite values")):
        r = check_postprocess(runner, synthetic_maps(kind, shapes, i), anchors, spec, post, f"synthetic, {kind}")
        ok &= all(r[k] for k in ("cand", "keep", "rows", "model"))

    def summarize(results, what):
        nonlocal ok
        total = len(results)
        counts = {k: sum(r[k] for r in results) for k in ("cand", "keep", "rows", "model")}
        print(f"{what}: candidates identical on {counts['cand']} of {total} frames, keep lists on {counts['keep']}, "
              f"kept rows and features on {counts['rows']}, equal to the model's decode on {counts['model']}")
        margins = [r["margin"] for r in results if "margin" in r]
        if margins:
            print(f"  keep-list differences: min |IoU - threshold| per frame {', '.join(f'{v:.1e}' for v in margins)}")
        # the plan's acceptance: candidates on every frame, keep lists on >= 99.9% (only at IoU within 1e-6
        # of the threshold), and what the engine returns is what the model returns wherever the keep lists agree
        ok &= (counts["cand"] == total and counts["keep"] >= 0.999 * total and all(v <= 1e-6 for v in margins)
               and all(r["rows"] and r["model"] for r in results if r["keep"]))

    maps = probe
    if args.tracking_root:
        from perceptnet.data.kitti_tracking import KittiTrackingSequence

        seq = KittiTrackingSequence(args.tracking_root, args.seq, fov_only=True)
        results, ref_ms = [], []
        for f in [f for f in seq.frames if seq.has_points(f)][: args.frames]:
            maps = head_maps(seq.points(f))
            results.append(check_postprocess(runner, maps, anchors, spec, post, f"KITTI {args.seq}/{f:06d}, camera view"))
            ref_ms.append(time_reference_decode(maps, anchors, spec, post))
        summarize(results, f"KITTI tracking {args.seq}")
        print(f"PyTorch decode + NMS + gather: {np.median(ref_ms):.3f} ms per scan (median, host clock)")
    if args.kitti_root:
        from perceptnet.data.kitti_dataset import KITTIDataset, read_split

        data = KITTIDataset(args.kitti_root, "training", frame_ids=read_split(args.split), load_image=False)
        results = []
        for fid in data.frame_ids:
            maps = head_maps(data.get_points(fid))
            results.append(check_postprocess(runner, maps, anchors, spec, post, f"KITTI {args.split} {fid}", quiet=True))
        summarize(results, f"KITTI {args.split}")
    runner(maps)
    print(f"AnchorTopK + RotatedNMSGather: {runner.time_graph():.3f} ms per scan (CUDA graph)")
    return ok


def time_reference_decode(maps, anchors, cfg, post) -> float:
    """Host milliseconds of the PyTorch path the plugins replace (decode, NMS, gather, class probabilities)."""
    import torch

    from perceptnet.models.perceptnet import flatten_head, gather_bev_features
    from perceptnet.models.postprocess import decode_detections

    torch.cuda.synchronize()
    t = time.perf_counter()
    cls, box, dirs, _, _ = flatten_head(maps, cfg)
    det = decode_detections(cls, box, dirs, anchors, score_threshold=post["score_threshold"], nms_pre=post["nms_pre"],
                            nms_iou=post["nms_iou"], max_detections=post["max_detections"], dir_offset=cfg.dir_offset,
                            num_dir_bins=cfg.num_dir_bins, rotated_nms=True, class_agnostic=True)
    torch.sigmoid(cls[det["anchor_idx"]])
    gather_bev_features(maps["bev_features"], det["boxes"], cfg)
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t)


def match_detections(a: dict, b: dict, radius: float = 0.1):
    """Pairs (i, j) of a's and b's detections with the same label and centers within ``radius``,
    greedily by distance."""
    import torch

    if len(a["boxes"]) == 0 or len(b["boxes"]) == 0:
        return []
    d = torch.cdist(a["boxes"][:, :3].double(), b["boxes"][:, :3].double())
    d[a["labels"][:, None] != b["labels"][None, :]] = float("inf")
    pairs, used_a, used_b = [], set(), set()
    for k in torch.argsort(d.flatten()).tolist():
        i, j = divmod(k, d.shape[1])
        if d[i, j] > radius:
            break
        if i not in used_a and j not in used_b:
            pairs.append((i, j))
            used_a.add(i)
            used_b.add(j)
    return pairs


def run_e2e(args, spec) -> bool:
    """The end-to-end engine against itself (bitwise reproducible, padded as specified, no host
    synchronization) and against the PyTorch model (how close its detections are)."""
    import numpy as np
    import torch
    import yaml

    from perceptnet import profiling
    from perceptnet.models.builder import build_lidar
    from perceptnet.models.perceptnet import PerceptNet
    from perceptnet.optimization.e2e_engine import build_e2e_engine
    from perceptnet.optimization.trt_runtime import TRTLidarE2E

    lcfg = yaml.safe_load((REPO / "configs" / "kitti_pointpillars.yaml").read_text())
    post = lcfg["postprocess"]
    model = build_lidar(lcfg, args.checkpoint, "cuda").eval()
    net = PerceptNet.from_config(model, post)
    scans = []
    if args.tracking_root:
        from perceptnet.data.kitti_tracking import KittiTrackingSequence

        seq = KittiTrackingSequence(args.tracking_root, args.seq, fov_only=True)
        scans += [(f"KITTI {args.seq}/{f:06d}", seq.points(f)) for f in seq.frames if seq.has_points(f)][: args.frames]
    if args.kitti_root:
        from perceptnet.data.kitti_dataset import KITTIDataset, read_split

        data = KITTIDataset(args.kitti_root, "training", frame_ids=read_split(args.split), load_image=False)
        scans += [(f"KITTI {args.split} {fid}", data.get_points(fid)) for fid in data.frame_ids]
    scans += [("empty scan", np.zeros((0, 4), np.float32))]
    D = int(post["max_detections"])
    ok = True
    for precision in args.precisions:
        runner = TRTLidarE2E(build_e2e_engine(model, post, precision, args.engine_dir, rebuild=args.rebuild))
        bad, syncs, counts, matched, total, score_diff, box_diff, feat_diff = [], 0, 0, 0, 0, [], [], []
        sync_sites = {}
        bad_masked, masked_syncs, gen = [], 0, torch.Generator().manual_seed(0)
        for label, points in scans:
            pts = torch.from_numpy(np.ascontiguousarray(points)).cuda()
            first = {k: v.clone() for k, v in runner(pts).items()}
            with profiling.count_syncs() as counted:
                second = runner(pts)
            torch.cuda.synchronize()
            syncs += counted["n"]
            for site, k in counted["where"].items():
                sync_sites[f"{site} ({label})"] = sync_sites.get(f"{site} ({label})", 0) + k
            n = int(second["n_detections"][0])
            padded = (0 <= n <= D and not second["boxes"][n:].any() and not second["scores"][n:].any()
                      and bool((second["labels"][n:] == -1).all()) and not second["features"][n:].any())
            if not (all(torch.equal(first[k], second[k]) for k in first) and padded):
                bad.append(label)
            with torch.no_grad():
                ref = net.propose(pts)
            got = {"boxes": second["boxes"][:n], "labels": second["labels"][:n].long()}
            pairs = match_detections(got, ref)
            counts += n == len(ref["boxes"])
            matched += len(pairs)
            total += max(n, len(ref["boxes"]))
            for i, j in pairs:
                score_diff.append(abs(float(second["scores"][i] - ref["scores"][j])))
                box_diff.append(float((second["boxes"][i] - ref["boxes"][j]).abs().max()))
                feat_diff.append(float((second["features"][i] - ref["features"][j]).abs().max()))
            # a masked load (the ROS node's camera-view crop on the GPU) equals indexing first; last,
            # since the runner's outputs are reused buffers and `second` points into them
            keep = (torch.rand(len(pts), generator=gen) < 0.7).cuda()
            indexed = {k: v.clone() for k, v in runner(pts[keep]).items()}
            with profiling.count_syncs() as counted:
                masked = runner(pts, keep=keep)
            torch.cuda.synchronize()
            masked_syncs += counted["n"]
            if not all(torch.equal(indexed[k], masked[k]) for k in indexed):
                bad_masked.append(label)
        q = lambda v: f"{np.percentile(v, 99):.2e}" if v else "-"  # noqa: E731
        print(f"e2e {precision}: {len(scans) - len(bad)} of {len(scans)} scans reproducible and padded as specified; "
              f"{syncs} host synchronizations in {len(scans)} engine calls")
        print(f"  vs the PyTorch model: detection counts equal on {counts} of {len(scans)} scans, {matched} of {total} "
              f"detections matched (same class, centers within 0.1 m); p99 |score diff| {q(score_diff)}, "
              f"|box diff| {q(box_diff)}, |feature diff| {q(feat_diff)}")
        print(f"  masked loads: {len(scans) - len(bad_masked)} of {len(scans)} scans equal to indexing first; "
              f"{masked_syncs} host synchronizations")
        if bad:
            print(f"  not reproducible or badly padded: {', '.join(bad[:10])}")
        if bad_masked:
            print(f"  masked load differs: {', '.join(bad_masked[:10])}")
        if sync_sites:
            print(f"  host synchronizations at: {sync_sites}")
        ok &= not bad and syncs == 0 and not bad_masked and masked_syncs == 0
        label, points = scans[0]
        pts = torch.from_numpy(np.ascontiguousarray(points)).cuda()
        for _ in range(20):
            runner(pts)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(200):
            runner(pts)
        torch.cuda.synchronize()
        print(f"  {label}: {1e3 * (time.perf_counter() - t) / 200:.3f} ms per scan, points to detections "
              f"(CUDA graph, back to back)")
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
    p.add_argument("plugin", choices=["pillarize", "pfn_scatter", "postprocess", "e2e"])
    p.add_argument("--checkpoint", default=str(REPO / "checkpoints" / "pointpillars" / "pointpillars.pth"),
                   help="pfn_scatter: weights whose pillar feature net is folded into the plugin; "
                        "postprocess: the model whose head maps are decoded")
    p.add_argument("--tracking-root", default=None, help="KITTI tracking root for real scans")
    p.add_argument("--seq", default="0015")
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--kitti-root", default=None,
                   help="pillarize, postprocess: also check every frame of --split of the KITTI object set "
                        "(an equality check)")
    p.add_argument("--split", default="val")
    p.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"],
                   help="e2e: the engines to check")
    p.add_argument("--engine-dir", default=str(REPO / "outputs" / "trt"), help="e2e: where the engines are built")
    p.add_argument("--rebuild", action="store_true", help="e2e: rebuild the engines")
    args = p.parse_args(argv)
    load_plugins()
    logger = trt.Logger(trt.Logger.WARNING)
    spec = build_pointpillars_config(yaml.safe_load((REPO / "configs" / "kitti_pointpillars.yaml").read_text())["model"])
    small = PointPillarsConfig(pc_range=(0.0, -6.4, -3.0, 12.8, 6.4, 1.0), voxel_size=(0.16, 0.16, 4.0),
                               max_points_per_pillar=8, max_pillars=60)
    rng = np.random.default_rng(0)
    ok = True
    if args.plugin == "e2e":
        ok = run_e2e(args, spec)
        print("parity: PASS" if ok else "parity: FAIL")
        return 0 if ok else 1
    if args.plugin == "postprocess":
        ok = run_postprocess(args, trt, logger, spec)
        print("parity: PASS" if ok else "parity: FAIL")
        return 0 if ok else 1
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
