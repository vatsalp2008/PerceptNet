"""One TensorRT engine from points to detections (plan P3.4, ADR-010).

    points (N_max, 4) f32, n_points (1,) i32
      -> Pillarize -> PillarFeatureScatter        plugins: pillars, the BEV pseudo-image
      -> backbone + head                          the dense ONNX: FP32, FP16 or INT8
      -> AnchorTopK -> RotatedNMSGather           plugins: candidates, NMS, BEV features
      -> boxes (D, 7), scores (D,), labels (D,), class_probs (D, C), features (D, F), n_detections (1,)

The dense part is the ONNX the dense-only engines are built from (``build_trt.dense_onnx``);
:func:`graft` adds the four plugin nodes around it, and TensorRT's ONNX parser turns them into
plugin layers (the plugin library must be loaded first, :func:`plugins.load_plugins`). The outputs
have D = ``max_detections`` rows; rows past ``n_detections`` are zero, labels -1. In an FP16 or
INT8 network the gather reads the network's own FP16 BEV features, so the engine never writes them
out in FP32.

Each engine has a JSON sidecar recording what it was built from: weights, plugin library,
post-processing settings, point capacity, TensorRT version. :func:`build_e2e_engine` rebuilds when
any of them changed, and ``PerceptNet.use_lidar_engine`` refuses an engine whose post-processing
differs from the model's. :class:`~perceptnet.optimization.trt_runtime.TRTLidarE2E` runs one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

N_MAX = 1 << 18                       # point capacity (a full KITTI scan has about 120k points)
FORMAT = 1                            # the grafted graph's layout: bump on any change to graft()
PLUGIN_DOMAIN = "trt.plugins"
INPUTS = ("points", "n_points")
OUTPUTS = ("boxes", "scores", "labels", "class_probs", "features", "n_detections")
POST_KEYS = ("score_threshold", "nms_pre", "nms_iou", "max_detections")
DENSE_OUTPUTS = ("cls_preds", "box_preds", "dir_preds", "bev_features")


def plugin_node(op: str, inputs, outputs, **fields):
    """An ONNX node TensorRT's parser maps to plugin ``perceptnet::<op>`` (version 1): integer
    attributes become INT32 fields, float lists FLOAT32 arrays."""
    from onnx import helper

    return helper.make_node(op, list(inputs), list(outputs), name=f"perceptnet_{op}", domain=PLUGIN_DOMAIN,
                            plugin_namespace="perceptnet", plugin_version="1", **fields)


def _tensor_types(model) -> dict:
    """``name -> (ONNX element type, dims)`` for the tensors of ``model``, by shape inference. Only
    the element types are dependable: past the backbone's resize nodes the dims come out unknown (0)."""
    import onnx

    g = onnx.shape_inference.infer_shapes(model).graph
    out = {}
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        t = vi.type.tensor_type
        out[vi.name] = (t.elem_type, [d.dim_value for d in t.shape.dim])
    return out


def _drop_dead_nodes(graph) -> None:
    """Remove nodes none of whose outputs is used (e.g. the FP32 cast of features the gather skips)."""
    while True:
        used = {o.name for o in graph.output} | {i for n in graph.node for i in n.input}
        dead = [n for n in graph.node if not any(o in used for o in n.output)]
        if not dead:
            return
        for n in dead:
            graph.node.remove(n)


def graft(dense_onnx, out_path, cfg, post: dict, folded: dict, head_grid, feature_channels: int,
          n_max: int = N_MAX) -> Path:
    """Write the end-to-end ONNX: ``dense_onnx`` (input ``bev``; outputs ``cls_preds``, ``box_preds``,
    ``dir_preds``, ``bev_features``) between the pre- and post-processing plugin nodes.

    ``cfg`` is the model's PointPillarsConfig, ``post`` the ``postprocess:`` settings, ``folded``
    :func:`plugin_reference.fold_pfn` of its pillar feature net, ``head_grid`` the head maps' (H, W)
    and ``feature_channels`` the BEV features' (:func:`dense_shapes`). The anchors for the head's grid
    become a constant of the graph.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from perceptnet.models.lidar_branch import generate_anchors
    from perceptnet.optimization.plugin_reference import gather_fields

    if not post.get("rotated_nms", True) or not post.get("class_agnostic_nms", True):
        raise ValueError("RotatedNMSGather implements class-agnostic rotated NMS (the spec's setting)")
    if float(post["score_threshold"]) <= 0:
        raise ValueError("AnchorTopK needs a positive score threshold")
    model = onnx.load(str(dense_onnx))
    g = model.graph
    if [i.name for i in g.input] != ["bev"] or [o.name for o in g.output] != list(DENSE_OUTPUTS):
        raise ValueError(f"{dense_onnx}: expected input bev and outputs {DENSE_OUTPUTS} "
                         "(export_backbone_head(with_features=True))")
    types = _tensor_types(model)
    H, W = (int(v) for v in head_grid)
    F = int(feature_channels)
    if min(H, W, F) <= 0:
        raise ValueError(f"head grid {H} x {W} with {F} feature channels")
    C, D = int(cfg.num_classes), int(post["max_detections"])
    anchors = np.ascontiguousarray(generate_anchors(H, W, cfg).numpy(), dtype=np.float32)

    # the BEV features the gather reads: an FP16 network's own, under the output's FP32 cast
    producers = {o: n for n in g.node for o in n.output}
    bev_src = "bev_features"
    cast = producers.get("bev_features")
    if cast is not None and cast.op_type == "Cast" and types.get(cast.input[0], (None,))[0] == TensorProto.FLOAT16:
        bev_src = cast.input[0]

    nx, ny = (int(v) for v in cfg.grid_size)
    pc_range = [float(v) for v in cfg.pc_range]
    names = {"weight": "perceptnet_pfn_weight", "bias": "perceptnet_pfn_bias", "anchors": "perceptnet_anchors"}
    pillars = ["perceptnet_pillar_order", "perceptnet_pillar_coords", "perceptnet_pillar_start",
               "perceptnet_pillar_count", "perceptnet_n_pillars"]
    cand = ["perceptnet_cand_boxes", "perceptnet_cand_scores", "perceptnet_cand_labels", "perceptnet_cand_anchor",
            "perceptnet_cand_probs", "perceptnet_n_candidates"]
    taken = {t for n in g.node for t in list(n.input) + list(n.output)} | {i.name for i in g.initializer}
    clash = taken & ({*names.values(), *pillars, *cand, *INPUTS, *OUTPUTS, "perceptnet_keep"} - {"bev"})
    if clash:
        raise ValueError(f"{dense_onnx} already uses the names {sorted(clash)}")

    before = [
        plugin_node("Pillarize", list(INPUTS), pillars, pc_range=pc_range,
                    voxel_size=[float(v) for v in cfg.voxel_size[:2]], nx=nx, ny=ny,
                    max_points=int(cfg.max_points_per_pillar), max_pillars=int(cfg.max_pillars)),
        plugin_node("PillarFeatureScatter", ["points", *pillars, names["weight"], names["bias"]], ["bev"],
                    pc_range=pc_range, voxel_size=[float(v) for v in cfg.voxel_size], nx=nx, ny=ny,
                    max_points=int(cfg.max_points_per_pillar), center_z=int(cfg.pfn_center_z),
                    mask_after_relu=int(cfg.pfn_mask_after_relu)),
    ]
    after = [
        plugin_node("AnchorTopK", ["cls_preds", "box_preds", "dir_preds", names["anchors"]], cand,
                    num_classes=C, num_anchors=int(cfg.num_anchors_per_loc), k=int(post["nms_pre"]),
                    score_threshold=float(post["score_threshold"]), dir_offset=float(cfg.dir_offset),
                    num_dir_bins=int(cfg.num_dir_bins)),
        plugin_node("RotatedNMSGather", [cand[0], cand[1], cand[2], cand[4], cand[5], bev_src],
                    ["perceptnet_keep", "n_detections", "boxes", "scores", "labels", "class_probs", "features"],
                    iou_threshold=float(post["nms_iou"]), max_det=D, **gather_fields(cfg.pc_range)),
    ]
    nodes = before + list(g.node) + after
    del g.node[:]
    g.node.extend(nodes)
    del g.input[:]
    g.input.extend([helper.make_tensor_value_info("points", TensorProto.FLOAT, [n_max, 4]),
                    helper.make_tensor_value_info("n_points", TensorProto.INT32, [1])])
    g.initializer.extend([
        numpy_helper.from_array(np.ascontiguousarray(folded["weight"].detach().cpu().numpy(), np.float32), names["weight"]),
        numpy_helper.from_array(np.ascontiguousarray(folded["bias"].detach().cpu().numpy(), np.float32), names["bias"]),
        numpy_helper.from_array(anchors, names["anchors"]),
    ])
    del g.output[:]
    for name, dtype, dims in (("boxes", TensorProto.FLOAT, [D, 7]), ("scores", TensorProto.FLOAT, [D]),
                              ("labels", TensorProto.INT32, [D]), ("class_probs", TensorProto.FLOAT, [D, C]),
                              ("features", TensorProto.FLOAT, [D, F]), ("n_detections", TensorProto.INT32, [1])):
        g.output.append(helper.make_tensor_value_info(name, dtype, dims))
    _drop_dead_nodes(g)
    model.opset_import.append(helper.make_opsetid(PLUGIN_DOMAIN, 1))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return out_path


def engine_meta(model, post: dict, precision: str, n_max: int = N_MAX, int8_recipe: Optional[str] = None) -> dict:
    """What an end-to-end engine is built from (its sidecar): a change in any of it rebuilds."""
    import tensorrt as trt

    from perceptnet.models.builder import state_dict_digest
    from perceptnet.optimization.plugins import library_fingerprint

    return {"kind": "pointpillars_e2e", "format": FORMAT, "precision": precision, "n_max": int(n_max),
            "postprocess": {k: post[k] for k in POST_KEYS},
            "weights": state_dict_digest(model.state_dict())[:16], "plugins": library_fingerprint(),
            "tensorrt": trt.__version__, **({"int8": int8_recipe} if precision == "int8" else {})}


def sidecar(engine_path) -> Path:
    return Path(engine_path).with_suffix(".json")


def read_meta(engine_path) -> Optional[dict]:
    """The sidecar of ``engine_path``, or None when it has none (a dense-only engine)."""
    path = sidecar(engine_path)
    return json.loads(path.read_text()) if path.exists() else None


def is_e2e_engine(engine_path) -> bool:
    meta = read_meta(engine_path)
    return bool(meta) and meta.get("kind") == "pointpillars_e2e"


def build_e2e_engine(model, post: dict, precision: str = "fp16", engine_dir="outputs/trt", calib_clouds=(),
                     calib_max: int = 128, int8_method: str = "entropy", n_max: int = N_MAX,
                     rebuild: bool = False, int8_keep=()) -> Path:
    """Build (or reuse) ``<engine_dir>/pointpillars_e2e_<precision>.trt`` for ``model`` on this GPU.

    INT8 calibrates on ``calib_clouds``, scans from the training split; ``int8_keep`` names more
    node prefixes to keep in FP16 (``build_trt.dense_onnx``). The engine runs on one stream (no
    auxiliary streams), so its work always runs in the same order.
    """
    from perceptnet.optimization.build_trt import build_engine, dense_onnx
    from perceptnet.optimization.plugin_reference import fold_pfn
    from perceptnet.optimization.plugins import load_plugins

    load_plugins()
    engine_dir = Path(engine_dir)
    engine = engine_dir / f"pointpillars_e2e_{precision}.trt"
    keep = "" if not int8_keep else " fp16:" + ",".join(int8_keep)
    meta = engine_meta(model, post, precision, n_max, int8_recipe=f"{int8_method}x{calib_max}{keep}")
    if not rebuild and engine.exists() and read_meta(engine) == meta:
        return engine
    work = engine_dir / "e2e"
    # the dense ONNX depends only on the weights and the precision recipe: reuse it when those are the
    # same (INT8 calibration takes minutes), e.g. when only the plugin library changed
    stamp = work / f"dense_{precision}.stamp"
    recipe = json.dumps({k: meta.get(k) for k in ("weights", "precision", "int8")}, sort_keys=True)
    reuse = not rebuild and stamp.exists() and stamp.read_text() == recipe
    dense = dense_onnx(model, precision, work, calib_clouds, calib_max, int8_method, reuse=reuse, int8_keep=int8_keep)
    stamp.write_text(recipe)
    grid, channels = dense_shapes(model)
    onnx_path = graft(dense, work / f"pointpillars_e2e_{precision}.onnx", model.cfg, post, fold_pfn(model.pfn),
                      grid, channels, n_max)
    print(f"building {engine.name} ...", flush=True)
    build_engine(str(onnx_path), str(engine), precision, max_aux_streams=0)
    sidecar(engine).write_text(json.dumps(meta, indent=2) + "\n")
    return engine


def dense_shapes(model):
    """The head maps' (H, W) and the BEV features' channels of PointPillars ``model``, from one pass
    of its own backbone and head (PyTorch, whatever dense stand-in is set) on an empty scan."""
    import torch

    backend, model.dense_backend = model.dense_backend, None
    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            out = model.dense(model.pseudo_image([torch.zeros((0, model.cfg.num_point_features), device=device)]))
    finally:
        model.dense_backend = backend
    return tuple(out["cls_preds"].shape[-2:]), int(out["bev_features"].shape[1])
