"""perceptnet.optimization.e2e_engine: the end-to-end ONNX around the dense network, and the model
taking an end-to-end engine (no TensorRT needed)."""

import json

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig, generate_anchors  # noqa: E402
from perceptnet.models.perceptnet import PerceptNet  # noqa: E402
from perceptnet.optimization import e2e_engine  # noqa: E402
from perceptnet.optimization.export_onnx import export_backbone_head  # noqa: E402
from perceptnet.optimization.plugin_reference import fold_pfn, gather_fields  # noqa: E402

POST = {"score_threshold": 0.1, "nms_pre": 300, "nms_iou": 0.01, "max_detections": 40, "rotated_nms": True,
        "class_agnostic_nms": True}


def small_cfg():
    return PointPillarsConfig(pc_range=(0.0, -6.4, -3.0, 12.8, 6.4, 1.0), voxel_size=(0.16, 0.16, 4.0),
                              max_points_per_pillar=8, max_pillars=500, backbone_layer_nums=(1, 1, 1))


@pytest.fixture(scope="module")
def dense(tmp_path_factory):
    torch.manual_seed(0)
    model = PointPillars(small_cfg()).eval()
    path = tmp_path_factory.mktemp("onnx") / "dense.onnx"
    export_backbone_head(model, str(path), with_features=True)
    return model, path


def attributes(node) -> dict:
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def graft(model, path, out, post=POST):
    grid, channels = e2e_engine.dense_shapes(model)
    return e2e_engine.graft(path, out, model.cfg, post, fold_pfn(model.pfn), grid, channels, n_max=4096)


def test_graft_puts_the_plugins_around_the_dense_network(dense, tmp_path):
    model, path = dense
    out = graft(model, path, tmp_path / "e2e.onnx")
    g = onnx.load(str(out)).graph
    assert [i.name for i in g.input] == ["points", "n_points"]
    assert [o.name for o in g.output] == list(e2e_engine.OUTPUTS)
    plugins = [n for n in g.node if n.domain == e2e_engine.PLUGIN_DOMAIN]
    assert [n.op_type for n in plugins] == ["Pillarize", "PillarFeatureScatter", "AnchorTopK", "RotatedNMSGather"]
    assert g.node[0] is not None and g.node[0].op_type == "Pillarize" and g.node[-1].op_type == "RotatedNMSGather"
    a = {n.op_type: attributes(n) for n in plugins}
    assert all(x["plugin_namespace"] == b"perceptnet" and x["plugin_version"] == b"1" for x in a.values())
    assert a["AnchorTopK"]["k"] == 300 and a["RotatedNMSGather"]["max_det"] == 40
    assert a["Pillarize"]["max_pillars"] == 500 and a["Pillarize"]["nx"] == 80 and a["Pillarize"]["ny"] == 80
    assert np.allclose(a["RotatedNMSGather"]["bev_inv_extent"], gather_fields(model.cfg.pc_range)["bev_inv_extent"])
    # the scatter's canvas takes the place of the dense network's input
    assert list(plugins[1].output) == ["bev"] and any("bev" in n.input for n in g.node if n.domain == "")
    (H, W), F = e2e_engine.dense_shapes(model)
    assert H > 0 and W > 0
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    assert np.array_equal(init["perceptnet_anchors"], generate_anchors(H, W, model.cfg).numpy())
    assert np.array_equal(init["perceptnet_pfn_weight"], fold_pfn(model.pfn)["weight"].detach().numpy())
    # an FP32 network: the gather reads its features as they are
    assert plugins[3].input[5] == "bev_features"
    dims = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in g.output}
    assert dims["features"] == [40, F] and dims["class_probs"] == [40, 3] and dims["n_detections"] == [1]


def test_an_fp16_network_lends_the_gather_its_own_features(dense, tmp_path):
    model, path = dense
    # as a half-precision export ends: the head reads the features inside the network, and only the
    # graph output goes through a cast from FP16 to FP32
    m = onnx.load(str(path))
    for n in m.graph.node:
        n.output[:] = ["feat32" if o == "bev_features" else o for o in n.output]
        n.input[:] = ["feat32" if i == "bev_features" else i for i in n.input]
    m.graph.node.extend([helper.make_node("Cast", ["feat32"], ["feat16"], to=TensorProto.FLOAT16),
                         helper.make_node("Cast", ["feat16"], ["bev_features"], to=TensorProto.FLOAT)])
    half = tmp_path / "dense_half.onnx"
    onnx.save(m, str(half))
    out = graft(model, half, tmp_path / "e2e.onnx")
    g = onnx.load(str(out)).graph
    assert next(n for n in g.node if n.op_type == "RotatedNMSGather").input[5] == "feat16"
    assert not any("bev_features" in n.output for n in g.node)       # its FP32 copy is never made


@pytest.mark.parametrize("change", [{"class_agnostic_nms": False}, {"rotated_nms": False}, {"score_threshold": 0.0}])
def test_graft_refuses_what_the_plugins_do_not_implement(dense, tmp_path, change):
    model, path = dense
    with pytest.raises(ValueError):
        graft(model, path, tmp_path / "x.onnx", {**POST, **change})


def test_graft_refuses_an_unknown_grid(dense, tmp_path):
    model, path = dense
    with pytest.raises(ValueError, match="grid"):
        e2e_engine.graft(path, tmp_path / "x.onnx", model.cfg, POST, fold_pfn(model.pfn), (0, 0), 384)


def test_engines_are_told_apart_by_their_sidecar(tmp_path):
    engine = tmp_path / "pointpillars_e2e_fp16.trt"
    engine.write_bytes(b"")
    assert not e2e_engine.is_e2e_engine(engine) and e2e_engine.read_meta(engine) is None
    e2e_engine.sidecar(engine).write_text(json.dumps({"kind": "pointpillars_e2e"}))
    assert e2e_engine.is_e2e_engine(engine)


class FakeEngine:
    """Stands in for TRTLidarE2E: padded outputs, two detections."""

    meta = {"postprocess": {k: POST[k] for k in e2e_engine.POST_KEYS}}

    def __call__(self, points):
        D = POST["max_detections"]
        out = {"boxes": torch.zeros(D, 7), "scores": torch.zeros(D), "labels": torch.full((D,), -1, dtype=torch.int32),
               "class_probs": torch.zeros(D, 3), "features": torch.zeros(D, 16),
               "n_detections": torch.tensor([2], dtype=torch.int32)}
        out["boxes"][:2] = torch.arange(14.0).view(2, 7)
        out["scores"][:2] = torch.tensor([0.9, 0.5])
        out["labels"][:2] = torch.tensor([0, 2], dtype=torch.int32)
        return out


def test_the_model_runs_its_lidar_stage_through_an_engine():
    net = PerceptNet.from_config(PointPillars(small_cfg()).eval(), POST)
    net.use_lidar_engine(FakeEngine())
    det = net.propose(torch.zeros(10, 4))
    assert len(det["boxes"]) == 2 and det["labels"].dtype == torch.long and det["labels"].tolist() == [0, 2]
    assert torch.equal(det["boxes"], torch.arange(14.0).view(2, 7)) and det["features"].shape == (2, 16)
    out = net.predict(torch.zeros(10, 4), modality="lidar_only")
    assert torch.equal(out["scores"], torch.tensor([0.9, 0.5]))
    net.use_lidar_engine(None)
    assert net.lidar_engine is None


def test_the_model_refuses_an_engine_built_from_other_weights():
    from perceptnet.models.builder import state_dict_digest

    model = PointPillars(small_cfg()).eval()
    net = PerceptNet.from_config(model, POST)
    mine = type("Mine", (FakeEngine,), {"meta": {**FakeEngine.meta, "weights": state_dict_digest(model.state_dict())[:16]}})
    net.use_lidar_engine(mine())                                   # the same weights: accepted
    other = type("Other", (FakeEngine,), {"meta": {**FakeEngine.meta, "weights": "0123456789abcdef"}})
    with pytest.raises(ValueError, match="other LiDAR weights"):
        net.use_lidar_engine(other())


def test_the_model_refuses_an_engine_built_for_other_settings():
    net = PerceptNet.from_config(PointPillars(small_cfg()).eval(), POST)
    other = type("Other", (FakeEngine,), {"meta": {"postprocess": {**FakeEngine.meta["postprocess"], "nms_pre": 1000}}})
    with pytest.raises(ValueError, match="nms_pre"):
        net.use_lidar_engine(other())
    with pytest.raises(ValueError, match="sidecar"):
        net.use_lidar_engine(type("NoSidecar", (), {})())
    net.class_agnostic_nms = False
    with pytest.raises(ValueError, match="class-agnostic"):
        net.use_lidar_engine(FakeEngine())
