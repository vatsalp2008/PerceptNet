"""CenterPillar (plan A2): heatmap targets, the decode that inverts them, shapes, loss, and its place in
PerceptNet."""

import math

import numpy as np
import pytest
import torch

from perceptnet.models.center_losses import CenterPillarLoss, center_training_step
from perceptnet.models.center_targets import CenterTargetCollator, center_targets, draw_gaussian, gaussian_radius
from perceptnet.models.centerpillar import CenterPillar, CenterPillarConfig, decode_center, group_grid
from perceptnet.models.perceptnet import PerceptNet


def small_cfg(**kw):
    base = dict(pc_range=(0.0, -6.4, -3.0, 12.8, 6.4, 1.0), voxel_size=(0.16, 0.16, 4.0), max_points_per_pillar=8,
                max_pillars=2000, backbone_layer_nums=(1, 1, 1), hires_channels=16, head_channels=16, topk=100)
    return CenterPillarConfig(**{**base, **kw})


# boxes in every heading quadrant, both groups: a car (stride 2), a pedestrian and a cyclist (stride 1)
BOXES = np.array([[4.1, 1.3, -0.9, 3.9, 1.6, 1.5, 0.4],
                  [7.3, -2.2, -0.6, 0.8, 0.6, 1.7, 2.1],
                  [9.6, 3.4, -0.7, 1.8, 0.6, 1.7, -2.6],
                  [2.5, -4.1, -0.8, 4.2, 1.7, 1.6, -0.9]])
LABELS = np.array([0, 1, 2, 0])


def test_gaussian_peaks_at_one_and_merges_by_maximum():
    heat = np.zeros((20, 20), np.float32)
    draw_gaussian(heat, 5, 6, 2)
    draw_gaussian(heat, 5, 8, 2)
    assert heat[5, 6] == 1.0 and heat[5, 8] == 1.0 and 0 < heat[5, 7] < 1
    draw_gaussian(heat, 0, 19, 3)                                   # clipped at the corner
    assert heat[0, 19] == 1.0 and heat.max() == 1.0
    assert gaussian_radius(10, 4, 0.1) > gaussian_radius(4, 2, 0.1) > 0


def test_targets_place_each_object_in_its_group():
    cfg = small_cfg()
    t = center_targets(BOXES, LABELS, cfg)
    assert len(t) == 2
    (H2, W2), (H1, W1) = group_grid(cfg, 2), group_grid(cfg, 1)
    assert t[0]["heatmap"].shape == (1, H2, W2) and t[1]["heatmap"].shape == (2, H1, W1)
    assert t[0]["mask"].sum() == 2 and t[1]["mask"].sum() == 2         # two cars; a pedestrian and a cyclist
    assert (t[0]["heatmap"] == 1).sum() == 2 and (t[1]["heatmap"] == 1).sum() == 2
    reg = t[1]["reg"][0]
    assert 0 <= reg[0] < 1 and 0 <= reg[1] < 1 and math.isclose(reg[6] ** 2 + reg[7] ** 2, 1.0, rel_tol=1e-5)


def perfect_maps(cfg, model_groups):
    """Head maps whose decode should give back BOXES exactly: heatmaps from the targets, regression
    values at the center cells, IoU logits saturated."""
    t = center_targets(BOXES, LABELS, cfg)
    out = {"bev_features": torch.zeros(1, 384, *group_grid(cfg, 2))}
    for g in range(len(model_groups)):
        heat = torch.as_tensor(t[g]["heatmap"])[None].clamp(1e-6, 1 - 1e-6)
        out[f"heatmap_{g}"] = torch.log(heat / (1 - heat))
        C, H, W = t[g]["heatmap"].shape
        reg = torch.zeros(1, 8, H, W)
        for k in np.nonzero(t[g]["mask"])[0]:
            idx = int(t[g]["index"][k])
            reg[0, :, idx // W, idx % W] = torch.as_tensor(t[g]["reg"][k])
        out[f"reg_{g}"] = reg
        out[f"iou_{g}"] = torch.full((1, 1, H, W), 20.0)
    return out


def test_decode_inverts_the_targets_in_every_quadrant():
    cfg = small_cfg()
    model = CenterPillar(cfg)
    det = decode_center(perfect_maps(cfg, model.groups), cfg, model.groups, score_threshold=0.5)
    assert len(det["boxes"]) == len(BOXES)
    for box, label in zip(BOXES, LABELS):
        i = int(torch.argmin(torch.linalg.norm(det["boxes"][:, :2] - torch.as_tensor(box[:2], dtype=torch.float32), dim=1)))
        got = det["boxes"][i].double().numpy()
        assert np.allclose(got[:6], box[:6], atol=1e-4)
        assert abs(math.remainder(got[6] - box[6], 2 * math.pi)) < 1e-4
        assert int(det["labels"][i]) == label and det["scores"][i] > 0.99
        assert det["class_probs"][i, label] > 0.99


def test_forward_shapes_and_a_trainable_loss():
    torch.manual_seed(0)
    cfg = small_cfg()
    model = CenterPillar(cfg)
    rng = np.random.default_rng(0)
    pts = torch.as_tensor(np.c_[rng.uniform(0, 12.8, (3000, 1)), rng.uniform(-6.4, 6.4, (3000, 1)),
                                rng.uniform(-2.5, 0.5, (3000, 1)), rng.random((3000, 1))], dtype=torch.float32)
    out = model([pts])
    assert out["heatmap_0"].shape[-2:] == group_grid(cfg, 2) and out["heatmap_1"].shape[-2:] == group_grid(cfg, 1)
    assert out["reg_1"].shape[1] == 8 and out["bev_features"].shape[1] == 384
    sample = {"frame_id": "x", "points": pts, "boxes_3d": torch.as_tensor(BOXES, dtype=torch.float32),
              "labels": torch.as_tensor(LABELS)}
    batch = CenterTargetCollator(cfg)([sample, sample])
    loss_fn = CenterPillarLoss(cfg)
    losses = center_training_step(model, batch, loss_fn, torch.device("cpu"))
    assert all(torch.isfinite(v) for v in losses.values()) and losses["iou_loss"] > 0
    losses["loss"].backward()
    assert model.heads[1].heatmap.weight.grad.abs().sum() > 0 and model.stem[0].weight.grad.abs().sum() > 0


def test_it_overfits_one_scene():
    torch.manual_seed(0)
    cfg = small_cfg()
    model = CenterPillar(cfg)
    rng = np.random.default_rng(1)
    # points on the boxes' surfaces, so there is something to see
    clouds = []
    for box in BOXES:
        p = rng.uniform(-0.5, 0.5, (150, 3)) * box[3:6]
        c, s = math.cos(box[6]), math.sin(box[6])
        clouds.append(np.c_[box[0] + c * p[:, 0] - s * p[:, 1], box[1] + s * p[:, 0] + c * p[:, 1], box[2] + p[:, 2]])
    pts = torch.as_tensor(np.c_[np.concatenate(clouds), np.ones(600)], dtype=torch.float32)
    sample = {"frame_id": "x", "points": pts, "boxes_3d": torch.as_tensor(BOXES, dtype=torch.float32),
              "labels": torch.as_tensor(LABELS)}
    batch = CenterTargetCollator(cfg)([sample])
    loss_fn = CenterPillarLoss(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        losses = center_training_step(model, batch, loss_fn, torch.device("cpu"))
        opt.zero_grad()
        losses["loss"].backward()
        opt.step()
        first = first or losses["loss"].item()
    assert losses["loss"].item() < 0.3 * first


@pytest.mark.parametrize("modality", ["lidar_only", "fusion"])
def test_perceptnet_runs_a_centerpillar(modality):
    from perceptnet.models.fusion import ROIFusionHead

    torch.manual_seed(0)
    cfg = small_cfg(iou_alpha=(0.0, 0.0, 0.0))
    net = PerceptNet(CenterPillar(cfg).eval(), fusion_head=ROIFusionHead().eval(), score_threshold=0.0,
                     max_detections=20)
    pts = torch.as_tensor(np.c_[np.random.default_rng(2).uniform(0, 12, (2000, 1)),
                                np.random.default_rng(3).uniform(-6, 6, (2000, 1)),
                                np.full((2000, 1), -1.0), np.ones((2000, 1))], dtype=torch.float32)
    with torch.no_grad():
        prop = net.propose(pts)
        out = net.predict(pts, modality=modality)
    n = len(prop["boxes"])
    assert 0 < n <= 20 and prop["class_probs"].shape == (n, 3) and prop["features"].shape == (n, 384)
    assert out["boxes"].shape[1] == 7 and len(out["boxes"]) == len(out["scores"])


def test_the_dense_part_exports_to_onnx_under_its_dense_names(tmp_path):
    pytest.importorskip("onnxruntime")
    import onnx

    from perceptnet.optimization.export_onnx import export_backbone_head, verify_onnx

    model = CenterPillar(small_cfg()).eval()
    path = export_backbone_head(model, str(tmp_path / "center.onnx"), with_features=True)
    names = [o.name for o in onnx.load(path).graph.output]
    assert names == ["bev_features", "heatmap_0", "reg_0", "iou_0", "heatmap_1", "reg_1", "iou_1"]
    assert verify_onnx(path, model)


def test_pointpillars_onnx_keeps_the_layer_names_the_int8_recipe_selects(tmp_path):
    # quantize_onnx_int8 keeps the head in FP16 by the node-name prefix "/head/"
    import onnx

    from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig
    from perceptnet.optimization.build_trt import HIGH_PRECISION_PREFIXES
    from perceptnet.optimization.export_onnx import export_backbone_head

    model = PointPillars(PointPillarsConfig(pc_range=(0.0, -6.4, -3.0, 12.8, 6.4, 1.0), backbone_layer_nums=(1, 1, 1)))
    path = export_backbone_head(model.eval(), str(tmp_path / "pp.onnx"), with_features=True)
    nodes = [n.name for n in onnx.load(path).graph.node]
    assert any(n.startswith(HIGH_PRECISION_PREFIXES[0]) for n in nodes) and any(n.startswith("/backbone/block1/") for n in nodes)


def test_ignored_objects_are_neither_positives_nor_negatives():
    cfg = small_cfg()
    # the pedestrian thinned by point dropout becomes an ignore region (ADR-006)
    keep = LABELS != 1
    t = center_targets(BOXES[keep], LABELS[keep], cfg, ignore_boxes=BOXES[~keep], ignore_labels=LABELS[~keep])
    ped = 0                                                     # the pedestrian's channel in group 1
    assert t[1]["mask"].sum() == 1 and (t[1]["heatmap"][ped] == 0).all()
    zero = t[1]["heatmap_weight"][ped] == 0
    assert zero.sum() >= 25 and (t[1]["heatmap_weight"][1] == 1).all()    # cyclists unaffected
    assert (t[0]["heatmap_weight"] == 1).all()
    plain = center_targets(BOXES[keep], LABELS[keep], cfg)
    assert (plain[1]["heatmap_weight"] == 1).all()
    # the loss skips the ignored cells
    from perceptnet.models.center_losses import focal_heatmap_loss
    logits = torch.zeros(1, 2, *t[1]["heatmap"].shape[1:])
    heat = torch.as_tensor(t[1]["heatmap"])[None]
    w = torch.as_tensor(t[1]["heatmap_weight"])[None]
    assert focal_heatmap_loss(logits, heat, weight=w) < focal_heatmap_loss(logits, heat)
