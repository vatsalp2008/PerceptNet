"""Fusion tests: ROI projection geometry, ROIAlign, modality dropout, wrapper wiring."""

import numpy as np
import pytest
import torch

from perceptnet.data.calibration import Calibration
from perceptnet.models.fusion import (
    ROIFusionHead,
    boxes_lidar_to_image_rois,
    boxes_lidar_to_image_rois_torch,
    roi_align_features,
)
from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig
from perceptnet.models.perceptnet import PerceptNet, gather_bev_features

F, CX, CY = 700.0, 600.0, 180.0


def make_calib():
    V2C = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], dtype=float)
    P2 = np.array([[F, 0, CX, 0], [0, F, CY, 0], [0, 0, 1, 0]], dtype=float)
    return Calibration(P2=P2, R0_rect=np.eye(3), Tr_velo_to_cam=V2C)


def small_cfg():
    return PointPillarsConfig(pc_range=(0.0, -8.0, -3.0, 11.2, 8.0, 1.0))


# --------------------------------------------------------------------------- #
# ROI projection geometry
# --------------------------------------------------------------------------- #
def test_box_projects_to_roi_containing_center():
    calib = make_calib()
    box = np.array([[10.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]])     # 10 m ahead
    rois, valid = boxes_lidar_to_image_rois(box, calib, image_shape=(375, 1242))
    assert valid[0]
    x1, y1, x2, y2 = rois[0]
    assert x1 <= CX <= x2 and y1 <= CY <= y2                   # center inside ROI
    assert x1 >= 0 and y1 >= 0 and x2 <= 1241 and y2 <= 374    # clipped to image


def test_behind_camera_box_is_invalid():
    calib = make_calib()
    box = np.array([[-5.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]])     # behind the camera
    _, valid = boxes_lidar_to_image_rois(box, calib, image_shape=(375, 1242))
    assert not valid[0]


def test_empty_boxes():
    calib = make_calib()
    rois, valid = boxes_lidar_to_image_rois(np.zeros((0, 7)), calib, (375, 1242))
    assert rois.shape == (0, 4) and valid.shape == (0,)


def test_torch_projection_matches_numpy():
    # boxes ahead, straddling the image border, partly and wholly behind the camera, rotated
    rng = np.random.default_rng(0)
    boxes = np.c_[rng.uniform(-10, 60, 300), rng.uniform(-30, 30, 300), rng.uniform(-2, 1, 300),
                  rng.uniform(0.5, 5, (300, 3)), rng.uniform(-np.pi, np.pi, 300)]
    calib = make_calib()
    want_rois, want_valid = boxes_lidar_to_image_rois(boxes, calib, (375, 1242))
    rois, valid = boxes_lidar_to_image_rois_torch(torch.as_tensor(boxes), calib, (375, 1242))
    assert torch.equal(valid, torch.as_tensor(want_valid))
    assert np.allclose(rois.numpy(), want_rois, atol=1e-9, rtol=0)
    assert 0 < int(valid.sum()) < len(boxes)                      # both kinds occur
    empty_rois, empty_valid = boxes_lidar_to_image_rois_torch(torch.zeros((0, 7)), calib, (375, 1242))
    assert empty_rois.shape == (0, 4) and empty_valid.shape == (0,)


# --------------------------------------------------------------------------- #
# ROIAlign
# --------------------------------------------------------------------------- #
def test_roi_align_output_shape():
    fmap = torch.rand(1, 64, 50, 160)
    rois = torch.tensor([[10.0, 10.0, 100.0, 50.0], [0.0, 0.0, 80.0, 40.0]])
    out = roi_align_features(fmap, rois, output_size=7, spatial_scale=1 / 8.0)
    assert out.shape == (2, 64, 7, 7)


# --------------------------------------------------------------------------- #
# Fusion head + modality dropout
# --------------------------------------------------------------------------- #
def test_fusion_head_output_shapes():
    head = ROIFusionHead(lidar_channels=384, image_channels=64).eval()
    lidar = torch.rand(5, 384)
    img = torch.rand(5, 64, 7, 7)
    out = head(lidar, img, camera_available=True)
    assert out["cls_logits"].shape == (5, 3)
    assert out["box_refine"].shape == (5, 7)


def test_modality_dropout_ignores_image():
    head = ROIFusionHead(lidar_channels=384, image_channels=64).eval()
    lidar = torch.rand(4, 384)
    img_a = torch.rand(4, 64, 7, 7)
    img_b = torch.rand(4, 64, 7, 7)
    with torch.no_grad():
        out_none = head(lidar, None, camera_available=False)
        out_a = head(lidar, img_a, camera_available=False)
        out_b = head(lidar, img_b, camera_available=False)
    # With the camera dropped, the image input must not affect the output.
    assert torch.allclose(out_none["cls_logits"], out_a["cls_logits"])
    assert torch.allclose(out_a["cls_logits"], out_b["cls_logits"])


def test_dropout_changes_output_vs_available():
    head = ROIFusionHead(lidar_channels=384, image_channels=64).eval()
    lidar = torch.rand(4, 384)
    img = torch.rand(4, 64, 7, 7)
    with torch.no_grad():
        with_cam = head(lidar, img, camera_available=True)
        without = head(lidar, img, camera_available=False)
    assert not torch.allclose(with_cam["cls_logits"], without["cls_logits"])


# --------------------------------------------------------------------------- #
# BEV feature gather
# --------------------------------------------------------------------------- #
def test_gather_bev_features():
    cfg = small_cfg()
    bev = torch.rand(1, 8, 100, 70)
    # a box at the range origin maps to grid cell (0, 0)
    boxes = torch.tensor([[cfg.pc_range[0], cfg.pc_range[1], 0, 1, 1, 1, 0]])
    feats = gather_bev_features(bev, boxes, cfg)
    assert feats.shape == (1, 8)
    assert torch.allclose(feats[0], bev[0, :, 0, 0])


def test_gather_bev_empty():
    cfg = small_cfg()
    feats = gather_bev_features(torch.rand(1, 8, 10, 10), torch.zeros((0, 7)), cfg)
    assert feats.shape == (0, 8)


# --------------------------------------------------------------------------- #
# PerceptNet wrapper
# --------------------------------------------------------------------------- #
def test_perceptnet_lidar_only_is_first_stage():
    cfg = small_cfg()
    model = PerceptNet(PointPillars(cfg).eval(), ROIFusionHead(lidar_channels=384).eval(),
                       camera_branch=None, score_threshold=0.0, max_detections=15)
    cloud = torch.rand(400, 4) * torch.tensor([11.0, 16.0, 3.0, 1.0]) - torch.tensor([0.0, 8.0, 3.0, 0.0])
    out = model.predict(cloud, modality="lidar_only")
    assert out["modality"] == "lidar_only" and not out["camera_used"]
    n = out["boxes"].shape[0]
    assert 0 < n <= 15 and out["scores"].shape == (n,) and out["labels"].shape == (n,)
    assert torch.equal(out["boxes"], out["proposals"]["boxes"])
    assert torch.all(out["scores"][:-1] >= out["scores"][1:])          # sorted by score


def test_perceptnet_fusion_without_camera_runs_head_with_zero_image():
    cfg = small_cfg()
    model = PerceptNet(PointPillars(cfg).eval(), ROIFusionHead(lidar_channels=384).eval(),
                       camera_branch=None, score_threshold=0.0, max_detections=10)
    cloud = torch.rand(300, 4) * torch.tensor([11.0, 16.0, 3.0, 1.0]) - torch.tensor([0.0, 8.0, 3.0, 0.0])
    out = model.predict(cloud, modality="fusion")
    n = out["proposals"]["boxes"].shape[0]
    assert out["modality"] == "fusion" and not out["camera_used"]
    assert out["cls_logits"].shape == (n, 3) and out["box_refine"].shape == (n, 7)
    assert out["boxes"].shape == (n, 7)


def test_camera_only_needs_a_camera():
    import pytest

    model = PerceptNet(PointPillars(small_cfg()).eval())
    with pytest.raises(ValueError):
        model.predict(torch.rand(10, 4), modality="camera_only")
    # without a camera an empty cloud stays on the LiDAR path (no silent fallback)
    assert model.predict(torch.zeros(0, 4), modality="fusion")["modality"] == "lidar_only"


def test_mono3d_lifts_projected_boxes_back():
    from perceptnet.data.calibration import boxes_camera_to_lidar
    from perceptnet.models.fusion import boxes_lidar_to_image_rois
    from perceptnet.models.mono3d import lift_boxes_2d, map_class_names

    calib = Calibration.from_file("tests/fixtures/mini_kitti/training/calib/000000.txt")
    cam = np.array([[2.0, 1.65, 20.0, 3.9, 1.6, 1.56, -np.pi / 2],        # car ahead, facing away
                    [-4.0, 1.65, 12.0, 0.8, 0.6, 1.73, -np.pi / 2]])      # pedestrian
    truth = boxes_camera_to_lidar(cam, calib)
    rois, valid = boxes_lidar_to_image_rois(truth, calib, (375, 1242))
    assert valid.all()
    lifted = lift_boxes_2d(rois, np.array([0, 1]), calib)
    assert np.abs(lifted[:, :3] - truth[:, :3]).max() < 0.35           # metres
    assert np.allclose(lifted[:, 3:6], truth[:, 3:6])
    assert map_class_names(["Car", "person", "bicycle", "truck"]).tolist() == [0, 1, 2, -1]


def test_image_valid_mask_zeroes_invalid_rois():
    head = ROIFusionHead(lidar_channels=384, image_channels=64).eval()
    lidar = torch.randn(2, 384)
    img = torch.randn(2, 64, 7, 7)
    with torch.no_grad():
        masked = head(lidar, img, camera_available=True, image_valid=torch.tensor([True, False]))
        no_cam = head(lidar, None, camera_available=False)
        full = head(lidar, img, camera_available=True)
    assert torch.allclose(masked["cls_logits"][1], no_cam["cls_logits"][1])
    assert torch.allclose(masked["cls_logits"][0], full["cls_logits"][0])


def test_decode_refined_zero_residual_keeps_proposals():
    props = {"boxes": torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0.3]]), "scores": torch.tensor([0.5]),
             "labels": torch.tensor([0])}
    fused = {"cls_logits": torch.tensor([[-3.0, 2.0, -3.0]]), "box_refine": torch.zeros(1, 7)}
    out = PerceptNet.decode_refined(None, props, fused)          # no first-stage probabilities: head only
    assert torch.allclose(out["boxes"], props["boxes"]) and out["labels"].item() == 1


def test_score_fusion_modes():
    import math

    props = {"boxes": torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0.3]] * 2), "scores": torch.tensor([0.8, 0.6]),
             "labels": torch.tensor([0, 1]), "class_probs": torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.6, 0.5]])}
    # the head is uninformative for the car and prefers cyclist for the second box
    fused = {"cls_logits": torch.logit(torch.tensor([[0.5, 0.5, 0.5], [0.1, 0.2, 0.9]])),
             "box_refine": torch.zeros(2, 7)}
    geo = PerceptNet.decode_refined(None, props, fused, "geometric")
    assert torch.allclose(geo["scores"], torch.tensor([math.sqrt(0.4), math.sqrt(0.45)]))
    assert geo["labels"].tolist() == [0, 2]                      # image evidence relabels box 2
    assert PerceptNet.decode_refined(None, props, fused, "first_stage")["labels"].tolist() == [0, 1]
    assert PerceptNet.decode_refined(None, props, fused, "head")["labels"].tolist() == [0, 2]


def test_fusion_head_starts_as_identity_refinement():
    head = ROIFusionHead(lidar_channels=16, image_channels=4, roi_size=2, lidar_feat_dim=8, image_feat_dim=4)
    out = head(torch.randn(5, 16), torch.randn(5, 4, 2, 2))
    assert torch.count_nonzero(out["box_refine"]) == 0


def test_camera_weights_follow_the_fusion_checkpoint(tmp_path):
    from perceptnet.models.builder import resolve_camera_weights

    best = tmp_path / "best.pt"
    best.write_bytes(b"")
    assert resolve_camera_weights("yolov8n.pt", None) == "yolov8n.pt"
    assert resolve_camera_weights(None, {"camera_weights": "yolov8m.pt"}) == "yolov8m.pt"   # ultralytics name
    assert resolve_camera_weights(None, {"camera_weights": str(best)}) == str(best)         # trained-with weights
    with pytest.warns(UserWarning, match="not the ones"):
        assert resolve_camera_weights("yolov8m.pt", {"camera_weights": str(best)}) == "yolov8m.pt"  # explicit wins
    # (tests/test_weights.py covers hashes, the lookup order and the missing-weights error)


# --------------------------------------------------------------------------- #
# Per-class fusion policy (plan A3)
# --------------------------------------------------------------------------- #
def _proposals_and_head(seed=0, n=40):
    g = torch.Generator().manual_seed(seed)
    first = torch.rand(n, 3, generator=g)
    props = {"boxes": torch.rand(n, 7, generator=g) * 10, "class_probs": first,
             "scores": first.max(1).values, "labels": first.argmax(1)}
    fused = {"cls_logits": torch.randn(n, 3, generator=g), "box_refine": torch.randn(n, 7, generator=g) * 0.1}
    return props, fused


def test_no_policy_is_the_old_scoring():
    from perceptnet.models.perceptnet import PerceptNet

    props, fused = _proposals_and_head()
    out = PerceptNet.decode_refined(None, props, fused, "geometric", class_policy=None)
    probs = torch.sqrt(props["class_probs"] * torch.sigmoid(fused["cls_logits"]))
    assert torch.equal(out["scores"], probs.max(1).values) and torch.equal(out["labels"], probs.argmax(1))


def test_passthrough_class_equals_lidar_only_exactly():
    from perceptnet.models.perceptnet import PerceptNet, parse_class_policy

    props, fused = _proposals_and_head()
    policy = parse_class_policy({"Cyclist": "passthrough"}, ["Car", "Pedestrian", "Cyclist"])
    out = PerceptNet.decode_refined(None, props, fused, "geometric", class_policy=policy)
    cyc_in, cyc_out = props["labels"] == 2, out["labels"] == 2
    assert torch.equal(cyc_in, cyc_out)                                   # nobody relabelled into or out of it
    assert torch.equal(out["boxes"][cyc_out], props["boxes"][cyc_in])
    assert torch.equal(out["scores"][cyc_out], props["scores"][cyc_in])
    assert not torch.equal(out["boxes"][~cyc_out], props["boxes"][~cyc_in])   # the others are refined


def test_per_class_scores_and_lidar_boxes():
    from perceptnet.models.perceptnet import PerceptNet, parse_class_policy

    props, fused = _proposals_and_head()
    policy = parse_class_policy({"Car": {"score": "first_stage", "box": "lidar"},
                                 "Pedestrian": {"score": "head"}}, ["Car", "Pedestrian", "Cyclist"])
    out = PerceptNet.decode_refined(None, props, fused, "geometric", class_policy=policy)
    head = torch.sigmoid(fused["cls_logits"])
    cols = torch.stack([props["class_probs"][:, 0], head[:, 1],
                        torch.sqrt(props["class_probs"][:, 2] * head[:, 2])], 1)
    assert torch.equal(out["labels"], cols.argmax(1)) and torch.allclose(out["scores"], cols.max(1).values)
    car = out["labels"] == 0
    assert torch.equal(out["boxes"][car], props["boxes"][car])            # LiDAR box for cars


def test_no_camera_can_pass_every_proposal_through():
    from perceptnet.models.perceptnet import PerceptNet

    props, fused = _proposals_and_head()
    net = PerceptNet.__new__(PerceptNet)
    net.class_policy, net.no_camera, net.score_fusion = None, "lidar", "geometric"
    out = net.decode_refined(props, fused, camera_used=False)
    assert all(torch.equal(out[k], props[k]) for k in ("boxes", "scores", "labels"))
    net.no_camera = "head"
    assert not torch.equal(net.decode_refined(props, fused, camera_used=False)["boxes"], props["boxes"])


def test_the_tracker_takes_the_plain_rescoring_only_for_its_classes():
    from perceptnet.models.perceptnet import PerceptNet, parse_class_policy, parse_tracker_input

    classes = ["Car", "Pedestrian", "Cyclist"]
    props, fused = _proposals_and_head(n=60)
    net = PerceptNet.__new__(PerceptNet)
    net.class_policy = parse_class_policy({c: "passthrough" for c in classes}, classes)
    net.no_camera, net.score_fusion, net.tracker_input = "head", "geometric", None
    published = net.decode_refined(props, fused, camera_used=True)
    out = {**published, **fused, "proposals": props, "camera_used": True}
    assert net.tracker_detections(out)["scores"] is out["scores"]          # no tracker input: the detections

    net.tracker_input = parse_tracker_input({"Pedestrian": "plain", "Car": "detections"}, classes)
    assert net.tracker_input == {1: "plain"}
    trk = net.tracker_detections(out)
    plain = PerceptNet.decode_refined(None, props, fused, "geometric", class_policy=None)
    live = trk["scores"] >= 0                                              # what a score threshold keeps
    for c in range(3):
        src = plain if c == 1 else published
        mine = live & (trk["labels"] == c)
        want = src["labels"] == c
        assert torch.equal(trk["boxes"][mine], src["boxes"][want])
        assert torch.equal(trk["scores"][mine], src["scores"][want].float())
    assert len(trk["scores"]) == 2 * len(props["scores"])                  # nothing indexed on the device

    assert torch.equal(net.tracker_detections({**out, "camera_used": False})["scores"], out["scores"])
    with pytest.raises(ValueError):
        parse_tracker_input({"Pedestrian": "geometric"}, classes)
    with pytest.raises(KeyError):
        parse_tracker_input({"Truck": "plain"}, classes)
    assert parse_tracker_input({"Car": "detections"}, classes) is None


def test_class_policy_validation():
    from perceptnet.models.perceptnet import parse_class_policy

    classes = ["Car", "Pedestrian", "Cyclist"]
    assert parse_class_policy(None, classes) is None
    with pytest.raises(KeyError):
        parse_class_policy({"Truck": "passthrough"}, classes)
    with pytest.raises(ValueError):
        parse_class_policy({"Car": {"score": "max"}}, classes)
    with pytest.raises(ValueError):
        parse_class_policy({"Car": {"box": "refined", "nms": 0.5}}, classes)


def test_policy_selection_on_synthetic_caches(tmp_path):
    """scripts/select_fusion_policy.py: a head that only hurts cyclists gets them passed through."""
    import importlib.util
    import json
    from pathlib import Path

    from perceptnet.data.kitti_dataset import KITTIDataset

    fixture = Path(__file__).parent / "fixtures" / "mini_kitti"
    data = KITTIDataset(fixture, load_image=False)
    g = torch.Generator().manual_seed(0)
    frames = []
    for i in range(len(data)):
        s = data[i]
        boxes, labels = s["boxes_3d"], s["labels"]
        n = len(boxes)
        first = torch.full((n, 3), 0.05)
        first[torch.arange(n), labels] = 0.6                                  # LiDAR: right class
        logits = torch.full((n, 3), -3.0)
        logits[torch.arange(n), labels] = 3.0
        cyc = labels == 2
        logits[cyc] = torch.tensor([3.0, -3.0, -3.0])                         # the head calls cyclists cars
        refine = 0.01 * torch.randn(n, 7, generator=g)
        refine[cyc, :2] = 1.0                                                 # ... and moves their boxes away
        frames.append({"frame_id": s["frame_id"], "camera_used": True, "boxes": boxes, "labels": labels,
                       "scores": first.max(1).values, "class_probs": first, "cls_logits": logits,
                       "box_refine": refine})
    cache = tmp_path / "cache"
    cache.mkdir()
    torch.save({"scenario": "full", "classes": ("Car", "Pedestrian", "Cyclist"), "frames": frames}, cache / "full.pt")
    spec = importlib.util.spec_from_file_location(
        "select_fusion_policy", Path(__file__).resolve().parent.parent / "scripts" / "select_fusion_policy.py")
    sel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sel)
    sel.main(["--cache", str(cache), "--data-root", str(fixture)])
    report = json.loads((cache / "policy.json").read_text())
    assert report["chosen"]["Cyclist"] == "passthrough"
    final = report["chosen_policy_scores"]["full"]
    assert final["fusion"]["Cyclist"] == final["lidar_only"]["Cyclist"]      # exactly LiDAR-only

    # two seeds: the rule runs on their mean AP, and each seed's scores are reported
    cache2 = tmp_path / "cache_s1"
    cache2.mkdir()
    frames2 = [{**f, "box_refine": f["box_refine"] * 0.5} for f in frames]
    torch.save({"scenario": "full", "classes": ("Car", "Pedestrian", "Cyclist"), "frames": frames2}, cache2 / "full.pt")
    sel.main(["--cache", str(cache), str(cache2), "--data-root", str(fixture)])
    report2 = json.loads((tmp_path / "policy.json").read_text())
    assert report2["chosen"]["Cyclist"] == "passthrough" and len(report2["per_seed"]) == 2
    full2 = report2["chosen_policy_scores"]["full"]
    seeds_ap = [s["Car"] for s in full2["fusion_per_seed"]]
    assert full2["fusion"]["Car"] == pytest.approx(sum(seeds_ap) / 2)


def test_second_stage_warm_up_reaches_roialign_and_the_head():
    # an end-to-end LiDAR engine keeps its own score threshold, so a synthetic scan gives no
    # proposals; the node warms the second stage up on synthetic ones instead
    calls = []

    class StubCamera:
        def features_from_tensor(self, image):
            calls.append(tuple(image.shape))
            return {"p3": torch.zeros(1, 64, 47, 156)}

    net = PerceptNet(PointPillars(small_cfg()).eval(), fusion_head=ROIFusionHead().eval(), camera_branch=StubCamera())
    head_calls = []
    net.fusion.register_forward_hook(lambda m, i, o: head_calls.append(len(i[0])))
    net.warm_up_second_stage(torch.zeros(3, 375, 1242), make_calib(), (375, 1242))
    assert calls == [(3, 375, 1242)] and head_calls == [8]
    PerceptNet(PointPillars(small_cfg()).eval()).warm_up_second_stage(torch.zeros(3, 375, 1242), make_calib(), (375, 1242))


def test_a_policy_chosen_on_dev_travels_with_its_head(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    import yaml

    from perceptnet.models.builder import build_fusion_head, build_lidar, build_perceptnet
    from perceptnet.training import save_checkpoint

    repo = Path(__file__).resolve().parent.parent
    lcfg = yaml.safe_load((repo / "configs" / "kitti_pointpillars.yaml").read_text())
    fcfg = yaml.safe_load((repo / "configs" / "fusion.yaml").read_text())
    head = build_fusion_head(fcfg, build_lidar(lcfg, None, "cpu").backbone.out_channels, 64)
    ckpt = tmp_path / "A3-fh-h1p3-core-s0" / "fusion_head.pth"
    save_checkpoint(ckpt, head, extra={"camera": False, "image_channels": 64})
    plain = build_perceptnet(lcfg, fcfg, None, ckpt, use_camera=False)
    assert plain.class_policy is None and plain.no_camera == "head"       # no policy recorded: as v1.0.0

    report = tmp_path / "policy.json"
    report.write_text(json.dumps({"chosen": {"Car": "passthrough", "Pedestrian": "passthrough", "Cyclist": "geometric"},
                                  "no_camera": "lidar", "seeds": ["/scratch/someone/runs/A3-fh-h1p3-core-s0"]}))
    spec = importlib.util.spec_from_file_location("set_fusion_policy", repo / "scripts" / "set_fusion_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--policy", str(report), "--checkpoint", str(ckpt)])
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert all(torch.equal(saved["model"][k], v) for k, v in head.state_dict().items())   # weights untouched
    assert saved["extra"]["class_policy_source"]["chosen_on"] == ["A3-fh-h1p3-core-s0"]  # names, no user paths

    net = build_perceptnet(lcfg, fcfg, None, ckpt, use_camera=False)
    assert net.class_policy == {0: "passthrough", 1: "passthrough", 2: {"score": "geometric", "box": "refined"}}
    assert net.no_camera == "lidar" and net.class_policy_source["report"] == "policy.json"
    fcfg["fusion"]["class_policy"] = {}                                    # the config can force the plain scoring
    assert build_perceptnet(lcfg, fcfg, None, ckpt, use_camera=False).class_policy is None
    fcfg["fusion"]["class_policy"] = {"Car": "passthrough"}               # ... or name another policy
    assert build_perceptnet(lcfg, fcfg, None, ckpt, use_camera=False).class_policy == {0: "passthrough"}

    # a decision outside the dev selection: changed with its reason, and it travels too
    mod.main(["--checkpoint", str(ckpt), "--set", "Cyclist=passthrough", "--tracker-input", "Pedestrian=plain",
              "--reason", "val reversal; tracker input from the tuning sequences"])
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)["extra"]
    assert saved["class_policy"] == {"Car": "passthrough", "Pedestrian": "passthrough", "Cyclist": "passthrough"}
    assert saved["class_policy_source"]["report"] == "policy.json"          # the dev choice stays on record
    assert saved["class_policy_source"]["changes"][0]["set"] == ["Cyclist=passthrough"]
    fcfg["fusion"]["class_policy"] = None
    net = build_perceptnet(lcfg, fcfg, None, ckpt, use_camera=False)
    assert net.class_policy == {0: "passthrough", 1: "passthrough", 2: "passthrough"}
    assert net.tracker_input == {1: "plain"} and "reason" in net.tracker_input_source
    fcfg["fusion"]["tracker_input"] = {}                                    # the config can turn it off
    assert build_perceptnet(lcfg, fcfg, None, ckpt, use_camera=False).tracker_input is None
    with pytest.raises(SystemExit):
        mod.main(["--checkpoint", str(ckpt), "--set", "Car=geometric"])    # a decision needs its reason


def test_cross_fitting_never_gives_a_frame_the_camera_that_trained_on_it():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("train_fusion", Path(__file__).resolve().parent.parent / "scripts" /
                                                  "train_fusion.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    folds, cams = [["000001", "000002"], ["000003"]], ["camera trained on fold 0", "camera trained on fold 1"]
    route = mod.fold_cameras(folds, cams, ["000001", "000002", "000003"])
    assert route == {"000001": cams[1], "000002": cams[1], "000003": cams[0]}
    with pytest.raises(ValueError, match="neither fold"):
        mod.fold_cameras(folds, cams, ["000001", "000004"])
    with pytest.raises(ValueError, match="both folds"):
        mod.fold_cameras([["000001"], ["000001"]], cams, ["000001"])


def test_policy_selection_with_the_bootstrap_rule(tmp_path):
    """With --mapping a preset needs a drive-level interval above zero: no gain, no preset."""
    import importlib.util
    import json
    from pathlib import Path

    from perceptnet.data.kitti_dataset import KITTIDataset

    fixture = Path(__file__).parent / "fixtures" / "mini_kitti"
    data = KITTIDataset(fixture, load_image=False)
    frames = []
    for i in range(len(data)):
        s = data[i]
        boxes, labels = s["boxes_3d"], s["labels"]
        n = len(boxes)
        first = torch.full((n, 3), 0.05)
        first[torch.arange(n), labels] = 0.6
        logits = torch.full((n, 3), -3.0)
        logits[torch.arange(n), labels] = 3.0                               # the head agrees: no AP to gain
        frames.append({"frame_id": s["frame_id"], "camera_used": True, "boxes": boxes, "labels": labels,
                       "scores": first.max(1).values, "class_probs": first, "cls_logits": logits,
                       "box_refine": torch.zeros(n, 7)})
    cache = tmp_path / "cache"
    cache.mkdir()
    torch.save({"scenario": "full", "classes": ("Car", "Pedestrian", "Cyclist"), "frames": frames}, cache / "full.pt")
    mapping = tmp_path / "mapping"
    mapping.mkdir()
    n_ids = max(int(f["frame_id"]) for f in frames) + 1
    (mapping / "train_mapping.txt").write_text("".join(f"2011_09_26 2011_09_26_drive_{i:04d}_sync {i:010d}\n"
                                                       for i in range(n_ids)))
    (mapping / "train_rand.txt").write_text(",".join(str(i + 1) for i in range(n_ids)))
    spec = importlib.util.spec_from_file_location(
        "select_fusion_policy", Path(__file__).resolve().parent.parent / "scripts" / "select_fusion_policy.py")
    sel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sel)
    sel.main(["--cache", str(cache), "--data-root", str(fixture), "--mapping", str(mapping), "--resamples", "50"])
    report = json.loads((cache / "policy.json").read_text())
    assert report["bootstrap"]                                                # tested where a preset qualified
    for c, b in report["bootstrap"].items():
        assert b["ci_low"] <= 0 and report["chosen"][c] == "passthrough"
