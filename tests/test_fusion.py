"""Fusion tests: ROI projection geometry, ROIAlign, modality dropout, wrapper wiring."""

import numpy as np
import torch

from perceptnet.data.calibration import Calibration
from perceptnet.models.fusion import (
    ROIFusionHead,
    boxes_lidar_to_image_rois,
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
    import warnings

    from perceptnet.models.builder import resolve_camera_weights

    best = tmp_path / "best.pt"
    best.write_bytes(b"")
    assert resolve_camera_weights("yolov8n.pt", None) == "yolov8n.pt"
    assert resolve_camera_weights(None, "yolov8m.pt") == "yolov8m.pt"            # ultralytics model name
    assert resolve_camera_weights(None, str(best)) == str(best)                  # trained-with weights
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert resolve_camera_weights(None, "/nonexistent/run/best.pt") is None
        assert resolve_camera_weights("yolov8m.pt", str(best)) == "yolov8m.pt"   # explicit wins, but warns
    assert len(w) == 2
