"""Direction classifier, sin-difference loss, anchor bookkeeping, NMS and decoding."""

import math

import numpy as np
import pytest
import torch

from perceptnet.models.lidar_branch import (
    AnchorHead,
    PointPillars,
    PointPillarsConfig,
    anchor_class_ids,
    apply_direction,
    direction_targets,
    feature_map_size,
    generate_anchors,
    limit_period,
)
from perceptnet.models.losses import PointPillarsLoss, add_sin_difference
from perceptnet.models.postprocess import bev_standup_boxes, decode_detections, nms_bev
from perceptnet.models.target_assigner import AnchorTargetAssigner, encode_box_residuals


def small_cfg():
    return PointPillarsConfig(pc_range=(0.0, -8.0, -3.0, 11.2, 8.0, 1.0))


def box(x, y=0.0, heading=0.0, dims=(3.9, 1.6, 1.56)):
    return [x, y, -1.0, *dims, heading]


# --------------------------------------------------------------------------- #
# Heading / direction
# --------------------------------------------------------------------------- #
def test_limit_period_range():
    v = torch.linspace(-20, 20, 401)
    out = limit_period(v, 0.5, 2 * math.pi)
    assert out.min() >= -math.pi - 1e-6 and out.max() < math.pi + 1e-6
    assert torch.allclose(torch.sin(out), torch.sin(v), atol=1e-5)


def test_direction_classifier_resolves_half_turn():
    """A box regressed facing backward is flipped back by the direction bin."""
    torch.manual_seed(0)
    true = (torch.rand(200) * 2 - 1) * math.pi
    flipped = true + math.pi * torch.randint(0, 2, (200,)).float()     # axis right, maybe wrong way
    boxes = torch.zeros(200, 7)
    boxes[:, 6] = flipped
    logits = torch.nn.functional.one_hot(direction_targets(true), 2).float() * 10
    out = apply_direction(boxes, logits)
    err = limit_period(out[:, 6] - true, 0.5, 2 * math.pi)
    assert err.abs().max() < 1e-4
    assert out[:, 6].min() >= -math.pi - 1e-6 and out[:, 6].max() < math.pi + 1e-6


def test_sin_difference_ignores_pi_flip_but_not_quarter_turn():
    pred = torch.tensor([[0.0, 0, 0, 0, 0, 0, 0.3 + math.pi]])
    target = torch.tensor([[0.0, 0, 0, 0, 0, 0, 0.3]])
    p, t = add_sin_difference(pred, target)
    assert torch.allclose(p, t, atol=1e-6)
    p2, t2 = add_sin_difference(pred - torch.tensor([[0, 0, 0, 0, 0, 0, math.pi / 2]]), target)
    assert not torch.allclose(p2, t2, atol=1e-3)


def test_feature_map_size_matches_model():
    cfg = small_cfg()
    model = PointPillars(cfg).eval()
    out = model([torch.rand(300, 4) * torch.tensor([11.0, 16.0, 3.0, 1.0]) - torch.tensor([0.0, 8.0, 3.0, 0.0])])
    assert tuple(out["cls_preds"].shape[-2:]) == feature_map_size(cfg)


def test_anchor_class_ids_follow_anchor_sizes():
    cfg = small_cfg()
    anchors = generate_anchors(4, 5, cfg)
    ids = anchor_class_ids(4, 5, cfg)
    assert len(ids) == len(anchors)
    for c, size in enumerate(cfg.anchor_sizes):
        assert torch.allclose(anchors[ids == c][:, 3:6], torch.tensor(size).expand(int((ids == c).sum()), 3))


def test_anchor_head_prior_initialization():
    head = AnchorHead(384, small_cfg())
    p = torch.sigmoid(head.conv_cls.bias)
    assert torch.allclose(p, torch.full_like(p, 0.01), atol=1e-4)


# --------------------------------------------------------------------------- #
# Class-aware assignment
# --------------------------------------------------------------------------- #
def test_class_aware_assignment_only_matches_own_class():
    car_anchor = box(10.0)
    ped_anchor = box(10.0, dims=(0.8, 0.6, 1.73))
    anchors = torch.tensor([car_anchor, ped_anchor])
    gt = torch.tensor([box(10.0, dims=(0.8, 0.6, 1.73))])          # a pedestrian
    out = AnchorTargetAssigner().assign(anchors, gt, torch.tensor([1]), anchor_classes=torch.tensor([0, 1]))
    assert out["cls_targets"][0] == -1                              # car anchor stays background
    assert out["cls_targets"][1] == 1


def test_class_thresholds_used():
    anchors = torch.tensor([box(10.0, dims=(0.8, 0.6, 1.73)), box(10.3, dims=(0.8, 0.6, 1.73))])
    gt = torch.tensor([box(10.0, dims=(0.8, 0.6, 1.73))])
    # second anchor: BEV IoU = 0.5/1.1 ~ 0.45 -> ignored with (0.6, 0.45-), positive never
    strict = AnchorTargetAssigner(class_pos_iou=[0.6, 0.6, 0.6], class_neg_iou=[0.3, 0.3, 0.3])
    out = strict.assign(anchors, gt, torch.tensor([1]), anchor_classes=torch.tensor([1, 1]))
    assert out["cls_targets"][1] == -2
    loose = AnchorTargetAssigner(class_pos_iou=[0.6, 0.4, 0.4], class_neg_iou=[0.3, 0.3, 0.3])
    out = loose.assign(anchors, gt, torch.tensor([1]), anchor_classes=torch.tensor([1, 1]))
    assert out["cls_targets"][1] == 1


def test_assigner_direction_targets_match_heading():
    anchors = torch.tensor([box(10.0, heading=0.0), box(30.0, heading=0.0)])
    gt = torch.tensor([box(10.0, heading=0.1), box(30.0, heading=0.1 + math.pi - 2 * math.pi)])
    out = AnchorTargetAssigner().assign(anchors, gt, torch.tensor([0, 0]))
    assert out["dir_targets"][0] != out["dir_targets"][1]


def test_loss_zero_for_perfect_flipped_heading_box():
    anchors = torch.tensor([box(10.0)])
    gt = torch.tensor([box(10.0, heading=math.pi - 0.2)])
    targets = AnchorTargetAssigner().assign(anchors, gt, torch.tensor([0]))
    box_pred = encode_box_residuals(gt, anchors).clone()
    box_pred[:, 6] -= math.pi                                       # right axis, wrong way
    loss = PointPillarsLoss(num_classes=3)(
        torch.tensor([[9.0, -9.0, -9.0]]), box_pred, torch.zeros(1, 2),
        targets["cls_targets"], targets["box_targets"], targets["dir_targets"])
    assert loss["box_loss"] < 1e-6


# --------------------------------------------------------------------------- #
# NMS + decoding
# --------------------------------------------------------------------------- #
def test_standup_box_of_quarter_turn_swaps_extent():
    b = torch.tensor([box(0.0, heading=math.pi / 2, dims=(4.0, 2.0, 1.5))])
    x1, y1, x2, y2 = bev_standup_boxes(b)[0].tolist()
    assert x2 - x1 == pytest.approx(2.0, abs=1e-5) and y2 - y1 == pytest.approx(4.0, abs=1e-5)


@pytest.mark.parametrize("rotated", [True, False])
def test_nms_removes_duplicates_keeps_distinct(rotated):
    boxes = torch.tensor([box(10.0), box(10.2), box(20.0)])
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = nms_bev(boxes, scores, iou_threshold=0.1 if rotated else 0.5, rotated=rotated)
    assert keep.tolist() == [0, 2]


def test_nms_per_class_keeps_overlapping_other_class():
    boxes = torch.tensor([box(10.0), box(10.2)])
    keep = nms_bev(boxes, torch.tensor([0.9, 0.8]), torch.tensor([0, 1]), 0.1, rotated=True)
    assert sorted(keep.tolist()) == [0, 1]


def test_decode_detections_threshold_sort_and_direction():
    anchors = torch.tensor([box(10.0), box(20.0), box(30.0)])
    cls = torch.tensor([[2.0, -5, -5], [-5.0, -5, -5], [4.0, -5, -5]])     # anchor 1 below threshold
    box_res = torch.zeros(3, 7)
    box_res[2, 6] = 0.1                                                    # regressed heading 0.1 ...
    wanted = torch.tensor([0.0, 0.0, 0.1 + math.pi])                       # ... but it faces backward
    dirs = torch.nn.functional.one_hot(direction_targets(wanted), 2).float() * 10
    out = decode_detections(cls, box_res, dirs, anchors, score_threshold=0.1)
    assert out["anchor_idx"].tolist() == [2, 0]
    assert out["scores"][0] > out["scores"][1]
    err = limit_period(out["boxes"][:, 6] - wanted[[2, 0]], 0.5, 2 * math.pi)
    assert err.abs().max() < 1e-4


# --------------------------------------------------------------------------- #
# Nearest-BEV IoU (assignment metric)
# --------------------------------------------------------------------------- #
def test_nearest_bev_matches_exact_for_axis_aligned_boxes():
    from perceptnet.geometry.iou import iou_bev
    from perceptnet.models.target_assigner import nearest_bev_iou

    a = np.array([box(10.0), box(10.5, 0.3), box(10.0, heading=math.pi / 2)])
    b = np.array([box(10.2, 0.1), box(11.0, heading=math.pi)])
    assert np.allclose(nearest_bev_iou(a, b), iou_bev(a, b), atol=1e-9)


def test_nearest_bev_snaps_heading():
    from perceptnet.models.target_assigner import nearest_bev_boxes

    near_90 = nearest_bev_boxes(np.array([box(0.0, heading=math.radians(80), dims=(4.0, 2.0, 1.5))]))[0]
    near_0 = nearest_bev_boxes(np.array([box(0.0, heading=math.radians(-170), dims=(4.0, 2.0, 1.5))]))[0]
    assert np.allclose(near_90[2:] - near_90[:2], [2.0, 4.0]) and np.allclose(near_0[2:] - near_0[:2], [4.0, 2.0])


@pytest.mark.parametrize("mode", ["nearest", "rotated"])
def test_assigner_modes_agree_on_axis_aligned_scene(mode):
    anchors = torch.tensor([box(10.0), box(10.3), box(30.0), box(10.0, heading=math.pi / 2)])
    gt = torch.tensor([box(10.0)])
    out = AnchorTargetAssigner(iou_mode=mode).assign(anchors, gt, torch.tensor([0]))
    assert out["cls_targets"].tolist() == [0, 0, -1, -1]


# --------------------------------------------------------------------------- #
# Deterministic ties (ADR-010: the TensorRT plugins must reproduce these exactly)
# --------------------------------------------------------------------------- #
def test_equal_scores_at_the_candidate_cut_keep_the_lowest_anchors():
    import torch

    from perceptnet.models.postprocess import decode_detections

    n = 50
    cls = torch.full((n, 1), -10.0)
    cls[[3, 7, 11, 19, 23, 31], 0] = 2.0                           # six candidates, one score
    anchors = torch.zeros(n, 7)
    anchors[:, 0] = torch.arange(n, dtype=torch.float32) * 10.0    # far apart: NMS keeps them all
    anchors[:, 3:6] = 1.0
    det = decode_detections(cls, torch.zeros(n, 7), None, anchors, score_threshold=0.5, nms_pre=4,
                            nms_iou=0.01, max_detections=10)
    assert det["anchor_idx"].tolist() == [3, 7, 11, 19]


def test_nms_keeps_the_earlier_of_two_equal_overlapping_boxes():
    import torch

    from perceptnet.models.postprocess import nms_bev

    boxes = torch.tensor([[0.0, 0, 0, 4, 2, 1.5, 0], [0.2, 0, 0, 4, 2, 1.5, 0], [0.1, 0, 0, 4, 2, 1.5, 0]])
    scores = torch.tensor([0.7, 0.9, 0.9])
    assert nms_bev(boxes, scores, iou_threshold=0.1, rotated=True).tolist() == [1]
    assert nms_bev(boxes[[0, 2, 1]], scores[[0, 2, 1]], iou_threshold=0.1, rotated=True).tolist() == [1]
    labels = torch.tensor([0, 1, 1])
    assert nms_bev(boxes, scores, labels, iou_threshold=0.1, rotated=True).tolist() == [1, 0]


def test_pillar_cap_keeps_the_densest_then_the_lowest_cells():
    import torch

    from perceptnet.models.lidar_branch import PointPillarsConfig, points_to_pillars

    cfg = PointPillarsConfig(pc_range=(0.0, 0.0, -3.0, 1.6, 1.6, 1.0), voxel_size=(0.16, 0.16, 4.0),
                             max_points_per_pillar=4, max_pillars=3)
    nx = cfg.grid_size[0]
    cells = [(0, 9), (1, 2), (2, 2), (3, 7), (4, 4), (5, 1), (6, 6), (7, 3)]      # (iy, ix), 8 pillars
    counts = [2, 3, 3, 1, 3, 2, 3, 5]
    pts = []
    for (iy, ix), c in zip(cells, counts):
        pts += [[(ix + 0.5) * 0.16, (iy + 0.5) * 0.16, 0.0, 1.0]] * c
    vox, coords, num = points_to_pillars(torch.tensor(pts), cfg)
    kept = sorted((int(n), int(iy) * nx + int(ix)) for n, (iy, ix) in zip(num, coords))
    # 3 kept: the 5-point pillar (capped at 4), then two of the four 3-point ones: the lowest cells
    assert kept == sorted([(4, 7 * nx + 3), (3, 1 * nx + 2), (3, 2 * nx + 2)])
