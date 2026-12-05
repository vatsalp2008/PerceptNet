"""The recipe-parity bundle (ADR-002, phase A1): each switch does what it says, and its default
keeps the first models' behaviour."""

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from perceptnet.data.augmentation import AugmentationPipeline
from perceptnet.data.gt_sampling import GTSampler
from perceptnet.data.road_plane import fit_road_plane, ground_height, load_road_planes, save_road_planes
from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig
from perceptnet.models.losses import PointPillarsLoss, sigmoid_focal_loss


def tiny_db(tmp_path, boxes):
    """A GT database of Car objects at the given boxes, 50 points each."""
    db = tmp_path / "db"
    db.mkdir()
    infos = []
    rng = np.random.default_rng(0)
    for i, b in enumerate(boxes):
        pts = np.c_[rng.uniform(-0.5, 0.5, (50, 3)) * np.array(b[3:6]), np.ones(50)].astype(np.float32)
        pts.tofile(db / f"{i}.bin")
        infos.append({"name": "Car", "path": f"{i}.bin", "frame_id": f"{i:06d}", "box": np.array(b, float),
                      "num_points": 50, "difficulty": 0})
    with open(tmp_path / "dbinfos.pkl", "wb") as f:
        pickle.dump({"db_dir": str(db), "infos": {"Car": infos}}, f)
    return tmp_path / "dbinfos.pkl"


def scene():
    pts = np.c_[np.random.default_rng(1).uniform(0, 40, (500, 2)), np.full(500, -1.7), np.ones(500)]
    return pts.astype(np.float32), np.array([[20.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0]]), np.array([0])


def test_limit_whole_scene_counts_existing_objects_only_when_on(tmp_path):
    info = tiny_db(tmp_path, [[30.0 + 6 * i, 10.0, -1.0, 3.9, 1.6, 1.56, 0.0] for i in range(3)])
    pts, boxes, labels = scene()
    capped = GTSampler(info, ("Car",), {"Car": 2}, seed=0, limit_whole_scene=True)
    always = GTSampler(info, ("Car",), {"Car": 2}, seed=0, limit_whole_scene=False)
    assert len(capped(pts, boxes, labels)[1]) == 2                 # 1 existing + 1 pasted
    assert len(always(pts, boxes, labels)[1]) == 3                 # 1 existing + 2 pasted


def test_drop_both_removes_every_overlapping_candidate(tmp_path):
    info = tiny_db(tmp_path, [[30.0, 10.0, -1.0, 3.9, 1.6, 1.56, 0.0], [30.5, 10.0, -1.0, 3.9, 1.6, 1.56, 0.0]])
    pts, boxes, labels = scene()
    keep = GTSampler(info, ("Car",), {"Car": 2}, seed=0, limit_whole_scene=False, collision="keep_first")
    drop = GTSampler(info, ("Car",), {"Car": 2}, seed=0, limit_whole_scene=False, collision="drop_both")
    assert len(keep(pts, boxes, labels)[1]) == 2 and len(drop(pts, boxes, labels)[1]) == 1
    with pytest.raises(ValueError):
        GTSampler(info, ("Car",), {"Car": 2}, collision="nope")


def test_road_plane_fit_recovers_a_tilted_ground_among_outliers():
    rng = np.random.default_rng(0)
    xy = rng.uniform([0, -20], [40, 20], (3000, 2))
    z = 0.01 * xy[:, 0] - 0.02 * xy[:, 1] - 1.73 + rng.normal(0, 0.02, len(xy))
    outliers = np.c_[rng.uniform([0, -20], [40, 20], (2000, 2)), rng.uniform(-3.0, -1.25, 2000)]
    cloud = np.r_[np.c_[xy, z], outliers]
    plane = fit_road_plane(np.c_[cloud, np.ones(len(cloud))], np.random.default_rng(1))
    assert np.allclose(plane, [0.01, -0.02, -1.73], atol=0.01)
    assert fit_road_plane(np.zeros((10, 4)), np.random.default_rng(0)) is None       # too few points


def test_pasted_objects_stand_on_the_target_frame_road(tmp_path):
    info = tiny_db(tmp_path, [[30.0, 10.0, -0.5, 3.9, 1.6, 1.56, 0.0]])     # floats 0.5 m too high
    pts, boxes, labels = scene()
    plane = np.array([0.0, 0.0, -1.9])
    s = GTSampler(info, ("Car",), {"Car": 1}, seed=0, limit_whole_scene=False, use_road_plane=True)
    out_pts, out_boxes, _ = s(pts, boxes, labels, plane=plane)
    pasted = out_boxes[-1]
    assert pasted[2] - pasted[5] / 2 == pytest.approx(-1.9)                 # bottom on the road
    obj = out_pts[len(out_pts) - 50:]
    assert obj[:, 2].mean() == pytest.approx(pasted[2], abs=0.05)          # points moved with it
    unchanged = GTSampler(info, ("Car",), {"Car": 1}, seed=0, limit_whole_scene=False)
    assert unchanged(pts, boxes, labels, plane=plane)[1][-1][2] == pytest.approx(-0.5)   # switch off


def test_road_planes_round_trip_through_the_cache(tmp_path):
    save_road_planes(tmp_path / "p.npz", {"000001": np.array([0.0, 0.1, -1.7]), "000002": None})
    planes = load_road_planes(tmp_path / "p.npz")
    assert list(planes) == ["000001"] and ground_height(planes["000001"], 0.0, 1.0) == pytest.approx(-1.6)


def small_model(mode):
    torch.manual_seed(0)
    cfg = PointPillarsConfig(pc_range=(0.0, -12.8, -3.0, 25.6, 12.8, 1.0), pfn_batch_norm=mode,
                             backbone_layer_nums=(1, 1, 1), max_points_per_pillar=8, max_pillars=500)
    return PointPillars(cfg)


def clouds():
    g = torch.Generator().manual_seed(0)
    return [torch.cat([torch.rand(400, 2, generator=g) * torch.tensor([25.0, 25.0]) - torch.tensor([0.0, 12.5]),
                       torch.rand(400, 1, generator=g) * 2 - 2, torch.rand(400, 1, generator=g)], 1)
            for _ in range(2)]


def test_batch_norm_over_the_batch_changes_training_only():
    frame, batch = small_model("frame"), small_model("batch")
    batch.load_state_dict(frame.state_dict())
    pts = clouds()
    frame.eval(), batch.eval()
    with torch.no_grad():
        assert torch.allclose(frame.pseudo_image(pts), batch.pseudo_image(pts), atol=1e-6)   # eval: identical
    frame.train(), batch.train()
    with torch.no_grad():
        assert not torch.allclose(frame.pseudo_image(pts), batch.pseudo_image(pts), atol=1e-4)


def test_per_frame_normalization_matches_openpcdet_on_a_two_frame_batch():
    torch.manual_seed(0)
    anchors, classes = 6, 3
    cls = torch.randn(2 * anchors, classes)
    box, dirs = torch.randn(2 * anchors, 7), torch.randn(2 * anchors, 2)
    targets = torch.tensor([0, -1, -1, -1, -2, -1, 1, 2, 2, -1, -1, -1])     # frame 0: 1 positive, frame 1: 3
    box_t, dir_t = torch.randn(2 * anchors, 7), torch.randint(0, 2, (2 * anchors,))
    out = PointPillarsLoss(normalize="frame", sin_difference=False)(cls, box, dirs, targets, box_t, dir_t, batch_size=2)
    expected = 0.0
    for f in range(2):                                                       # OpenPCDet: per frame, then / B
        sl = slice(f * anchors, (f + 1) * anchors)
        t = targets[sl]
        onehot = torch.zeros(anchors, classes)
        onehot[(t >= 0).nonzero(as_tuple=True)[0], t[t >= 0]] = 1
        valid = t > -2
        expected += sigmoid_focal_loss(cls[sl][valid], onehot[valid], reduction="sum") / max(1, int((t >= 0).sum()))
    assert out["cls_loss"].item() == pytest.approx(expected.item() / 2, rel=1e-5)
    batch = PointPillarsLoss(normalize="batch", sin_difference=False)(cls, box, dirs, targets, box_t, dir_t)
    assert batch["cls_loss"].item() != pytest.approx(out["cls_loss"].item())   # the two really differ
    with pytest.raises(ValueError):
        PointPillarsLoss(normalize="anchor")


def test_shuffling_points_only_reorders_them():
    pts = np.random.default_rng(0).random((100, 4))
    boxes = np.zeros((0, 7))
    plain = AugmentationPipeline(flip_prob=0.0, rot_range=(0, 0), scale_range=(1, 1))
    shuffled = AugmentationPipeline(flip_prob=0.0, rot_range=(0, 0), scale_range=(1, 1), shuffle_points=True)
    a, _ = plain(pts, boxes, rng=np.random.default_rng(1))
    b, _ = shuffled(pts, boxes, rng=np.random.default_rng(1))
    assert np.array_equal(a, pts) and not np.array_equal(b, pts)
    assert np.array_equal(np.sort(b, axis=0), np.sort(pts, axis=0))


def test_ignored_objects_turn_their_background_anchors_into_ignore():
    from perceptnet.models.target_assigner import AnchorTargetAssigner

    anchors = torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0], [10.2, 0, -1, 3.9, 1.6, 1.56, 0],
                            [30.0, 0, -1, 3.9, 1.6, 1.56, 0], [50.0, 0, -1, 3.9, 1.6, 1.56, 0]])
    gt = torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0]])
    ignored = torch.tensor([[30.0, 0, -1, 3.9, 1.6, 1.56, 0], [10.0, 0, -1, 3.9, 1.6, 1.56, 0]])
    a = AnchorTargetAssigner()
    plain = a.assign(anchors, gt, torch.tensor([0]))["cls_targets"]
    out = a.assign(anchors, gt, torch.tensor([0]), ignore_boxes=ignored, ignore_labels=torch.tensor([0, 0]))
    assert plain.tolist() == [0, 0, -1, -1]
    assert out["cls_targets"].tolist() == [0, 0, -2, -1]                  # positives stay, far anchor stays
    empty = a.assign(anchors, torch.zeros((0, 7)), torch.zeros(0), ignore_boxes=ignored[:1],
                     ignore_labels=torch.tensor([0]))
    assert empty["cls_targets"].tolist() == [-1, -1, -2, -1]


def test_pd_safe_dropout_moves_thinned_objects_to_ignore():
    from perceptnet.data.gt_sampling import points_in_boxes, thinned_below
    from perceptnet.data.kitti_dataset import KITTIDataset

    assert thinned_below([5, 5, 5], [10, 3, 10], [2, 2, 6]).tolist() == [True, False, False]
    fixture = Path(__file__).parent / "fixtures" / "mini_kitti"
    aug = {"flip_prob": 0.0, "rot_range": (0, 0), "scale_range": (1, 1),
           "point_dropout_prob": 1.0, "point_dropout_max": 0.999}
    safe = KITTIDataset(fixture, load_image=False, augment=True, augment_cfg=aug,
                        ignore_thinned={"Car": 40, "Pedestrian": 40, "Cyclist": 40})
    plain = KITTIDataset(fixture, load_image=False, augment=True, augment_cfg=aug)
    seen = 0
    for epoch in range(12):
        s, p = safe[(epoch, 0)], plain[(epoch, 0)]
        assert len(s["boxes_3d"]) + len(s["ignore_boxes"]) == len(p["boxes_3d"])     # nothing lost
        if len(s["ignore_boxes"]):
            seen += 1
            inside = points_in_boxes(s["points"].numpy()[:, :3], s["ignore_boxes"].numpy()).sum(0)
            assert (inside < 40).all()                                     # ignored ones really are thin
    assert seen                                                            # heavy dropout thinned some
