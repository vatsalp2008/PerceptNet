"""GT-database sampling: extraction, collision-free pasting, background removal."""

from pathlib import Path

import numpy as np
import pytest
import torch

from perceptnet.data.gt_sampling import GTSampler, build_gt_database, kitti_difficulty, points_in_boxes
from perceptnet.data.kitti_dataset import KITTIDataset, worker_init_fn
from perceptnet.geometry.iou import iou_bev

FIXTURE = Path(__file__).parent / "fixtures" / "mini_kitti"


def test_points_in_rotated_box():
    box = np.array([[0.0, 0, 0, 4.0, 2.0, 2.0, np.pi / 2]])      # long axis along y after rotation
    pts = np.array([[0.0, 1.9, 0.0], [1.9, 0.0, 0.0], [0.0, 0.0, 1.1]])
    assert points_in_boxes(pts, box)[:, 0].tolist() == [True, False, False]


def test_kitti_difficulty_levels():
    assert kitti_difficulty(50, 0, 0.0) == 0
    assert kitti_difficulty(30, 1, 0.2) == 1
    assert kitti_difficulty(30, 2, 0.4) == 2
    assert kitti_difficulty(20, 0, 0.0) == -1


@pytest.fixture()
def db(tmp_path):
    ds = KITTIDataset(FIXTURE, load_image=False)
    infos = build_gt_database(ds, tmp_path / "gt_database", tmp_path / "dbinfos.pkl", log_every=0)
    return tmp_path / "dbinfos.pkl", infos


def test_database_extracts_every_object(db):
    _, infos = db
    assert {k: len(v) for k, v in infos.items()} == {"Car": 3, "Pedestrian": 1, "Cyclist": 1}
    # the fixture scatters each object's 120 points in an *unrotated* volume, so rotated
    # boxes (the cyclist) keep fewer of them; real KITTI objects are unaffected
    assert all(i["num_points"] >= 30 for v in infos.values() for i in v)


def test_sampler_pastes_without_collisions_and_clears_background(db):
    info, _ = db
    ds = KITTIDataset(FIXTURE, load_image=False)
    s = ds[0]
    sampler = GTSampler(info, ds.classes, {"Car": 5, "Pedestrian": 3, "Cyclist": 3}, seed=0)
    pts, boxes, labels = sampler(s["points"].numpy(), s["boxes_3d"].numpy(), s["labels"].numpy())
    assert len(boxes) > len(s["boxes_3d"]) and len(labels) == len(boxes)
    assert 2 in labels.tolist()                                              # the cyclist got pasted
    iou = iou_bev(boxes, boxes)
    np.fill_diagonal(iou, 0)
    assert iou.max() == 0                                                    # no overlapping boxes
    new = boxes[len(s["boxes_3d"]):]
    inside = points_in_boxes(pts[:, :3], new)
    assert inside.any(axis=0).all()                                          # each paste has points
    assert pts.dtype == np.float32 and pts.shape[1] == 4


def test_dataset_applies_sampler_only_when_augmenting(db):
    info, _ = db
    sampler = GTSampler(info, ("Car", "Pedestrian", "Cyclist"), {"Cyclist": 3}, seed=0)
    aug = KITTIDataset(FIXTURE, load_image=False, augment=True, gt_sampler=sampler)
    plain = KITTIDataset(FIXTURE, load_image=False, augment=False, gt_sampler=sampler)
    assert len(aug[0]["boxes_3d"]) == 4 and len(plain[0]["boxes_3d"]) == 3


def test_worker_reseed_changes_augmentation_stream():
    ds = KITTIDataset(FIXTURE, load_image=False, augment=True)
    ds.reseed(1)
    a = ds[0]["boxes_3d"]
    ds.reseed(2)
    b = ds[0]["boxes_3d"]
    ds.reseed(1)
    c = ds[0]["boxes_3d"]
    assert not torch.allclose(a, b) and torch.allclose(a, c)
    worker_init_fn(0)                                                        # no-op outside workers


def test_sampler_never_pastes_over_avoided_boxes(db):
    info, _ = db
    ds = KITTIDataset(FIXTURE, load_image=False)
    s = ds[0]
    args = (s["points"].numpy(), s["boxes_3d"].numpy(), s["labels"].numpy())
    sampler = GTSampler(info, ds.classes, {"Car": 5, "Pedestrian": 3, "Cyclist": 3}, seed=0)
    _, free, _ = sampler(*args)
    spots = free[len(s["boxes_3d"]):]                    # where it pastes when nothing is avoided
    assert len(spots)
    sampler.reseed(0)                                    # same draws, but those spots are now taken
    _, boxes, _ = sampler(*args, avoid=spots)
    pasted = boxes[len(s["boxes_3d"]):]
    assert len(pasted) < len(spots)
    assert len(pasted) == 0 or iou_bev(pasted, spots).max() == 0


def test_dataset_passes_non_target_objects_to_the_sampler(tmp_path):
    import shutil

    root = tmp_path / "kitti"
    shutil.copytree(FIXTURE, root)
    label = root / "training" / "label_2" / "000000.txt"
    van = "Van 0.00 0 -1.57 600.0 170.0 700.0 230.0 2.00 1.90 4.50 2.00 1.70 25.00 -1.57"
    label.write_text(label.read_text().rstrip("\n") + "\n" + van + "\n")
    ds = KITTIDataset(root, load_image=False)
    calib = ds.get_calib("000000")
    other = ds.get_other_boxes_lidar("000000", calib)
    assert other.shape == (1, 7)
    np.testing.assert_allclose(other[0, 3:6], [4.5, 1.9, 2.0])      # l, w, h of the van
    assert len(ds[0]["boxes_3d"]) == 3                               # still not a training target

    seen = {}

    def spy(points, boxes, labels, avoid=None):
        seen["avoid"] = avoid
        return points, boxes, labels

    KITTIDataset(root, load_image=False, augment=True, gt_sampler=spy)[0]
    np.testing.assert_allclose(seen["avoid"], other)
