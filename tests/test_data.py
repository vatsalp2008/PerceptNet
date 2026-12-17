"""Data-layer tests against the committed mini-KITTI fixture + augmentation."""

from pathlib import Path

import numpy as np
import pytest

from perceptnet.data.augmentation import (
    AugmentationPipeline,
    drop_points_random,
    flip_along_x,
    rotate_about_z,
    scale_scene,
)
from perceptnet.data.kitti_dataset import (
    KITTIDataset,
    kitti_collate_fn,
    load_kitti_labels,
    load_velodyne,
)

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "mini_kitti"


def make_dataset(**kw):
    return KITTIDataset(FIXTURE_ROOT, split="training", **kw)


# --------------------------------------------------------------------------- #
# Label parsing
# --------------------------------------------------------------------------- #
def test_load_labels_excludes_dontcare():
    labels = load_kitti_labels(FIXTURE_ROOT / "training" / "label_2" / "000000.txt")
    types = [l.type for l in labels]
    assert "DontCare" not in types
    assert types == ["Car", "Car", "Pedestrian"]


def test_label_box_cam_fields():
    labels = load_kitti_labels(FIXTURE_ROOT / "training" / "label_2" / "000000.txt")
    car = labels[0]
    assert car.box_cam.shape == (7,)
    assert np.isclose(car.box_cam[3], 4.00)      # length l
    assert car.height_px == pytest.approx(80.0)  # 230 - 150


def test_load_velodyne_shape():
    pts = load_velodyne(FIXTURE_ROOT / "training" / "velodyne" / "000000.bin")
    assert pts.ndim == 2 and pts.shape[1] == 4


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def test_dataset_length_and_ids():
    ds = make_dataset()
    assert len(ds) == 2
    assert ds.frame_ids == ["000000", "000001"]


def test_sample_shapes_and_keys():
    ds = make_dataset()
    s = ds[0]
    assert set(s) == {"frame_id", "image", "image_shape", "points", "boxes_3d", "labels", "calib",
                      "ignore_boxes", "ignore_labels", "paint_channels"}
    assert s["paint_channels"] == 0                 # no box painting unless asked for (plan A8)
    assert s["ignore_boxes"].shape == (0, 7) and len(s["ignore_labels"]) == 0   # only from PD-safe dropout
    assert s["image"].shape == (3, 375, 1242)
    assert s["image_shape"] == (375, 1242)
    assert s["points"].ndim == 2 and s["points"].shape[1] == 4
    assert s["boxes_3d"].shape == (3, 7)         # 3 in-class objects
    assert s["labels"].tolist() == [0, 0, 1]     # Car, Car, Pedestrian


def test_second_frame_classes():
    ds = make_dataset()
    s = ds[1]
    assert s["boxes_3d"].shape == (2, 7)
    assert s["labels"].tolist() == [0, 2]        # Car, Cyclist


def test_gt_boxes_project_in_front_of_camera():
    ds = make_dataset()
    s = ds[0]
    calib = s["calib"]
    centers = s["boxes_3d"][:, :3].numpy()
    _, depth, mask = calib.project_lidar_to_image(centers)
    assert mask.all() and np.all(depth > 0)      # all objects ahead of the camera


def test_box_dims_positive():
    ds = make_dataset()
    boxes = ds[0]["boxes_3d"].numpy()
    assert np.all(boxes[:, 3:6] > 0)


def test_collate_fn_batches():
    ds = make_dataset()
    batch = kitti_collate_fn([ds[0], ds[1]])
    assert batch["image"].shape == (2, 3, 375, 1242)
    assert len(batch["points"]) == 2 and len(batch["boxes_3d"]) == 2
    assert len(batch["calib"]) == 2


def test_augment_preserves_counts():
    ds = make_dataset(augment=True)
    s = ds[0]
    # Augmentation must not drop points or boxes.
    assert s["points"].shape[1] == 4 and len(s["points"]) > 0
    assert s["boxes_3d"].shape == (3, 7)


# --------------------------------------------------------------------------- #
# Augmentation cores (deterministic identities)
# --------------------------------------------------------------------------- #
def test_flip_twice_is_identity():
    pts = np.random.default_rng(0).random((50, 4))
    boxes = np.random.default_rng(1).random((4, 7))
    p2, b2 = flip_along_x(*flip_along_x(pts, boxes))
    assert np.allclose(p2, pts) and np.allclose(b2, boxes)


def test_rotate_then_unrotate_is_identity():
    pts = np.random.default_rng(0).random((50, 4))
    boxes = np.random.default_rng(1).random((4, 7))
    p1, b1 = rotate_about_z(pts, boxes, 0.3)
    p2, b2 = rotate_about_z(p1, b1, -0.3)
    assert np.allclose(p2, pts, atol=1e-9)
    assert np.allclose(b2[:, :6], boxes[:, :6], atol=1e-9)


def test_point_dropout_off_by_default_and_draws_nothing():
    pts = np.random.default_rng(0).random((1000, 4))
    rng = np.random.default_rng(5)
    assert drop_points_random(pts, rng) is pts
    assert rng.random() == np.random.default_rng(5).random()      # the stream was not touched
    a = AugmentationPipeline(seed=3)(pts, np.zeros((0, 7)))[0]
    b = AugmentationPipeline(seed=3, point_dropout_prob=0.0, point_dropout_max=0.6)(pts, np.zeros((0, 7)))[0]
    assert np.array_equal(a, b)                                    # seeded runs reproduce exactly


def test_point_dropout_rate_stays_within_range():
    pts = np.random.default_rng(0).random((20000, 4))
    rng = np.random.default_rng(1)
    kept = [len(drop_points_random(pts, rng, prob=1.0, max_rate=0.6)) / len(pts) for _ in range(200)]
    assert min(kept) > 0.38 and max(kept) <= 1.0                   # never more than ~60% dropped
    assert abs(np.mean(kept) - 0.7) < 0.03                         # rate ~ U(0, 0.6): 30% dropped on average
    boxes = np.random.default_rng(2).random((3, 7))
    _, b = AugmentationPipeline(seed=0, point_dropout_prob=1.0, point_dropout_max=0.6,
                                flip_prob=0.0, rot_range=(0, 0), scale_range=(1, 1))(pts, boxes)
    assert np.allclose(b, boxes)                                   # boxes are kept


def test_scale_scene():
    pts = np.ones((10, 4))
    boxes = np.ones((2, 7))
    p, b = scale_scene(pts, boxes, 2.0)
    assert np.allclose(p[:, :3], 2.0) and np.allclose(p[:, 3], 1.0)   # intensity kept
    assert np.allclose(b[:, :6], 2.0) and np.allclose(b[:, 6], 1.0)   # heading kept


def test_velocity_moves_with_the_boxes_under_every_augmentation():
    """nuScenes boxes carry (vx, vy) in columns 7-8: after any transform, where the box will be in
    dt seconds (center + v * dt) is still where that point of the scene went."""
    from perceptnet.data.augmentation import flip_along_x, flip_along_y, rotate_about_z, scale_scene

    boxes = np.array([[10.0, -3.0, -1.0, 4.0, 1.8, 1.6, 0.3, 5.0, -2.0],
                      [-20.0, 7.0, -0.5, 0.7, 0.6, 1.7, -2.0, 0.0, 1.2]])
    dt = 0.5
    future = np.c_[boxes[:, :2] + dt * boxes[:, 7:9], boxes[:, 2]]
    for fn in (flip_along_x, flip_along_y, lambda p, b: rotate_about_z(p, b, 0.7),
               lambda p, b: scale_scene(p, b, 1.04)):
        moved, out = fn(future, boxes)
        np.testing.assert_allclose(out[:, :2] + dt * out[:, 7:9], moved[:, :2], atol=1e-9)
        # the heading still points the way the box's front corner went
        front = np.c_[boxes[:, 0] + np.cos(boxes[:, 6]), boxes[:, 1] + np.sin(boxes[:, 6]), boxes[:, 2]]
        f2, _ = fn(front, boxes)
        d = f2[:, :2] - out[:, :2]
        np.testing.assert_allclose(np.arctan2(d[:, 1], d[:, 0]),
                                   np.arctan2(np.sin(out[:, 6]), np.cos(out[:, 6])), atol=1e-9)
    # seven-column boxes are unchanged by the new code, and flip_y off draws no random numbers
    from perceptnet.data.augmentation import AugmentationPipeline

    pts = np.random.default_rng(0).normal(size=(50, 4))
    a = AugmentationPipeline(seed=0)(pts, boxes[:, :7], rng=np.random.default_rng(3))
    b = AugmentationPipeline(seed=0, flip_y_prob=0.0)(pts, boxes[:, :7], rng=np.random.default_rng(3))
    np.testing.assert_array_equal(a[0], b[0]) and np.testing.assert_array_equal(a[1], b[1])
    assert a[1].shape == (2, 7)
