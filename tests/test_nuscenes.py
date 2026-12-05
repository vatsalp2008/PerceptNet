"""nuScenes frames in KITTI's form: transforms, camera, labels, sweeps (synthetic tables)."""

import json
import math

import cv2
import numpy as np
import pytest

from perceptnet.data.nuscenes_dataset import (KITTI_FOCAL, KITTI_LIDAR_HEIGHT, NuScenesDataset, kitti_class,
                                              quaternion_to_matrix)


def yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


LIDAR_T, LIDAR_Q = [0.9, 0.0, 1.84], yaw_quat(-math.pi / 2)        # sensor x points right, as on the car
CAM_T, CAM_Q = [1.7, 0.0, 1.5], [0.5, -0.5, 0.5, -0.5]              # camera z forward, x right, y down
K = [[1266.4, 0.0, 816.3], [0.0, 1266.4, 491.5], [0.0, 0.0, 1.0]]
EGO = [([100.0, 200.0, 0.0], yaw_quat(math.radians(30))),          # keyframe pose
       ([98.0, 199.0, 0.0], yaw_quat(math.radians(29)))]           # an earlier sweep's pose
OBJECTS = [  # (category, attributes, center in the keyframe's ego frame, size w l h, yaw in ego, lidar points)
    ("vehicle.car", [], [12.0, 2.0, 0.8], [1.8, 4.5, 1.6], math.radians(10), 50),
    ("human.pedestrian.adult", [], [9.0, -1.5, 0.9], [0.6, 0.7, 1.75], 0.0, 0),
    ("vehicle.bicycle", ["cycle.with_rider"], [15.0, -3.0, 0.9], [0.6, 1.7, 1.7], 0.0, 20),
    ("vehicle.bicycle", [], [8.0, 3.0, 0.5], [0.6, 1.7, 1.0], 0.0, 12),        # parked: not a KITTI object
    ("vehicle.truck", [], [20.0, -6.0, 1.5], [2.5, 8.0, 3.0], 0.0, 300),       # not a KITTI Car
    ("vehicle.car", [], [-10.0, 0.0, 0.8], [1.8, 4.5, 1.6], 0.0, 40),          # behind: not in the image
]


def to_global(p_ego, pose):
    t, q = pose
    return quaternion_to_matrix(q) @ np.asarray(p_ego) + np.asarray(t)


def ego_to_sensor(p_ego):
    return quaternion_to_matrix(LIDAR_Q).T @ (np.asarray(p_ego) - np.asarray(LIDAR_T))


@pytest.fixture()
def nusc(tmp_path):
    v = tmp_path / "v1.0-test"
    (tmp_path / "samples" / "LIDAR_TOP").mkdir(parents=True)
    (tmp_path / "samples" / "CAM_FRONT").mkdir(parents=True)
    (tmp_path / "sweeps" / "LIDAR_TOP").mkdir(parents=True)
    v.mkdir()
    tables = {
        "sensor": [{"token": "s_lidar", "channel": "LIDAR_TOP", "modality": "lidar"},
                   {"token": "s_cam", "channel": "CAM_FRONT", "modality": "camera"}],
        "calibrated_sensor": [
            {"token": "cs_lidar", "sensor_token": "s_lidar", "translation": LIDAR_T, "rotation": LIDAR_Q,
             "camera_intrinsic": []},
            {"token": "cs_cam", "sensor_token": "s_cam", "translation": CAM_T, "rotation": CAM_Q, "camera_intrinsic": K}],
        "ego_pose": [{"token": f"ep{i}", "timestamp": i, "translation": t, "rotation": q} for i, (t, q) in enumerate(EGO)],
        "sample": [{"token": "smp", "timestamp": 0, "prev": "", "next": "", "scene_token": "sc"}],
        "scene": [{"token": "sc", "name": "scene-test", "first_sample_token": "smp", "last_sample_token": "smp"}],
        "category": [{"token": f"cat{i}", "name": n} for i, n in enumerate(sorted({o[0] for o in OBJECTS}))],
        "attribute": [{"token": "attr_rider", "name": "cycle.with_rider"}],
    }
    cat = {r["name"]: r["token"] for r in tables["category"]}
    tables["instance"] = [{"token": f"inst{i}", "category_token": cat[o[0]]} for i, o in enumerate(OBJECTS)]
    tables["sample_annotation"] = []
    for i, (name, attrs, c, size, yaw, npts) in enumerate(OBJECTS):
        tables["sample_annotation"].append({
            "token": f"ann{i}", "sample_token": "smp", "instance_token": f"inst{i}", "visibility_token": "4",
            "attribute_tokens": ["attr_rider"] if attrs else [], "translation": list(to_global(c, EGO[0])),
            "size": size, "rotation": quat_mul(EGO[0][1], yaw_quat(yaw)), "num_lidar_pts": npts, "num_radar_pts": 0})
    # keyframe scan: one point at the car centre; earlier sweep: the same world point seen from pose 1
    world_pt = to_global(OBJECTS[0][2], EGO[0])
    key = np.r_[ego_to_sensor(OBJECTS[0][2]), 200.0, 0.0].astype(np.float32)
    p_ego1 = quaternion_to_matrix(EGO[1][1]).T @ (world_pt - np.asarray(EGO[1][0]))
    sweep = np.r_[ego_to_sensor(p_ego1), 100.0, 0.0].astype(np.float32)
    key.tofile(tmp_path / "samples" / "LIDAR_TOP" / "key.pcd.bin")
    sweep.tofile(tmp_path / "sweeps" / "LIDAR_TOP" / "sweep.pcd.bin")
    cv2.imwrite(str(tmp_path / "samples" / "CAM_FRONT" / "cam.jpg"), np.full((900, 1600, 3), 128, np.uint8))
    tables["sample_data"] = [
        {"token": "sd_lidar", "sample_token": "smp", "ego_pose_token": "ep0", "calibrated_sensor_token": "cs_lidar",
         "is_key_frame": True, "filename": "samples/LIDAR_TOP/key.pcd.bin", "prev": "sd_sweep", "next": "",
         "height": 0, "width": 0},
        {"token": "sd_sweep", "sample_token": "smp", "ego_pose_token": "ep1", "calibrated_sensor_token": "cs_lidar",
         "is_key_frame": False, "filename": "sweeps/LIDAR_TOP/sweep.pcd.bin", "prev": "", "next": "sd_lidar",
         "height": 0, "width": 0},
        {"token": "sd_cam", "sample_token": "smp", "ego_pose_token": "ep0", "calibrated_sensor_token": "cs_cam",
         "is_key_frame": True, "filename": "samples/CAM_FRONT/cam.jpg", "prev": "", "next": "", "height": 900,
         "width": 1600}]
    for name, rows in tables.items():
        (v / f"{name}.json").write_text(json.dumps(rows))
    return tmp_path


def test_boxes_in_the_kitti_like_lidar_frame(nusc):
    ds = NuScenesDataset(nusc, "v1.0-test", load_image=False)
    a = ds.get_annotation("smp")
    assert list(a["name"]) == ["Car", "Pedestrian", "Cyclist"]          # parked bicycle, truck, car behind: out
    car = a["boxes_lidar"][0]
    # origin at the LiDAR, vehicle axes: the car is 11.1 m ahead, 2 m left, its centre 1.04 m below the sensor
    np.testing.assert_allclose(car, [12.0 - 0.9, 2.0, 0.8 - 1.84, 4.5, 1.8, 1.6, math.radians(10)], atol=1e-6)
    assert a["occluded"][0] == 0 and a["occluded"][1] == 3              # the pedestrian has no LiDAR points
    assert a["num_points"][1] == 0 and a["num_points"][0] > 0
    assert kitti_class("vehicle.bicycle", []) is None and kitti_class("vehicle.motorcycle", ["cycle.with_rider"]) is None


def test_camera_is_resized_to_kittis_focal_length_and_projects_correctly(nusc):
    ds = NuScenesDataset(nusc, "v1.0-test", load_image=True)
    s = ds[0]
    scale = KITTI_FOCAL / 1266.4
    assert s["image_shape"] == (round(900 * scale), round(1600 * scale))
    assert tuple(s["image"].shape) == (3, *s["image_shape"])
    # project the car centre directly: ego -> camera -> resized pixels
    p_cam = quaternion_to_matrix(CAM_Q).T @ (np.array(OBJECTS[0][2]) - np.array(CAM_T))
    uv_ref = (np.array(K) @ p_cam)[:2] / p_cam[2] * scale
    uv, depth = s["calib"].velo_to_image(ds.get_annotation("smp")["boxes_lidar"][:1, :3])
    np.testing.assert_allclose(uv[0], uv_ref, atol=1e-6)
    assert depth[0] == pytest.approx(p_cam[2])


def test_points_intensity_height_alignment_and_sweeps(nusc):
    one = NuScenesDataset(nusc, "v1.0-test", load_image=False, fov_only=False)
    pts = one.get_points("smp")
    np.testing.assert_allclose(pts[0, :3], [12.0 - 0.9, 2.0, 0.8 - 1.84], atol=1e-5)
    assert pts[0, 3] == pytest.approx(200 / 255)                       # intensity rescaled to KITTI's 0-1

    two = NuScenesDataset(nusc, "v1.0-test", load_image=False, fov_only=False, sweeps=2)
    pts2 = two.get_points("smp")
    assert len(pts2) == 2                                              # the same world point, moved into the keyframe
    np.testing.assert_allclose(pts2[1, :3], pts2[0, :3], atol=1e-4)

    up = NuScenesDataset(nusc, "v1.0-test", load_image=False, fov_only=False, align_height=True)
    dz = 1.84 - KITTI_LIDAR_HEIGHT
    np.testing.assert_allclose(up.get_points("smp")[0, 2], pts[0, 2] + dz, atol=1e-5)
    box_up = up.get_annotation("smp")["boxes_lidar"][0]
    assert box_up[2] == pytest.approx(0.8 - 1.84 + dz)
    # the shifted frame still projects to the same pixels
    uv0, _ = one.get_calib("smp").velo_to_image(pts[:1, :3])
    uv1, _ = up.get_calib("smp").velo_to_image(up.get_points("smp")[:1, :3])
    np.testing.assert_allclose(uv0, uv1, atol=1e-6)


def test_size_adaptation_scales_per_class_and_keeps_boxes_on_the_ground(nusc):
    import importlib.util
    from pathlib import Path

    import torch

    spec = importlib.util.spec_from_file_location("evaluate_nuscenes",
                                                  Path(__file__).parents[1] / "scripts" / "evaluate_nuscenes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ds = NuScenesDataset(nusc, "v1.0-test", load_image=False)
    anchors = [[3.9, 1.6, 1.56], [0.8, 0.6, 1.73], [1.76, 0.6, 1.73]]
    ratios = mod.size_ratios(ds, anchors, ("Car", "Pedestrian", "Cyclist"))
    np.testing.assert_allclose(ratios[0], np.array([4.5, 1.8, 1.6]) / anchors[0])      # the one labelled car
    box = torch.tensor([[10.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.3], [5.0, 1.0, -0.9, 0.8, 0.6, 1.73, 0.0]])
    out = mod.rescale(lambda s: {"boxes": box, "scores": torch.ones(2), "labels": torch.tensor([0, 1])},
                      ratios)({})
    np.testing.assert_allclose(out["boxes"][0, 3:6].numpy(), [4.5, 1.8, 1.6], rtol=1e-6)
    bottom_before = box[:, 2] - box[:, 5] / 2
    bottom_after = out["boxes"][:, 2] - out["boxes"][:, 5] / 2
    assert torch.allclose(bottom_before, bottom_after) and torch.equal(out["boxes"][:, [0, 1, 6]], box[:, [0, 1, 6]])


def test_nuscenes_metrics_skip_objects_no_sensor_saw(nusc):
    from perceptnet.evaluation.nuscenes_metrics import nuscenes_eval

    a = NuScenesDataset(nusc, "v1.0-test", load_image=False).get_annotation("smp")
    exact = {"name": a["name"], "boxes_lidar": a["boxes_lidar"], "score": np.full(len(a["name"]), 0.9)}
    res = nuscenes_eval([a], [exact], ["Car", "Pedestrian", "Cyclist"])
    assert set(res["classes"]) == {"Car", "Cyclist"}                    # the pedestrian has no points
    assert res["summary"]["mAP"] == pytest.approx(100.0) and res["summary"]["mATE"] == pytest.approx(0.0)
