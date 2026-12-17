"""Native nuScenes records (ADR-013 step 1): frames, sweeps, boxes, velocities, classes (synthetic tables)."""

import importlib.util
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

from perceptnet.data.nuscenes_dataset import make_transform, quaternion_to_matrix
from perceptnet.data.nuscenes_infos import (CATEGORY_TO_DETECTION, DETECTION_CLASSES, NuScenesTables, build_records,
                                            summarize)

REPO = Path(__file__).resolve().parent.parent


def yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


LIDAR_T, LIDAR_Q = [0.94, 0.0, 1.84], yaw_quat(-math.pi / 2)        # sensor x to the right, as on the car
# ego poses (global): two keyframes 0.5 s apart, with three 20 Hz sweeps before the first
POSES = {"k0": ([100.0, 200.0, 0.0], yaw_quat(math.radians(30)), 1_000_000),
         "k1": ([104.0, 202.0, 0.0], yaw_quat(math.radians(32)), 1_500_000),
         "s1": ([99.0, 199.5, 0.0], yaw_quat(math.radians(29)), 950_000),
         "s2": ([98.0, 199.0, 0.0], yaw_quat(math.radians(28)), 900_000),
         "s3": ([97.0, 198.5, 0.0], yaw_quat(math.radians(27)), 850_000)}


def to_global(p_vehicle, pose):
    t, q, _ = POSES[pose]
    return quaternion_to_matrix(q) @ np.asarray(p_vehicle, dtype=np.float64) + np.asarray(t)


@pytest.fixture()
def nusc(tmp_path):
    v = tmp_path / "v1.0-test"
    v.mkdir()
    tables = {
        "sensor": [{"token": "s_lidar", "channel": "LIDAR_TOP", "modality": "lidar"}],
        "calibrated_sensor": [{"token": "cs", "sensor_token": "s_lidar", "translation": LIDAR_T,
                               "rotation": LIDAR_Q, "camera_intrinsic": []}],
        "ego_pose": [{"token": f"ep_{k}", "timestamp": ts, "translation": t, "rotation": q}
                     for k, (t, q, ts) in POSES.items()],
        "log": [{"token": "log0", "location": "singapore-onenorth"}],
        "scene": [{"token": "sc", "name": "scene-0001", "log_token": "log0", "description": "Night, rain, turn",
                   "first_sample_token": "k0", "last_sample_token": "k1"}],
        "sample": [{"token": "k0", "timestamp": 1_000_000, "prev": "", "next": "k1", "scene_token": "sc"},
                   {"token": "k1", "timestamp": 1_500_000, "prev": "k0", "next": "", "scene_token": "sc"}],
        "category": [{"token": "c_car", "name": "vehicle.car"}, {"token": "c_ped", "name": "human.pedestrian.adult"},
                     {"token": "c_dog", "name": "animal"}, {"token": "c_cone", "name": "movable_object.trafficcone"},
                     {"token": "c_rack", "name": "static_object.bicycle_rack"}],
        "attribute": [{"token": "a_moving", "name": "vehicle.moving"}],
        "instance": [{"token": "i_car", "category_token": "c_car"}, {"token": "i_ped", "category_token": "c_ped"},
                     {"token": "i_dog", "category_token": "c_dog"}, {"token": "i_cone", "category_token": "c_cone"},
                     {"token": "i_rack", "category_token": "c_rack"}],
    }
    order = ["s3", "s2", "s1", "k0", "k1"]           # the LiDAR's sample_data chain, oldest first
    tables["sample_data"] = [
        {"token": f"sd_{k}", "sample_token": k if k.startswith("k") else "k0", "ego_pose_token": f"ep_{k}",
         "calibrated_sensor_token": "cs", "timestamp": POSES[k][2], "is_key_frame": k.startswith("k"),
         "filename": f"{'samples' if k.startswith('k') else 'sweeps'}/LIDAR_TOP/{k}.pcd.bin",
         "prev": f"sd_{order[i - 1]}" if i else "", "next": f"sd_{order[i + 1]}" if i + 1 < len(order) else ""}
        for i, k in enumerate(order)]
    # the car drives at 8 m/s along the global x axis; the pedestrian appears only in k0
    car0 = [112.0, 201.0, 0.9]
    car1 = [116.0, 201.0, 0.9]
    tables["sample_annotation"] = [
        {"token": "a_car0", "sample_token": "k0", "instance_token": "i_car", "visibility_token": "4",
         "attribute_tokens": ["a_moving"], "translation": car0, "size": [1.9, 4.6, 1.7], "rotation": yaw_quat(0.0),
         "num_lidar_pts": 120, "num_radar_pts": 3, "prev": "", "next": "a_car1"},
        {"token": "a_car1", "sample_token": "k1", "instance_token": "i_car", "visibility_token": "4",
         "attribute_tokens": ["a_moving"], "translation": car1, "size": [1.9, 4.6, 1.7], "rotation": yaw_quat(0.0),
         "num_lidar_pts": 110, "num_radar_pts": 2, "prev": "a_car0", "next": ""},
        {"token": "a_ped", "sample_token": "k0", "instance_token": "i_ped", "visibility_token": "2",
         "attribute_tokens": [], "translation": list(to_global([6.0, -2.0, 0.9], "k0")), "size": [0.6, 0.7, 1.8],
         "rotation": quat_mul(POSES["k0"][1], yaw_quat(0.5)), "num_lidar_pts": 9, "num_radar_pts": 0,
         "prev": "", "next": ""},
        {"token": "a_dog", "sample_token": "k0", "instance_token": "i_dog", "visibility_token": "4",
         "attribute_tokens": [], "translation": car0, "size": [0.3, 0.8, 0.5], "rotation": yaw_quat(0.0),
         "num_lidar_pts": 4, "num_radar_pts": 0, "prev": "", "next": ""},
        {"token": "a_cone", "sample_token": "k1", "instance_token": "i_cone", "visibility_token": "4",
         "attribute_tokens": [], "translation": [110.0, 205.0, 0.4], "size": [0.4, 0.4, 0.8],
         "rotation": yaw_quat(0.0), "num_lidar_pts": 0, "num_radar_pts": 0, "prev": "", "next": ""},
        {"token": "a_rack", "sample_token": "k0", "instance_token": "i_rack", "visibility_token": "4",
         "attribute_tokens": [], "translation": list(to_global([4.0, 6.0, 0.5], "k0")), "size": [2.0, 5.0, 1.0],
         "rotation": POSES["k0"][1], "num_lidar_pts": 30, "num_radar_pts": 0, "prev": "", "next": ""},
    ]
    for name, rows in tables.items():
        (v / f"{name}.json").write_text(json.dumps(rows))
    return tmp_path


def records(nusc, max_sweeps=10):
    return build_records(nusc, "v1.0-test", ["scene-0001"], max_sweeps=max_sweeps)


def test_keyframes_scenes_and_classes(nusc):
    r0, r1 = records(nusc)
    assert [r["token"] for r in (r0, r1)] == ["k0", "k1"]
    assert (r0["scene"], r0["location"], r0["description"]) == ("scene-0001", "singapore-onenorth", "Night, rain, turn")
    assert list(r0["gt_names"]) == ["car", "pedestrian"]           # the dog and the rack are not detection classes
    np.testing.assert_allclose(r0["bike_racks"], [[4.0, 6.0, 0.5, 5.0, 2.0, 1.0, 0.0]], atol=1e-4)
    assert r1["bike_racks"].shape == (0, 7)
    assert list(r1["gt_names"]) == ["car", "traffic_cone"]
    assert list(r0["num_lidar_pts"]) == [120, 9] and list(r0["num_radar_pts"]) == [3, 0]
    assert list(r0["attributes"]) == ["vehicle.moving", ""] and list(r0["visibility"]) == [4, 2]
    assert set(CATEGORY_TO_DETECTION.values()) == set(DETECTION_CLASSES) and len(DETECTION_CLASSES) == 10


def test_boxes_in_the_keyframes_vehicle_frame(nusc):
    r0 = records(nusc)[0]
    ped = r0["gt_boxes"][1]
    np.testing.assert_allclose(ped[:3], [6.0, -2.0, 0.9], atol=1e-4)
    np.testing.assert_allclose(ped[3:6], [0.7, 0.6, 1.8], atol=1e-6)    # nuScenes (w, l, h) -> (l, w, h)
    assert ped[6] == pytest.approx(0.5, abs=1e-5)
    car = r0["gt_boxes"][0]                                             # a global-x heading, seen from a 30-deg car
    assert car[6] == pytest.approx(math.radians(-30), abs=1e-5)


def test_velocity_from_the_neighbouring_annotations(nusc):
    r0, r1 = records(nusc)
    # 4 m in 0.5 s along global x = 8 m/s, rotated into each keyframe's frame
    for r, yaw in ((r0, 30), (r1, 32)):
        want = 8.0 * np.array([math.cos(math.radians(-yaw)), math.sin(math.radians(-yaw))])
        np.testing.assert_allclose(r["gt_velocity"][0], want, atol=1e-4)
    assert np.isnan(r0["gt_velocity"][1]).all()                         # a single annotation: no velocity
    tables = NuScenesTables(nusc, "v1.0-test")
    far = dict(tables.annotation["a_car1"])
    tables.sample["k1"] = dict(tables.sample["k1"], timestamp=1_000_000 + 2_000_000)   # 2 s apart, one-sided
    assert np.isnan(tables.box_velocity(dict(tables.annotation["a_car0"]))).all()
    assert np.isfinite(tables.box_velocity(far, max_time_diff=5.0)).all()


def test_sweeps_move_into_the_keyframes_frame(nusc):
    r0 = records(nusc)[0]
    assert [s["path"] for s in r0["sweeps"]] == [f"sweeps/LIDAR_TOP/{k}.pcd.bin" for k in ("s1", "s2", "s3")]
    np.testing.assert_allclose([s["time_lag"] for s in r0["sweeps"]], [0.05, 0.10, 0.15], atol=1e-9)
    # one world point, seen from sweep s2's LiDAR, lands where the keyframe sees it
    world = np.array([120.0, 210.0, 1.0, 1.0])
    T_global_lidar_s2 = make_transform(POSES["s2"][1], POSES["s2"][0]) @ make_transform(LIDAR_Q, LIDAR_T)
    in_s2 = np.linalg.inv(T_global_lidar_s2) @ world
    want = np.linalg.inv(make_transform(POSES["k0"][1], POSES["k0"][0])) @ world
    np.testing.assert_allclose(r0["sweeps"][1]["T"] @ in_s2, want, atol=1e-3)
    # the keyframe's own LiDAR transform (sensor -> vehicle)
    np.testing.assert_allclose(r0["T_lidar"], make_transform(LIDAR_Q, LIDAR_T), atol=1e-6)
    assert len(records(nusc, max_sweeps=3)[0]["sweeps"]) == 2
    assert len(records(nusc)[1]["sweeps"]) == 4                         # k1's chain: k0, s1, s2, s3


def test_summary_and_the_script(nusc, tmp_path):
    s = summarize(records(nusc))
    assert s["keyframes"] == 2 and s["scenes"] == 1 and s["objects"]["car"] == 2 and s["with_velocity"] == 2
    split = tmp_path / "mine.txt"
    split.write_text("scene-0001\n")
    spec = importlib.util.spec_from_file_location("create_nuscenes_infos", REPO / "scripts/create_nuscenes_infos.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "out"
    mod.main(["--root", str(nusc), "--version", "v1.0-test", "--splits", str(split), "--out-dir", str(out)])
    with open(out / "nuscenes_infos_mine.pkl", "rb") as f:
        assert [r["token"] for r in pickle.load(f)] == ["k0", "k1"]
    info = json.loads((out / "nuscenes_infos_mine.json").read_text())
    assert info["keyframes"] == 2 and set(info["tables_sha256"]) == {"scene", "sample", "sample_annotation"}
    with pytest.raises(KeyError, match="scene-9999"):
        build_records(nusc, "v1.0-test", ["scene-9999"])


def test_official_splits_are_disjoint_and_complete():
    from perceptnet.data.nuscenes_infos import read_scene_split

    train, val = read_scene_split("nuscenes_train"), read_scene_split("nuscenes_val")
    assert len(train) == 700 and len(val) == 150 and not set(train) & set(val)


def write_clouds(root):
    """Each LiDAR file sees one world point (a pole at the roadside) and one point on the car's own
    body, 0.3 m from the sensor."""
    world = np.array([120.0, 210.0, 1.0, 1.0])
    for k in POSES:
        T_global_lidar = make_transform(POSES[k][1], POSES[k][0]) @ make_transform(LIDAR_Q, LIDAR_T)
        p = (np.linalg.inv(T_global_lidar) @ world)[:3]
        cloud = np.array([[*p, 255.0, 0.0], [0.3, 0.2, 0.0, 51.0, 0.0]], dtype=np.float32)
        folder = root / ("samples" if k.startswith("k") else "sweeps") / "LIDAR_TOP"
        folder.mkdir(parents=True, exist_ok=True)
        cloud.tofile(folder / f"{k}.pcd.bin")
    return (np.linalg.inv(make_transform(POSES["k0"][1], POSES["k0"][0])) @ world)[:3]


def test_native_samples_points_labels_and_velocity(nusc):
    from perceptnet.data.nuscenes_native import NuScenesNativeDataset

    pole = write_clouds(nusc)
    ds = NuScenesNativeDataset(nusc, records(nusc))
    s = ds[0]
    pts = s["points"].numpy()
    assert pts.shape == (2 + 3, 5)                       # keyframe: pole + body; sweeps: the pole only
    np.testing.assert_allclose(pts[[0, 2, 3, 4], :3], np.tile(pole, (4, 1)), atol=1e-3)
    np.testing.assert_allclose(pts[:, 4], [0, 0, 0.05, 0.10, 0.15], atol=1e-6)
    np.testing.assert_allclose(pts[:, 3], [1.0, 0.2, 1.0, 1.0, 1.0], atol=1e-6)
    assert ds.classes == DETECTION_CLASSES
    assert [ds.classes[i] for i in s["labels"]] == ["car", "pedestrian"]
    assert s["velocity_valid"].tolist() == [True, False] and s["velocity"][1].abs().sum() == 0
    assert s["boxes_3d"].shape == (2, 7) and s["calib"] is None
    # k1: the cone has no LiDAR point, so it is not a training target, but the metric keeps it
    assert [ds.classes[i] for i in ds[1]["labels"]] == ["car"]
    assert list(ds.get_annotation(1)["name"]) == ["car", "traffic_cone"]
    assert len(NuScenesNativeDataset(nusc, records(nusc), max_sweeps=2)[0]["points"]) == 3
    assert len(NuScenesNativeDataset(nusc, records(nusc), scenes=["scene-x"])) == 0


def test_native_augmentation_is_seeded_and_keeps_velocity_with_the_box(nusc):
    from perceptnet.data.nuscenes_native import NuScenesNativeDataset

    write_clouds(nusc)
    cfg = {"flip_prob": 0.5, "flip_y_prob": 0.5, "rot_range": (-0.8, 0.8), "scale_range": (0.95, 1.05)}
    ds = NuScenesNativeDataset(nusc, records(nusc), augment=True, augment_cfg=cfg, seed=4)
    a, b = ds[(2, 0)], ds[(2, 0)]
    assert torch_equal(a["points"], b["points"]) and torch_equal(a["velocity"], b["velocity"])
    plain = NuScenesNativeDataset(nusc, records(nusc))[0]
    assert np.linalg.norm(a["velocity"][0].numpy()) == pytest.approx(np.linalg.norm(plain["velocity"][0].numpy())
                                                                       * np.linalg.norm(a["boxes_3d"][0, 3:6].numpy())
                                                                       / np.linalg.norm(plain["boxes_3d"][0, 3:6].numpy()),
                                                                       rel=1e-5)   # speed scales with the scene
    near = NuScenesNativeDataset(nusc, records(nusc), pc_range=[-5, -5, -3, 5, 5, 5])[0]
    assert len(near["labels"]) == 0 and len(near["velocity"]) == 0 and len(near["velocity_valid"]) == 0


def torch_equal(a, b):
    import torch

    return bool(torch.equal(a, b))


def test_velocity_output_through_targets_loss_and_decoding():
    """ADR-013 step 3: model.velocity adds (vx, vy) to the box code, trained as is and decoded."""
    import torch

    from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig, decode_box_predictions
    from perceptnet.models.losses import PointPillarsLoss
    from perceptnet.models.postprocess import decode_detections
    from perceptnet.training import PointPillarsTargetCollator, build_assigner, lidar_training_step

    cfg = PointPillarsConfig(num_point_features=5, voxel_size=(0.4, 0.4, 8.0), pc_range=(-12.8, -12.8, -3.0, 12.8,
                             12.8, 5.0), max_pillars=2000, max_points_per_pillar=8, num_classes=2,
                             anchor_sizes=[[4.6, 1.9, 1.7], [0.7, 0.6, 1.8]], anchor_z=[0.9, 0.9],
                             backbone_layer_nums=(1, 1, 1), bev_pad_multiple=8, velocity=True)
    assert cfg.box_code_size == 9 and PointPillarsConfig().box_code_size == 7
    model = PointPillars(cfg)
    assert model.head.conv_box.out_channels == cfg.num_anchors_per_loc * 9
    boxes = torch.tensor([[5.0, 2.0, 0.9, 4.6, 1.9, 1.7, 0.1], [-4.0, -6.0, 0.9, 0.7, 0.6, 1.8, 1.4]])
    vel = torch.tensor([[6.0, -1.0], [0.0, 1.2]])
    rng = np.random.default_rng(0)
    pts = torch.from_numpy(np.c_[rng.uniform(-12, 12, (3000, 2)), rng.uniform(-2, 3, 3000),
                                 rng.uniform(0, 1, 3000), rng.uniform(0, 0.5, 3000)].astype(np.float32))
    sample = {"frame_id": "t", "points": pts, "boxes_3d": boxes, "labels": torch.tensor([0, 1]), "velocity": vel}
    collate = PointPillarsTargetCollator(cfg, build_assigner({"class_pos_iou": [0.6, 0.5],
                                                              "class_neg_iou": [0.45, 0.35]}, cfg))
    batch = collate([sample])
    bt, ct = batch["box_targets"][0], batch["cls_targets"][0]
    assert bt.shape[-1] == 9
    pos = ct >= 0
    assert pos.any()
    # positives carry their object's velocity, and decoding the targets gives the boxes back
    collate._ensure_anchors()
    dec = decode_box_predictions(bt[pos], collate._anchors[pos])
    for row in dec:
        k = int(torch.argmin(torch.linalg.norm(boxes[:, :2] - row[:2], dim=1)))
        assert torch.allclose(row[:6], boxes[k, :6], atol=1e-4) and torch.allclose(row[7:], vel[k])
    loss_fn = PointPillarsLoss(num_classes=2, code_weights=[1, 1, 1, 1, 1, 1, 1, 0.2, 0.2], normalize="frame")
    losses = lidar_training_step(model, batch, loss_fn, torch.device("cpu"))
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"]) and model.head.conv_box.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="code_weights"):
        lidar_training_step(model, batch, PointPillarsLoss(num_classes=2, code_weights=[1] * 7), torch.device("cpu"))
    with pytest.raises(ValueError, match="velocity"):
        collate([{k: v for k, v in sample.items() if k != "velocity"}])
    # decoding detections returns the velocity alongside the 7-number boxes
    A = len(collate._anchors)
    cls = torch.full((A, 2), -9.0)
    cls[pos.nonzero()[0, 0], ct[pos][0]] = 5.0
    det = decode_detections(cls, bt.clone(), None, collate._anchors)
    assert det["boxes"].shape == (1, 7) and det["velocity"].shape == (1, 2)


def test_nuscenes_dev_split_balances_scenes_and_keeps_every_location(tmp_path):
    import importlib.util

    rng = np.random.default_rng(0)
    recs = []
    for s in range(40):
        loc = ["boston-seaport", "singapore-onenorth", "singapore-queenstown"][s % 3]
        desc = "Night, rain" if s % 7 == 0 else "Day"
        for f in range(int(rng.integers(30, 45))):
            names = rng.choice(DETECTION_CLASSES, size=int(rng.integers(1, 12)))
            recs.append({"scene": f"scene-{s:04d}", "location": loc, "description": desc,
                         "gt_names": np.asarray(names, dtype=object), "num_lidar_pts": np.ones(len(names), int),
                         "gt_boxes": np.c_[rng.normal(size=(len(names), 3)), np.ones((len(names), 4))]})
    infos = tmp_path / "train.pkl"
    with open(infos, "wb") as f:
        pickle.dump(recs, f)
    spec = importlib.util.spec_from_file_location("make_nuscenes_dev", REPO / "scripts/make_nuscenes_dev.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--infos", str(infos), "--fraction", "0.25", "--tolerance", "0.03", "--restarts", "3",
              "--out-dir", str(tmp_path)])
    dev = (tmp_path / "nuscenes_dev.txt").read_text().split()
    core = (tmp_path / "nuscenes_train_core.txt").read_text().split()
    assert set(dev).isdisjoint(core) and len(dev) + len(core) == 40
    prov = json.loads((tmp_path / "nuscenes_dev_provenance.json").read_text())
    assert abs(prov["dev_shares"]["frames"] - 0.25) <= 0.03
    locs = {r["location"] for r in recs if r["scene"] in set(dev)}
    assert len(locs) == 3                                               # every location in dev
    assert prov["train_core_class_statistics"]["car"]["size"] == [1.0, 1.0, 1.0]


def test_one_nuscenes_training_epoch_and_validation(nusc, tmp_path):
    """train_lidar.py on native nuScenes records: a velocity model trains an epoch and is scored with
    nuScenes' metrics (NDS, per class, night and rain)."""
    import copy
    import importlib.util

    write_clouds(nusc)
    recs = records(nusc)
    val = [dict(copy.deepcopy(r), scene="scene-0002") for r in recs]     # a second scene, for validation
    (nusc / "perceptnet").mkdir()
    with open(nusc / "perceptnet" / "infos.pkl", "wb") as f:
        pickle.dump(recs + val, f)
    (tmp_path / "tr.txt").write_text("scene-0001\n")
    (tmp_path / "va.txt").write_text("scene-0002\n")
    spec = importlib.util.spec_from_file_location("train_lidar", REPO / "scripts/train_lidar.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "run"
    mod.main(["--config", str(REPO / "configs/nuscenes_pointpillars.yaml"), "--data-root", str(nusc),
              "--checkpoint-dir", str(out), "--device", "cpu", "--workers", "0", "--epochs", "1", "--batch-size", "2",
              "--set", "dataset.infos=[perceptnet/infos.pkl]", f"dataset.train_split={tmp_path / 'tr.txt'}",
              f"dataset.val_split={tmp_path / 'va.txt'}", "model.pc_range=[-25.6,-25.6,-3.0,25.6,25.6,5.0]",
              "model.max_pillars=2000"])
    rec = json.loads((out / "last_eval.json").read_text())
    assert (out / "DONE").exists() and "NDS" in rec and set(rec["results"]["conditions"]) == {"night", "rain"}
    assert rec["results"]["conditions"]["night"]["keyframes"] == 2
    import yaml

    saved = yaml.safe_load((out / "config.yaml").read_text())
    assert saved["model"]["velocity"] is True and saved["dataset"]["type"] == "nuscenes"


def test_devkit_check_writes_global_frame_submission(nusc, tmp_path):
    import importlib.util

    recs = records(nusc)
    infos = tmp_path / "val.pkl"
    with open(infos, "wb") as f:
        pickle.dump(recs, f)
    spec = importlib.util.spec_from_file_location("nuscenes_devkit_check", REPO / "scripts/nuscenes_devkit_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "chk"
    mod.main(["--root", str(nusc), "--infos", str(infos), "--version", "v1.0-test", "--out-dir", str(out)])
    sub = json.loads((out / "submission.json").read_text())["results"]
    assert set(sub) == {"k0", "k1"} and "NDS" in json.loads((out / "ours.json").read_text())["summary"]
    # a box at the ego origin facing forward lands at the ego pose, with its heading
    ego = {"translation": POSES["k0"][0], "rotation": POSES["k0"][1]}
    det = {"boxes_lidar": np.array([[0.0, 0.0, 1.0, 4.0, 2.0, 1.5, 0.0]]), "name": np.array(["car"], dtype=object),
           "score": np.array([0.9]), "velocity": np.array([[1.0, 0.0]]), "attribute": np.array(["vehicle.moving"])}
    row = mod.to_submission("k0", det, ego)[0]
    np.testing.assert_allclose(row["translation"], [100.0, 200.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(row["rotation"], POSES["k0"][1], atol=1e-9)
    np.testing.assert_allclose(row["velocity"], [math.cos(math.radians(30)), math.sin(math.radians(30))], atol=1e-9)
    assert row["size"] == [2.0, 4.0, 1.5]                               # (w, l, h), as nuScenes stores sizes


def test_scene_overlap_check():
    """A val split inside the train split is a final run's progress monitor; a partial overlap is a mistake."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_lidar", REPO / "scripts/train_lidar.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check_scene_overlap("tr", "va", {"a", "b"}, {"c"}) is True
    assert mod.check_scene_overlap("tr", "dev", {"a", "b", "c"}, {"c"}) is False
    with pytest.raises(ValueError, match="share 1 scenes"):
        mod.check_scene_overlap("tr", "va", {"a", "b"}, {"b", "c"})


def test_evaluate_nuscenes_native_guards_val_and_writes_a_submission(nusc, tmp_path, monkeypatch):
    """evaluate_nuscenes_native.py: an official val scene needs --final --reason (logged); the run
    writes the metrics and a global-frame devkit submission of every keyframe."""
    import importlib.util

    write_clouds(nusc)
    recs = [dict(r, scene="scene-0003") for r in records(nusc)]        # scene-0003 is an official val scene
    (nusc / "perceptnet").mkdir(exist_ok=True)
    with open(nusc / "perceptnet" / "infos.pkl", "wb") as f:
        pickle.dump(recs, f)
    (tmp_path / "va.txt").write_text("scene-0003\n")
    spec = importlib.util.spec_from_file_location("evaluate_nuscenes_native",
                                                  REPO / "scripts/evaluate_nuscenes_native.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "LEDGER_ROOT", tmp_path)
    argv = ["--data-root", str(nusc), "--split", str(tmp_path / "va.txt"), "--device", "cpu", "--workers", "0",
            "--version", "v1.0-test", "--out", str(tmp_path / "res.json"), "--submission-dir", str(tmp_path / "sub"),
            "--set", "dataset.infos=[perceptnet/infos.pkl]", "model.pc_range=[-25.6,-25.6,-3.0,25.6,25.6,5.0]",
            "model.max_pillars=2000"]
    with pytest.raises(SystemExit, match="final"):
        mod.main(argv)
    mod.main(argv + ["--final", "--reason", "test"])
    (entry,) = (tmp_path / "outputs" / "val_ledger").glob("*_evaluate_nuscenes_native.json")
    assert json.loads(entry.read_text())["val_scenes"] == 1
    res = json.loads((tmp_path / "res.json").read_text())
    assert res["keyframes"] == 2 and "NDS" in res["summary"]
    sub = json.loads((tmp_path / "sub" / "submission.json").read_text())
    assert set(sub["results"]) == {"k0", "k1"} and sub["meta"]["use_lidar"] is True
    assert "summary" in json.loads((tmp_path / "sub" / "ours.json").read_text())
