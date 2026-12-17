"""Box painting (plan A8): paint values, the detection cache, painted scans, pasted objects,
paint dropout, the camera-off scenario, and one training step on painted points."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from perceptnet.data.gt_sampling import GTSampler, build_gt_database, points_in_boxes
from perceptnet.data.kitti_dataset import KITTIDataset
from perceptnet.data.painting import (DetectionCache, Painter, build_painter, check_point_features, paint_cloud,
                                      paint_pixels)
from perceptnet.evaluation.robustness_study import camera_dropout

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures" / "mini_kitti"
CLASSES = ("Car", "Pedestrian", "Cyclist")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paint_is_the_best_score_of_each_class_box_containing_the_pixel():
    uv = np.array([[10, 10], [50, 50], [100, 100], [30, 30], [200, 200]], dtype=float)
    visible = np.array([True, True, True, True, False])
    boxes = np.array([[0, 0, 60, 60],          # car 0.9: points 0, 1, 3
                      [20, 20, 40, 40],        # car 0.5: point 3, but 0.9 wins
                      [40, 40, 120, 120],      # pedestrian 0.7: points 1, 2
                      [90, 90, 300, 300],      # cyclist 0.05: below min_score
                      [0, 0, 300, 300]])       # label 7: not one of ours
    scores = np.array([0.9, 0.5, 0.7, 0.05, 0.99])
    labels = np.array([0, 0, 1, 2, 7])
    p = paint_pixels(uv, visible, boxes, scores, labels, 3, min_score=0.1)
    np.testing.assert_allclose(p, [[0.9, 0, 0], [0.9, 0.7, 0], [0, 0.7, 0], [0.9, 0, 0], [0, 0, 0]])
    assert p.dtype == np.float32
    edge = paint_pixels(np.array([[60.0, 0.0]]), np.array([True]), boxes[:1], scores[:1], labels[:1], 3)
    assert edge[0, 0] == pytest.approx(0.9)                 # box edges count as inside
    assert paint_pixels(uv, visible, np.zeros((0, 4)), [], [], 3).sum() == 0


def test_paint_cloud_projects_points_and_leaves_hidden_ones_unpainted():
    ds = KITTIDataset(FIXTURE, load_image=False, fov_only=False)
    fid = ds.frame_ids[0]
    calib = ds.get_calib(fid)
    pts = ds.get_points(fid, calib)
    h, w = ds.get_image_shape(fid)
    whole = np.array([[0, 0, w, h]], dtype=float)
    p = paint_cloud(pts, calib, (h, w), whole, [0.6], [1], 3)
    _, _, visible = calib.project_lidar_to_image(pts[:, :3], (h, w))
    assert visible.any() and (~visible).any()
    np.testing.assert_allclose(p[visible, 1], 0.6)
    assert p[~visible].sum() == 0 and p[:, [0, 2]].sum() == 0


def _boxes_around_objects(ds, fid):
    """2D boxes around the frame's labelled objects, as a camera would give them: their 3D boxes
    projected (the fixture's label rows carry 2D boxes that do not match its synthetic points)."""
    from perceptnet.models.fusion import boxes_lidar_to_image_rois

    calib = ds.get_calib(fid)
    boxes3d, labels, _ = ds.get_labels_lidar(fid, calib)
    rois, valid = boxes_lidar_to_image_rois(boxes3d, calib, ds.get_image_shape(fid))
    return {"boxes": rois[valid], "scores": np.linspace(0.9, 0.5, valid.sum()), "labels": labels[valid],
            "image_hw": ds.get_image_shape(fid), "camera": int(fid[-1]) % 2}


@pytest.fixture()
def cache_path(tmp_path):
    ds = KITTIDataset(FIXTURE, load_image=False)
    frames = {fid: _boxes_around_objects(ds, fid) for fid in ds.frame_ids}
    meta = {"classes": list(CLASSES), "split": "fixture",
            "cameras": [{"weights": "fold0.pt", "trained_on": "f0"}, {"weights": "fold1.pt", "trained_on": "f1"}]}
    path = tmp_path / "detections_2d" / "fixture.npz"
    DetectionCache.from_frames(frames, meta).save(path)
    return path


def test_detection_cache_round_trip(cache_path):
    c = DetectionCache.load(cache_path)
    ds = KITTIDataset(FIXTURE, load_image=False)
    assert c.frame_ids == sorted(ds.frame_ids) and len(c) == len(ds)
    boxes, scores, labels, hw = c.get(ds.frame_ids[0])
    want = _boxes_around_objects(ds, ds.frame_ids[0])
    np.testing.assert_allclose(boxes, want["boxes"], atol=1e-4)
    assert labels.tolist() == want["labels"].tolist() and hw == ds.get_image_shape(ds.frame_ids[0])
    assert c.camera_of(ds.frame_ids[1])["weights"] == "fold1.pt"
    with pytest.raises(KeyError, match="not in the 2D detection cache"):
        c.get("999999")
    with np.load(cache_path) as d:                               # stored without pickled objects
        assert set(d.files) >= {"frame_ids", "boxes", "meta"} and d["frame_ids"].dtype.kind == "U"
    with pytest.raises(ValueError, match="classes"):
        Painter(c, ("Car", "Pedestrian"))


def test_painted_scan_has_one_column_per_class(cache_path):
    c = DetectionCache.load(cache_path)
    painted = KITTIDataset(FIXTURE, load_image=False, painter=Painter(c, CLASSES))
    plain = KITTIDataset(FIXTURE, load_image=False)
    s, s0 = painted[0], plain[0]
    assert s["paint_channels"] == 3 and s["points"].shape == (s0["points"].shape[0], 7)
    np.testing.assert_array_equal(s["points"][:, :4].numpy(), s0["points"].numpy())
    pts = s["points"].numpy()
    inside = points_in_boxes(pts[:, :3], s["boxes_3d"].numpy())
    for k, lbl in enumerate(s["labels"].tolist()):            # an object's points carry its class's paint
        assert (pts[inside[:, k], 4 + lbl] > 0).mean() > 0.9
    off = KITTIDataset(FIXTURE, load_image=False, paint_off=True)[0]
    assert off["points"].shape[1] == 7 and off["points"][:, 4:].abs().sum() == 0
    dropped = camera_dropout(s)
    assert dropped["image"] is None and dropped["points"][:, 4:].abs().sum() == 0
    np.testing.assert_array_equal(dropped["points"][:, :4].numpy(), pts[:, :4])
    assert s["points"][:, 4:].abs().sum() > 0                  # camera_dropout copied, did not zero in place
    with pytest.raises(ValueError, match="beam simulation"):
        KITTIDataset(FIXTURE, load_image=False, augment=True, painter=Painter(c, CLASSES),
                     beam_sim={"prob": 0.5}, gt_sampler=type("S", (), {"rings": True})())


def test_pedestrian_only_paint_keeps_that_column(cache_path, tmp_path):
    """A10: painting.channels picks the classes that get a column; the others are not painted."""
    c = DetectionCache.load(cache_path)
    full = Painter(c, CLASSES, calib_dir=FIXTURE / "training" / "calib")
    ped = Painter(c, CLASSES, calib_dir=FIXTURE / "training" / "calib", channels=["Pedestrian"])
    assert ped.channels == 1 and ped.channel_names == ("Pedestrian",)
    s_full = KITTIDataset(FIXTURE, load_image=False, painter=full)[0]
    s_ped = KITTIDataset(FIXTURE, load_image=False, painter=ped)[0]
    assert s_ped["paint_channels"] == 1 and s_ped["points"].shape[1] == 5
    np.testing.assert_array_equal(s_ped["points"][:, 4].numpy(), s_full["points"][:, 5].numpy())
    assert s_ped["points"][:, 4].abs().sum() > 0
    off = KITTIDataset(FIXTURE, load_image=False, paint_off=True, paint_channels=1)[0]
    assert off["points"].shape[1] == 5 and off["points"][:, 4].abs().sum() == 0
    assert camera_dropout(s_ped)["points"][:, 4].abs().sum() == 0
    # pasted objects get the same single column
    ds = KITTIDataset(FIXTURE, load_image=False, fov_only=False)
    build_gt_database(ds, tmp_path / "db", tmp_path / "dbinfos.pkl", log_every=0)
    sampler = GTSampler(tmp_path / "dbinfos.pkl", CLASSES, {"Car": 5, "Pedestrian": 3, "Cyclist": 3}, seed=0,
                        skip_difficulty=())
    info = sampler.pools["Pedestrian"][0]
    rel = np.fromfile(sampler.db_dir / info["path"], dtype=np.float32).reshape(-1, 4)
    np.testing.assert_allclose(ped.paint_object(info, rel), full.paint_object(info, rel)[:, [1]])
    pts, _, _ = sampler(s_ped["points"].numpy(), s_ped["boxes_3d"].numpy(), s_ped["labels"].numpy(),
                        paint=ped.paint_object, rng=np.random.default_rng(0))
    assert pts.shape[1] == 5
    # config: the column count follows the channels; a bare class name is a one-class list
    cfg = {"dataset": {"classes": list(CLASSES)}, "model": {"num_point_features": 7},
           "painting": {"enabled": True, "train_cache": str(cache_path), "channels": "Pedestrian"}}
    with pytest.raises(ValueError, match="num_point_features must be 5"):
        check_point_features(cfg)
    cfg["model"]["num_point_features"] = 5
    assert check_point_features(cfg) == 1 and build_painter(cfg, FIXTURE, "train").channel_names == ("Pedestrian",)
    for bad in (["Truck"], []):
        with pytest.raises(ValueError, match="painting.channels"):
            Painter(c, CLASSES, channels=bad)


def test_pasted_objects_carry_the_paint_of_their_source_frame(cache_path, tmp_path):
    ds = KITTIDataset(FIXTURE, load_image=False, fov_only=False)
    build_gt_database(ds, tmp_path / "db", tmp_path / "dbinfos.pkl", log_every=0)
    painter = Painter(DetectionCache.load(cache_path), CLASSES, calib_dir=FIXTURE / "training" / "calib")
    sampler = GTSampler(tmp_path / "dbinfos.pkl", CLASSES, {"Car": 5, "Pedestrian": 3, "Cyclist": 3}, seed=0,
                        skip_difficulty=())
    info = sampler.pools["Pedestrian"][0]
    rel = np.fromfile(sampler.db_dir / info["path"], dtype=np.float32).reshape(-1, 4)
    src_calib = ds.get_calib(info["frame_id"])
    want = painter.paint(info["frame_id"], rel[:, :3] + info["box"][:3], src_calib)
    np.testing.assert_allclose(painter.paint_object(info, rel), want)
    assert (want[:, 1] > 0).mean() > 0.5                       # the pedestrian's own box painted it

    scene = KITTIDataset(FIXTURE, load_image=False, painter=painter)[0]
    pts, boxes, labels = sampler(scene["points"].numpy(), scene["boxes_3d"].numpy(), scene["labels"].numpy(),
                                 paint=painter.paint_object, rng=np.random.default_rng(0))
    assert pts.shape[1] == 7 and len(boxes) > len(scene["boxes_3d"])
    sampler.rings = True                                       # as for beam simulation
    with pytest.raises(ValueError, match="rings or paint"):
        sampler(scene["points"].numpy(), scene["boxes_3d"].numpy(), scene["labels"].numpy(), paint=painter.paint_object)


def test_paint_dropout_zeroes_whole_frames_reproducibly(cache_path):
    def sample(rate, epoch, seed=0):
        ds = KITTIDataset(FIXTURE, load_image=False, augment=True, painter=Painter(DetectionCache.load(cache_path),
                                                                                    CLASSES),
                          paint_dropout=rate, seed=seed, augment_cfg={"flip_prob": 0.0, "rot_range": (0, 0),
                                                                      "scale_range": (1, 1)})
        return ds[(epoch, 0)]["points"][:, 4:].abs().sum().item()

    assert sample(1.0, 0) == 0 and sample(0.0, 0) > 0
    outcomes = [sample(0.5, e) == 0 for e in range(12)]
    assert any(outcomes) and not all(outcomes)                  # about half the epochs lose the camera
    assert outcomes == [sample(0.5, e) == 0 for e in range(12)]  # and the same ones every time
    assert KITTIDataset(FIXTURE, load_image=False, paint_dropout=1.0).paint_dropout == 0.0   # training only


def test_config_checks(cache_path):
    cfg = {"dataset": {"classes": list(CLASSES)}, "model": {"num_point_features": 4}, "painting": {"enabled": False}}
    assert check_point_features(cfg) == 0 and build_painter(cfg, FIXTURE, "train") is None
    cfg["painting"] = {"enabled": True, "train_cache": str(cache_path), "eval_cache": None}
    with pytest.raises(ValueError, match="num_point_features must be 7"):
        check_point_features(cfg)
    cfg["model"]["num_point_features"] = 7
    assert len(build_painter(cfg, FIXTURE, "train").cache) == 2
    with pytest.raises(ValueError, match="eval_cache"):
        build_painter(cfg, FIXTURE, "eval")
    with pytest.raises(FileNotFoundError, match="cache_detections_2d"):
        build_painter(cfg, FIXTURE, "eval", cache="missing.npz")


def test_cache_script_refuses_a_camera_that_trained_on_the_frames(tmp_path):
    from perceptnet.data.kitti_dataset import read_split

    mod = _script("cache_detections_2d")
    args = mod.parse_args(["--split", "dev", "--camera", "w.pt", "--camera-split", "train", "--out", "x.npz"])
    with pytest.raises(SystemExit, match="memorized"):                 # dev is part of train
        mod.assign_cameras(args, read_split("dev"))
    args = mod.parse_args(["--split", "dev", "--camera", "w.pt", "--camera-split", "train_core", "--out", "x.npz"])
    route, _ = mod.assign_cameras(args, read_split("dev"))          # train_core's camera never saw dev
    assert set(route.values()) == {0}
    args = mod.parse_args(["--split", "dev", "--camera", "w.pt", "--out", "x.npz"])
    with pytest.raises(SystemExit, match="--camera-split"):
        mod.assign_cameras(args, ["000001"])
    f0, f1 = tmp_path / "f0.txt", tmp_path / "f1.txt"
    f0.write_text("000001\n000002\n")
    f1.write_text("000003\n")
    args = mod.parse_args(["--camera-folds", "w0.pt", "w1.pt", "--fold-splits", str(f0), str(f1), "--out", "x.npz"])
    route, cams = mod.assign_cameras(args, ["000001", "000002", "000003"])
    assert route == {"000001": 1, "000002": 1, "000003": 0}     # each frame by the other fold's camera
    assert [c["trained_on"] for c in cams] == [str(f0), str(f1)]


@pytest.mark.parametrize("channels", [None, "Pedestrian"])       # A8's three columns, A10's one
def test_one_training_step_and_an_evaluation_on_painted_points(cache_path, tmp_path, capsys, channels):
    sets = ["painting.enabled=true", f"painting.train_cache={cache_path}", f"painting.eval_cache={cache_path}",
            f"model.num_point_features={7 if channels is None else 5}"]
    if channels is not None:
        sets.append(f"painting.channels={channels}")
    _script("train_lidar").main(["--smoke", "--device", "cpu", "--set", *sets])
    assert "[smoke] OK" in capsys.readouterr().out
    out = tmp_path / "eval.json"
    _script("evaluate").main(["--smoke", "--device", "cpu", "--workers", "0", "--out", str(out), "--set", *sets])
    assert json.loads(out.read_text())["paint"]["split"] == "fixture"
    _script("evaluate").main(["--smoke", "--device", "cpu", "--workers", "0", "--out", str(out), "--no-paint",
                              "--set", *sets])
    assert json.loads(out.read_text())["paint"] == "off"
