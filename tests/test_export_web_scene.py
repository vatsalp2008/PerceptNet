"""scripts/export_web_scene.py: binary layouts, point selection, the node's tracks, a whole export."""

import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from perceptnet.data.gt_sampling import points_in_boxes
from perceptnet.data.kitti_tracking import KittiTrackingSequence
from perceptnet.tracking.tracker import load_tracking_profile

REPO = Path(__file__).resolve().parent.parent


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp = load_script("export_web_scene", REPO / "scripts" / "export_web_scene.py")
make_sequence = load_script("_tracking_fixture", Path(__file__).parent / "test_kitti_tracking.py").make_sequence
CLASSES = ("Car", "Pedestrian", "Cyclist")


def test_chunk_round_trip():
    rng = np.random.default_rng(0)
    frames = [(rng.uniform(-60, 60, (n, 3)), rng.integers(0, 256, n).astype(np.uint8)) for n in (5, 0, 17)]
    back = exp.unpack_chunk(exp.pack_chunk(frames, 0.01), 0.01)
    assert [len(a) for _, a in back] == [5, 0, 17]
    for (p, a), (q, b) in zip(frames, back):
        assert np.abs(p - q).max(initial=0) <= 0.005 + 1e-9
        assert np.array_equal(a, b)


def test_quantize_refuses_overflow():
    with pytest.raises(ValueError):
        exp.quantize(np.array([[400.0, 0, 0]]), 0.01)


def test_voxel_downsample_keeps_the_first_point_per_cell():
    pts = np.array([[0.01, 0, 0], [0.02, 0, 0], [0.5, 0, 0], [0.03, 0.01, 0]])
    assert exp.voxel_downsample(pts, 0.1).tolist() == [0, 2]


def test_select_points_keeps_object_points_and_caps_the_rest():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-20, 20, (5000, 3))
    on_obj = np.zeros(len(pts), bool)
    on_obj[:30] = True
    a = exp.select_points(pts, on_obj, 0.05, 1000, seed=3)
    assert set(range(30)) <= set(a.tolist())
    assert len(a) == 1000 and np.all(np.diff(a) > 0)
    assert np.array_equal(a, exp.select_points(pts, on_obj, 0.05, 1000, seed=3))


def test_point_attr_packs_intensity_and_view():
    attr = exp.point_attr(np.array([0.0, 1.0, 0.5]), np.array([False, True, True]))
    assert attr.tolist() == [0, 255, 128 + 63]


def test_height_above_road_uses_the_nearest_path_point():
    path = np.array([[0.0, 0, 1.73], [10.0, 0, 2.73]])          # the road climbs 1 m
    pts = np.array([[1.0, 2.0, 1.0], [9.0, -1.0, 1.5]])
    assert np.allclose(exp.height_above_road(pts, path), [1.0, 0.5])


def test_object_mask_equals_the_full_point_in_box_test():
    rng = np.random.default_rng(2)
    pts = rng.uniform(-10, 10, (3000, 3))
    boxes = np.array([[2.0, 1.0, 0.0, 4.0, 1.8, 1.5, 0.4], [-5.0, -3.0, 0.5, 0.8, 0.6, 1.7, -1.1]])
    expected = points_in_boxes(pts, exp.grow(boxes, 0.2)).any(axis=1)
    assert np.array_equal(exp.object_mask(pts, boxes, 0.2), expected)


def gt_detector(seq, frame):
    g = seq.gt(frame, CLASSES)
    return {"boxes": g["boxes"], "scores": np.full(len(g["boxes"]), 0.9), "names": g["names"].astype(object)}


def test_replayed_tracks_are_the_tracking_scripts_tracks(tmp_path):
    make_sequence(tmp_path, n_frames=6)
    seq = KittiTrackingSequence(tmp_path, "0")
    configs = load_tracking_profile(REPO / "configs" / "tracking.yaml", "tuned", CLASSES)
    track = load_script("track", REPO / "scripts" / "track.py")
    ref = track.run_sequence(seq, gt_detector, CLASSES, configs)
    reported, published = exp.replay_tracks(seq, gt_detector, configs, publisher=None)
    assert published == reported
    for fr, mine in zip(ref, reported):
        assert len(fr["boxes"]) == len(mine)
        assert np.allclose(np.sort(fr["boxes"], axis=0), np.sort(np.array([t.box for t in mine]).reshape(-1, 7), axis=0))


def test_export_scene_writes_a_readable_scene(tmp_path):
    make_sequence(tmp_path, n_frames=4)
    tr = tmp_path / "training"
    calib = tr / "calib" / "0000.txt"
    calib.write_text(calib.read_text() + "Tr_imu_velo 1 0 0 0 0 1 0 0 0 0 1 0\n")
    (tr / "oxts").mkdir()
    rows = [[49.0, 8.4 + 1e-5 * f, 110.0, 0, 0, 0, 0, 0, 5.0] + [0] * 21 for f in range(4)]
    (tr / "oxts" / "0000.txt").write_text("\n".join(" ".join(str(v) for v in r) for r in rows) + "\n")
    configs = load_tracking_profile(REPO / "configs" / "tracking.yaml", "tuned", CLASSES)
    out = tmp_path / "scene"
    rep = exp.export_scene(tmp_path, "0", gt_detector, configs, lambda: None, out, chunk=3, max_points=200,
                           map_every=1, extra_sets={"camera_off": gt_detector},
                           extra_meta={"camera_off": exp.SCENARIO_META["camera_off"]})
    scene = json.loads((out / "scene.json").read_text())
    assert scene["track_sets"]["camera_off"]["camera_off"] is True
    assert all(f["camera_off"] == f["live"] for f in scene["frames"])
    assert all(len(r) == 13 and r[12] == 0 for f in scene["frames"][1:] for r in f["live"])
    assert scene["n_frames"] == rep["frames"] == 4
    assert len(scene["frames"]) == len(scene["poses"]) == 4 and len(scene["chunks"]) == 2
    assert all(len(f["live"]) == len(f["all"]) == 2 for f in scene["frames"][1:])
    assert scene["ego_speed"] == [5.0] * 4
    counts = []
    for c in scene["chunks"]:
        counts += [len(a) for _, a in exp.unpack_chunk((out / c).read_bytes(), scene["point_scale"])]
    assert len(counts) == 4 and 0 < max(counts) <= 200
    data = (out / "map.bin").read_bytes()
    n = struct.unpack_from("<I", data)[0]
    assert n == scene["map"]["points"] and len(data) == 4 + 7 * n
    assert len(list((out / "images").glob("*.jpg"))) == 4
