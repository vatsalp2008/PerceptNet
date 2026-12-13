"""KITTI tracking loader + detector->AB3DMOT->CLEAR-MOT plumbing on a synthetic sequence."""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from perceptnet.data.kitti_tracking import KittiTrackingSequence, load_tracking_calib

CALIB = (Path(__file__).parent / "fixtures" / "mini_kitti" / "training" / "calib" / "000000.txt").read_text()


def make_sequence(root: Path, n_frames: int = 5) -> None:
    tr = root / "training"
    for d in ("velodyne/0000", "image_02/0000", "label_02", "calib"):
        (tr / d).mkdir(parents=True, exist_ok=True)
    # tracking calib format: "R_rect" / "Tr_velo_cam" keys, no colon on those lines
    calib = CALIB.replace("R0_rect:", "R_rect").replace("Tr_velo_to_cam:", "Tr_velo_cam")
    (tr / "calib" / "0000.txt").write_text(calib)
    rows = []
    rng = np.random.default_rng(0)
    for f in range(n_frames):
        cv2.imwrite(str(tr / "image_02" / "0000" / f"{f:06d}.png"), np.zeros((375, 1242, 3), np.uint8))
        pts = [np.c_[rng.uniform(5, 40, (500, 1)), rng.uniform(-5, 5, (500, 1)), rng.uniform(-1.5, 0, (500, 1)),
                     rng.random((500, 1))]]
        for tid, (x_cam, z_cam) in enumerate([(-2.0, 15.0 + f), (3.0, 25.0 + f)]):
            rows.append(f"{f} {tid} Car 0 0 -1.57 500 150 560 220 1.5 1.6 4.0 {x_cam} 1.65 {z_cam} -1.57")
        rows.append(f"{f} -1 DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10")
        np.concatenate(pts).astype(np.float32).tofile(tr / "velodyne" / "0000" / f"{f:06d}.bin")
    (tr / "label_02" / "0000.txt").write_text("\n".join(rows) + "\n")


def test_tracking_calib_and_labels(tmp_path):
    make_sequence(tmp_path)
    seq = KittiTrackingSequence(tmp_path, "0")
    assert seq.seq == "0000" and len(seq) == 5
    calib = load_tracking_calib(tmp_path / "training" / "calib" / "0000.txt")
    assert calib.P2.shape == (3, 4)
    g = seq.gt(2)
    assert g["ids"].tolist() == [0, 1] and list(g["names"]) == ["Car", "Car"]
    assert np.allclose(g["boxes"][:, 0], [17.27, 27.27], atol=0.1)       # cam z + frame, in LiDAR x
    assert len(seq.points(0)) > 0


def test_oracle_tracking_is_perfect(tmp_path):
    make_sequence(tmp_path)
    spec = importlib.util.spec_from_file_location("track", Path(__file__).parents[1] / "scripts" / "track.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "mot.json"
    mod.main(["--root", str(tmp_path), "--seqs", "0", "--oracle", "--classes", "Car", "--out", str(out)])
    car = json.loads(out.read_text())["summary"]["Car"]
    assert car["MOTA"] == 1.0 and car["IDS"] == 0 and car["FP"] == 0 and car["num_gt"] == 10


def test_missing_scans_and_annotations(tmp_path):
    make_sequence(tmp_path)
    (tmp_path / "training" / "velodyne" / "0000" / "000003.bin").unlink()      # like sequence 0001
    seq = KittiTrackingSequence(tmp_path, "0")
    assert len(seq) == 5 and not seq.has_points(3) and seq.points(3).shape == (0, 4)
    assert seq.poses is None and seq.ego_motion(0, 1) is None                  # no OXTS file
    a = seq.annotations(2)
    assert list(a["types"]) == ["car", "car", "dontcare"] and a["ids"].tolist() == [0, 1, -1]
    assert np.isnan(a["boxes"][2]).all() and np.allclose(a["boxes"][:2], seq.gt(2)["boxes"])


def test_ego_motion_from_oxts(tmp_path):
    make_sequence(tmp_path, n_frames=3)
    tr = tmp_path / "training"
    calib = (tr / "calib" / "0000.txt").read_text()
    (tr / "calib" / "0000.txt").write_text(calib + "Tr_imu_velo 1 0 0 0 0 1 0 0 0 0 1 0\n")
    row = np.zeros(30)
    row[:3] = 49.0, 8.4, 110.0                       # heading east (yaw 0), then 1e-4 deg further east
    rows = np.stack([row, row, row])
    rows[1:, 1] += 1e-4
    (tr / "oxts").mkdir()
    np.savetxt(tr / "oxts" / "0000.txt", rows)
    seq = KittiTrackingSequence(tmp_path, "0")
    T = seq.ego_motion(0, 1)
    east = np.cos(np.radians(49.0)) * 1e-4 * np.pi * 6378137.0 / 180.0
    # a static point 10 m ahead at frame 0 is (10 - east) m ahead at frame 1
    assert np.allclose(T @ [10.0, 0.0, 0.0, 1.0], [10.0 - east, 0.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(seq.ego_motion(1, 2), np.eye(4), atol=1e-9)


def test_plot_tracks_from_saved_results(tmp_path):
    make_sequence(tmp_path, n_frames=4)
    tr = tmp_path / "training"
    (tr / "calib" / "0000.txt").write_text((tr / "calib" / "0000.txt").read_text() + "Tr_imu_velo 1 0 0 0 0 1 0 0 0 0 1 0\n")
    row = np.zeros(30)
    row[:3] = 49.0, 8.4, 110.0
    (tr / "oxts").mkdir()
    np.savetxt(tr / "oxts" / "0000.txt", np.stack([row] * 4))

    def load(name):
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    load("track").main(["--root", str(tmp_path), "--seqs", "0", "--oracle", "--classes", "Car",
                        "--out", str(tmp_path / "mot.json"), "--save-dir", str(tmp_path / "res")])
    assert (tmp_path / "res" / "0000.txt").read_text().count("\n") == 8          # 2 cars x 4 frames
    out = tmp_path / "tracks.png"
    load("plot_tracks").main(["--root", str(tmp_path), "--seq", "0", "--results", str(tmp_path / "res"),
                              "--classes", "car", "--out", str(out)])
    assert out.stat().st_size > 10_000
    both = tmp_path / "both.png"                                                  # one panel per run
    load("plot_tracks").main(["--root", str(tmp_path), "--seq", "0", "--results", str(tmp_path / "res"),
                              str(tmp_path / "res"), "--labels", "a", "b", "--summary", str(tmp_path / "mot.json"),
                              "--classes", "car", "--out", str(both)])
    assert both.stat().st_size > out.stat().st_size


def test_plot_tracks_keeps_tracks_the_mot_metrics_count(tmp_path):
    spec = importlib.util.spec_from_file_location("plot_tracks", Path(__file__).parents[1] / "scripts" / "plot_tracks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    box = "-1.57 500 150 560 220 1.5 1.6 4.0 1.0 1.65 20.0 -1.57"
    rows = [f"{f} 1 Car 0 0 {box} 0.9" for f in range(5)]                          # confident, long
    rows += [f"{f} 2 Car 0 0 {box} 0.2" for f in range(5)]                          # low average score
    rows += [f"{f} 3 Car 0 0 {box} 0.9" for f in range(2)]                          # too short
    rows += [f"{f} 4 Pedestrian 0 0 {box} 0.3" for f in range(5)]                   # other class's threshold
    (tmp_path / "0000.txt").write_text("\n".join(rows) + "\n")
    summary = tmp_path / "mot.json"
    summary.write_text(json.dumps({"summary": {"Car": {"best_threshold": 0.5}, "Pedestrian": {"best_threshold": 0.25}}}))
    thr = mod.summary_thresholds(summary)
    kept = mod.load_results(tmp_path / "0000.txt", {"car", "pedestrian"}, thr, min_frames=3)
    assert sorted(kept) == [1, 4]
    assert sorted(mod.load_results(tmp_path / "0000.txt", {"car"})) == [1, 2, 3]   # no filter by default


def test_render_tracks_video_frames(tmp_path):
    """Tracks render as projected 3D boxes in their track colour, next to a bird's-eye view."""
    make_sequence(tmp_path, n_frames=3)
    tr = tmp_path / "training"
    (tr / "calib" / "0000.txt").write_text((tr / "calib" / "0000.txt").read_text() + "Tr_imu_velo 1 0 0 0 0 1 0 0 0 0 1 0\n")
    row = np.zeros(30)
    row[:3] = 49.0, 8.4, 110.0
    (tr / "oxts").mkdir()
    np.savetxt(tr / "oxts" / "0000.txt", np.stack([row] * 3))

    def load(name):
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    load("track").main(["--root", str(tmp_path), "--seqs", "0", "--oracle", "--classes", "Car",
                        "--out", str(tmp_path / "mot.json"), "--save-dir", str(tmp_path / "res")])
    video = load("render_tracks_video")
    video.main(["--root", str(tmp_path), "--seq", "0", "--results", str(tmp_path / "res"), "--classes", "car",
                "--min-frames", "1", "--frames-dir", str(tmp_path / "frames")])
    frames = sorted((tmp_path / "frames").glob("*.png"))
    assert len(frames) == 3
    img = cv2.imread(str(frames[1]))
    canvas = video.BevCanvas(375)
    assert img.shape == (375, 1242 + canvas.w, 3)            # camera view + bird's-eye panel
    ids = {int(line.split()[1]) for line in (tmp_path / "res" / "0000.txt").read_text().splitlines()}
    for tid in ids:                                           # every track drawn in its colour, on both panels
        mask = np.all(img == np.array(video.track_color(tid), np.uint8), axis=2)
        assert mask[:, :1242].any() and mask[:, 1242:].any()


def test_detection_cache_round_trip(tmp_path):
    import importlib.util

    make_sequence(tmp_path)
    spec = importlib.util.spec_from_file_location("track", Path(__file__).resolve().parent.parent / "scripts" / "track.py")
    track = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(track)
    seq = KittiTrackingSequence(tmp_path, "0")
    calls = []

    def detect(seq_, frame):
        calls.append(frame)
        g = seq_.gt(frame)
        return {"boxes": g["boxes"], "scores": np.full(len(g["ids"]), 0.7), "names": g["names"]}

    cache = tmp_path / "det" / "0000.npz"
    first = track.cached_detections(cache, seq, detect, ("Car",))
    n = len(calls)
    again = track.cached_detections(cache, seq, None, ("Car",))          # no detector needed now
    assert len(calls) == n and cache.exists()
    for f in seq.frames:
        a, b = first(seq, f), again(seq, f)
        assert np.allclose(a["boxes"], b["boxes"]) and list(a["names"]) == list(b["names"])
        assert np.allclose(a["boxes"], seq.gt(f)["boxes"])
    assert track.expand_seqs(["tune", "0001"])[-1] == "0001" and len(track.expand_seqs(["val"])) == 11


def test_tracker_tuning_runs_on_cached_detections(tmp_path):
    import importlib.util

    from perceptnet.tracking.tracker import load_tracking_profile

    make_sequence(tmp_path, n_frames=6)
    repo = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("track", repo / "scripts" / "track.py")
    track = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(track)
    seq = KittiTrackingSequence(tmp_path, "0")
    rng = np.random.default_rng(0)

    def noisy(seq_, frame):                                           # GT with jitter and misses
        g = seq_.gt(frame)
        keep = rng.random(len(g["ids"])) > 0.2
        return {"boxes": g["boxes"][keep] + rng.normal(0, 0.05, (keep.sum(), 7)) * [1, 1, 1, 0, 0, 0, 0],
                "scores": rng.uniform(0.3, 0.9, keep.sum()), "names": g["names"][keep]}

    track.cached_detections(tmp_path / "det" / "0000.npz", seq, noisy, ("Car",))
    cfg = tmp_path / "tracking.yaml"
    cfg.write_text((repo / "configs" / "tracking.yaml").read_text())
    spec = importlib.util.spec_from_file_location("tune_tracker", repo / "scripts" / "tune_tracker.py")
    tune = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tune)
    tune.main(["--root", str(tmp_path), "--det-cache", str(tmp_path / "det"), "--seqs", "0", "--classes", "Car",
               "--tracking-config", str(cfg), "--out", str(tmp_path / "tune.json"), "--write"])
    report = json.loads((tmp_path / "tune.json").read_text())["classes"]["Car"]
    assert report["mota"] >= report["spec_mota"] - 0.005 and report["tried"] > 20
    tuned = load_tracking_profile(cfg, "tuned", ("Car",))["Car"]
    assert tuned.iou_threshold == 0.1 and tuned.max_age == 3               # the spec's gate and age stay
    assert load_tracking_profile(cfg, "spec", ("Car",))["Car"].coast_frames == 0


def test_tracker_inputs_take_the_better_detections_only_when_held_out_agrees(tmp_path):
    import importlib.util
    import shutil

    make_sequence(tmp_path, n_frames=6)
    tr = tmp_path / "training"
    for d in ("velodyne", "image_02"):
        shutil.copytree(tr / d / "0000", tr / d / "0001")
    for d in ("label_02", "calib"):
        shutil.copy(tr / d / "0000.txt", tr / d / "0001.txt")
    repo = Path(__file__).resolve().parent.parent

    def load(name):
        spec = importlib.util.spec_from_file_location(name, repo / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    track = load("track")
    rng = np.random.default_rng(0)

    def detections(miss):
        def detect(seq_, frame):
            g = seq_.gt(frame)
            keep = rng.random(len(g["ids"])) >= miss
            return {"boxes": g["boxes"][keep], "scores": np.full(int(keep.sum()), 0.8), "names": g["names"][keep]}
        return detect

    for name, miss in (("today", 0.6), ("better", 0.0)):
        for s in ("0", "1"):
            seq = KittiTrackingSequence(tmp_path, s)
            track.cached_detections(tmp_path / name / f"{seq.seq}.npz", seq, detections(miss), ("Car",))
    sources = [f"today={tmp_path / 'today'}", f"better={tmp_path / 'better'}"]
    out = tmp_path / "inputs.json"
    load("compare_tracker_inputs").main(["--root", str(tmp_path), "--sources", *sources, "--seqs", "0", "1",
                                         "--classes", "Car", "--out", str(out)])
    car = json.loads(out.read_text())["classes"]["Car"]
    assert car["sources"]["better"]["mota"] > car["sources"]["today"]["mota"] + 0.005
    assert car["best"] == car["chosen"] == "better"
    for row in car["sources"].values():                 # errors per sequence, at the pooled threshold
        errors = row["errors"]
        n_err = sum(e["FN"] + e["FP"] + e["IDS"] for e in errors)
        assert 1 - n_err / sum(e["num_gt"] for e in errors) == pytest.approx(row["mota"])
    held = car["held_out_pooled"]                       # diagnostic: chosen without each held-out sequence
    assert held["picks"] == ["better", "better"] and held["mota_pick"] > held["mota_base"]
    assert held["mota"]["better"] == held["mota_pick"] and held["mota"]["today"] == held["mota_base"]
    # one sequence: nothing can be held out, so today's input stays
    load("compare_tracker_inputs").main(["--root", str(tmp_path), "--sources", *sources, "--seqs", "0",
                                         "--classes", "Car", "--out", str(out)])
    assert json.loads(out.read_text())["classes"]["Car"]["chosen"] == "today"


def test_node_tracking_check_scores_the_nodes_tracks(tmp_path):
    import importlib.util

    import torch

    from perceptnet.evaluation.kitti_mot import eval_kitti_mot
    from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig
    from perceptnet.models.perceptnet import PerceptNet
    from perceptnet.tracking.tracker import load_tracking_profile

    make_sequence(tmp_path, n_frames=4)
    repo = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("node_tracking_check", repo / "scripts" / "node_tracking_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    cfg = PointPillarsConfig(pc_range=(0.0, -12.8, -3.0, 32.0, 12.8, 1.0), backbone_layer_nums=(1, 1, 1),
                             max_points_per_pillar=8, max_pillars=2000)
    net = PerceptNet(PointPillars(cfg).eval(), score_threshold=0.0, max_detections=10)     # untrained, LiDAR only
    seq = KittiTrackingSequence(tmp_path, "0", fov_only=False)
    configs = load_tracking_profile(repo / "configs" / "tracking.yaml", "tuned", ("Car", "Pedestrian", "Cyclist"))
    with torch.no_grad():
        frames = mod.node_tracks(net, seq, configs, conf=0.0)
    assert len(frames) == len(seq) and set(frames[0]) == {"ids", "types", "boxes", "bbox", "scores", "hits"}
    gts = [[seq.annotations(f) for f in seq.frames]]
    assert "MOTA" in eval_kitti_mot(gts, [frames], "car")                        # the evaluator takes them
