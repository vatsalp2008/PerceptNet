"""perceptnet.ros2.pipeline: the node's per-scan work runs and is timed without ROS."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from perceptnet.data.calibration import Calibration
from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig
from perceptnet.models.perceptnet import PerceptNet
from perceptnet.ros2.conversions import EgoMotion, StampBuffer, xyzi_to_pointcloud2_fields
from perceptnet.ros2.pipeline import NODE_GROUPS, ScanProcessor

FIXTURE = Path(__file__).parent / "fixtures" / "mini_kitti" / "training"


def stamp(ns):
    return SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def scan_msg(points, ns):
    fields, step, data = xyzi_to_pointcloud2_fields(points)
    return SimpleNamespace(fields=fields, point_step=step, data=data, is_bigendian=False,
                           header=SimpleNamespace(stamp=stamp(ns), frame_id="velodyne"))


def image_msg(bgr, ns):
    h, w = bgr.shape[:2]
    return SimpleNamespace(encoding="bgr8", height=h, width=w, step=3 * w, data=bgr.tobytes(),
                           header=SimpleNamespace(stamp=stamp(ns), frame_id="camera"))


@pytest.fixture(scope="module")
def frame():
    pts = np.fromfile(FIXTURE / "velodyne" / "000000.bin", dtype=np.float32).reshape(-1, 4)
    return pts, cv2.imread(str(FIXTURE / "image_2" / "000000.png")), Calibration.from_file(FIXTURE / "calib" / "000000.txt")


def model():
    torch.manual_seed(0)
    cfg = PointPillarsConfig(pc_range=(0.0, -12.8, -3.0, 32.0, 12.8, 1.0), backbone_layer_nums=(1, 1, 1),
                             max_points_per_pillar=8, max_pillars=2000)
    return PerceptNet(PointPillars(cfg).eval(), score_threshold=0.0, max_detections=10)


def test_lidar_scan_is_detected_tracked_and_timed(frame):
    pts, _, _ = frame
    proc = ScanProcessor(model(), modality="lidar_only", conf=0.0, draw_debug=False)
    first = proc.process_scan(scan_msg(pts, 1_000_000_000))
    second = proc.process_scan(scan_msg(pts, 1_100_000_000))
    assert first.n_points == len(pts) and first.skew_ms is None and first.debug_bgr is None
    assert {t["id"] for t in first.tracks} <= {t["id"] for t in second.tracks}   # same scan: same tracks
    assert {"decode", "fov_crop", "upload", "model", "d2h", "tracking", "objects"} <= set(first.stages_ms)
    groups = first.node_stages_ms()
    assert len(groups) == len(NODE_GROUPS) and abs(sum(groups) - sum(first.stages_ms.values())) < 1e-9
    assert proc.process_scan(scan_msg(np.zeros((0, 4), np.float32), 1)) is None    # empty scan


def test_scan_pairs_its_image_crops_to_the_camera_view_and_draws(frame):
    pts, bgr, calib = frame
    images = StampBuffer(max_skew_ns=50_000_000)
    proc = ScanProcessor(model(), calib, modality="lidar_only", conf=0.0, images=images, ego=EgoMotion(),
                         sync_wait_s=0.0)
    images.add(2_000_000_000 + 5_000_000, image_msg(bgr, 2_005_000_000))           # 5 ms after the scan
    res = proc.process_scan(scan_msg(pts, 2_000_000_000))
    assert res.skew_ms == pytest.approx(5.0) and res.image_frame == "camera"
    _, _, in_view = calib.project_lidar_to_image(pts[:, :3], bgr.shape[:2])
    assert res.n_points == int(in_view.sum()) < len(pts)                           # camera-view crop
    assert res.debug_bgr.shape == bgr.shape
    late = proc.process_scan(scan_msg(pts, 3_000_000_000))                          # image 995 ms away
    assert late.skew_ms == pytest.approx(-995.0) and late.debug_bgr is None
    assert late.n_points == res.n_points                                           # crop keeps the last shape


def test_profiled_scan_reports_model_stages(frame):
    from perceptnet import profiling

    pts, _, _ = frame
    proc = ScanProcessor(model(), modality="lidar_only", conf=0.0, draw_debug=False)
    profiling.enable(True)
    try:
        res = proc.process_scan(scan_msg(pts, 1))
    finally:
        profiling.enable(False)
    assert {"propose/pillarize", "propose/dense", "propose/nms"} <= set(res.model_ms)
    assert res.model_ms["propose"] <= res.stages_ms["model"]


def test_trackers_take_the_models_tracker_input_with_their_class_settings(frame):
    from perceptnet.ros2.pipeline import CLASS_NAMES
    from perceptnet.tracking.tracker import load_tracking_profile

    pts, _, _ = frame
    repo = Path(__file__).resolve().parent.parent
    configs = load_tracking_profile(repo / "configs" / "tracking.yaml", "tuned", CLASS_NAMES)
    net, seen = model(), []

    def tracker_detections(out):                    # e.g. a head's plain re-scoring for pedestrians
        seen.append(len(out["scores"]))
        return {"boxes": torch.tensor([[10.0, 0.0, -1.0, 0.8, 0.6, 1.7, 0.0], [12.0, 3.0, -1.0, 4.0, 1.6, 1.5, 0.0]]),
                "scores": torch.tensor([0.9, -1.0]), "labels": torch.tensor([1, 0])}

    net.tracker_detections = tracker_detections
    proc = ScanProcessor(net, modality="lidar_only", conf=0.5, draw_debug=False, tracker_configs=configs)
    assert [t.config for t in proc.trackers] == [configs[c] for c in CLASS_NAMES]
    tracks = proc.process_scan(scan_msg(pts, 1_000_000_000)).tracks
    assert seen and [t["label"] for t in tracks] == [1]          # the score -1 row never reaches a tracker


def test_the_publisher_decides_which_tracks_leave_the_node(frame):
    from perceptnet.tracking.publish import TrackPublisher

    pts, _, _ = frame
    everything = ScanProcessor(model(), modality="lidar_only", conf=0.0, draw_debug=False)
    nothing = ScanProcessor(model(), modality="lidar_only", conf=0.0, draw_debug=False,
                            publisher=TrackPublisher({0: 2.0, 1: 2.0, 2: 2.0}))      # no score reaches 2
    assert everything.process_scan(scan_msg(pts, 1_000_000_000)).tracks
    assert nothing.process_scan(scan_msg(pts, 1_000_000_000)).tracks == []


def test_tracking_restarts_when_time_jumps_back_or_pauses(frame):
    from perceptnet.tracking.publish import TrackPublisher

    pts, _, _ = frame
    pub = TrackPublisher({0: 0.0, 1: 0.0, 2: 0.0})
    proc = ScanProcessor(model(), modality="lidar_only", conf=0.0, draw_debug=False, publisher=pub,
                         ego=EgoMotion(), sync_wait_s=0.0)
    proc.ego.add(1_000_000_000, np.eye(4))
    proc.ego.add(9_000_000_000, np.eye(4))                      # buffered before time jumps back
    ids, periods = [], []
    for ns in (1_000_000_000, 1_100_000_000, 1_200_000_000):
        r = proc.process_scan(scan_msg(pts, ns))
        ids.append({d["id"] for d in r.tracks})
        periods.append(r.period_s)
    assert proc.tracking_resets == 0 and ids[0] == ids[1] == ids[2]   # same objects, same tracks
    assert periods[-1] == pytest.approx(0.1)
    assert all("velocity_mps" in d and d["covariance"] is not None for d in r.tracks)
    r = proc.process_scan(scan_msg(pts, 500_000_000))           # a replay looping back
    assert proc.tracking_resets == 1 and len(proc.ego.poses) == 1   # odometry from 9 s is dropped
    assert min(d["id"] for d in r.tracks) > max(ids[2])         # fresh tracks; no id is reused
    assert all(d["age"] == 1 for d in r.tracks) and r.period_s == 0.1
    proc.process_scan(scan_msg(pts, 3_000_000_000))             # a 2.5 s pause
    assert proc.tracking_resets == 2


def test_scans_without_their_image_are_published_by_the_camera_off_rule(frame):
    from perceptnet.tracking.publish import TrackPublisher

    pts, _, calib = frame
    seen = []

    class Spy(TrackPublisher):
        def __call__(self, tracks, camera=True):
            seen.append(camera)
            return super().__call__(tracks, camera)

    m = model()
    proc = ScanProcessor(m, calib, modality="lidar_only", conf=0.0, draw_debug=False, publisher=Spy({0: 0.0}))
    proc.process_scan(scan_msg(pts, 1_000_000_000))
    assert seen == [False]                                     # no fusion: never the camera's rule
