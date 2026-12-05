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
