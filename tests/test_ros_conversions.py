"""Tests for the ROS-free conversion helpers (no rclpy needed; run on any platform)."""

import numpy as np
import pytest

from perceptnet.ros2.conversions import quaternion_from_yaw, track_to_dict, tracks_to_dicts
from perceptnet.tracking.tracker import TrackState


def test_quaternion_from_zero_yaw_is_identity():
    q = quaternion_from_yaw(0.0)
    assert q == {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}


def test_quaternion_from_yaw_pi():
    q = quaternion_from_yaw(np.pi)
    assert np.isclose(q["z"], 1.0) and np.isclose(q["w"], 0.0, atol=1e-9)


def test_track_to_dict_fields():
    ts = TrackState(
        id=7,
        box=np.array([1.0, 2.0, 3.0, 4.0, 1.6, 1.5, 0.0]),
        velocity=np.array([0.5, 0.0, 0.0]),
        score=0.9,
        label=1,
        age=5,
        hits=5,
        time_since_update=0,
    )
    d = track_to_dict(ts)
    assert d["id"] == 7 and d["label"] == 1
    assert d["center"] == [1.0, 2.0, 3.0]
    assert d["size"] == [4.0, 1.6, 1.5]
    assert d["velocity"] == [0.5, 0.0, 0.0]
    assert d["orientation"] == {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}


def test_tracks_to_dicts_list():
    ts = TrackState(id=0, box=np.zeros(7), velocity=np.zeros(3), score=1.0, label=0,
                    age=1, hits=1, time_since_update=0)
    out = tracks_to_dicts([ts, ts])
    assert len(out) == 2 and all("center" in d for d in out)


# --------------------------------------------------------------------------- #
# PointCloud2 / Image payload decoding (no rclpy)
# --------------------------------------------------------------------------- #
from perceptnet.ros2.conversions import (  # noqa: E402
    Mailbox,
    StampBuffer,
    format_pairing,
    format_stages,
    image_msg_to_rgb,
    pointcloud2_to_xyzi,
    rgb_to_tensor,
    uint8_payload,
    xyzi_to_pointcloud2_fields,
)


def test_pointcloud2_roundtrip():
    pts = np.random.default_rng(0).random((1000, 4)).astype(np.float32)
    fields, step, data = xyzi_to_pointcloud2_fields(pts)
    assert np.array_equal(pointcloud2_to_xyzi(fields, step, data), pts)


def test_pointcloud2_padded_layout_and_missing_intensity_and_nan():
    # x y z float32 at 0/4/8, 4 bytes padding, ring uint16 at 16 -> point_step 20
    rec = np.zeros(3, dtype=np.dtype({"names": ["x", "y", "z", "ring"], "formats": ["<f4"] * 3 + ["<u2"],
                                      "offsets": [0, 4, 8, 16], "itemsize": 20}))
    rec["x"], rec["y"], rec["z"] = [1, 2, np.nan], [3, 4, 5], [6, 7, 8]
    out = pointcloud2_to_xyzi([("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("ring", 16, 4)], 20, rec.tobytes())
    assert out.shape == (2, 4) and np.allclose(out[:, 3], 0) and np.allclose(out[:, 0], [1, 2])


def test_image_decoding_bgr_and_row_padding():
    rgb = np.random.default_rng(0).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    bgr = rgb[..., ::-1]
    padded = np.zeros((4, 16), dtype=np.uint8)
    padded[:, :15] = bgr.reshape(4, 15)
    assert np.array_equal(image_msg_to_rgb("bgr8", 4, 5, 16, padded.tobytes()), rgb)
    assert image_msg_to_rgb("rgb8", 4, 5, 15, rgb.tobytes()).flags.writeable      # its own copy
    t = rgb_to_tensor(rgb)
    assert t.shape == (3, 4, 5) and float(t.max()) <= 1.0


def test_uint8_payload_is_a_byte_array_the_decoders_read_back():
    # message fields take array.array('B') without rclpy's per-element check of bytes
    rgb = np.random.default_rng(0).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    payload = uint8_payload(rgb[..., ::-1])                  # a non-contiguous view
    assert payload.typecode == "B" and len(payload) == rgb.size
    assert np.array_equal(image_msg_to_rgb("bgr8", 4, 5, 15, payload), rgb)
    pts = np.random.default_rng(1).random((10, 4)).astype(np.float32)
    fields, step, data = xyzi_to_pointcloud2_fields(pts)
    assert np.array_equal(pointcloud2_to_xyzi(fields, step, uint8_payload(data)), pts)


def test_format_stages_names_each_stage():
    assert format_stages([2.4, 21.0, 1.5, 3.2]) == "2 ms input, 21 ms model, 2 ms tracking + objects, 3 ms debug image"


def test_format_pairing_counts_scans_with_an_image():
    assert format_pairing([0.0, -3.0, float("nan"), 1.0]) == "camera image paired with 3/4 scans (|skew| max 3 ms)"
    assert format_pairing([float("nan")]) == "camera image paired with 0/1 scans"
    assert format_pairing([0.0, 100.0, 300.0, -80.0]) == (
        "camera image paired with 1/4 scans (|skew| max 0 ms); nearest image for the rest +100 ms (median)")


def test_stamp_buffer_pairs_by_time_within_the_skew_gate():
    buf = StampBuffer(maxlen=3, max_skew_ns=50)
    assert buf.nearest(100) == (None, None)                  # nothing buffered yet
    for t in (100, 200, 300, 400):
        buf.add(t, f"image {t}")
    assert len(buf) == 3                                     # the oldest was dropped
    assert buf.nearest(310) == ("image 300", -10)
    assert buf.nearest(240) == ("image 200", -40)
    assert buf.nearest(100) == (None, 100)                   # nearest is 100 ns away: rejected


def test_mailbox_hands_over_the_newest_item_and_counts_the_skipped():
    import threading

    box = Mailbox()
    assert box.get(timeout=0.01) is None                     # nothing yet: times out
    for scan in ("scan 1", "scan 2", "scan 3"):              # the worker was busy for three scans
        box.put(scan)
    assert box.get() == "scan 3" and box.skipped == 2
    threading.Timer(0.05, box.put, args=("scan 4",)).start()
    assert box.get(timeout=2.0) == "scan 4"                  # a waiting worker wakes up for it
    threading.Timer(0.05, box.close).start()
    assert box.get() is None                                 # closing wakes it to stop
    box.put("scan 5")
    assert box.get() is None                                 # closed for good


def test_stamp_buffer_waits_briefly_for_the_item_stamped_with_the_scan():
    import threading
    import time

    ms = 1_000_000
    buf = StampBuffer(max_skew_ns=50 * ms)
    buf.add(0, "image 0")
    threading.Timer(0.05, buf.add, args=(100 * ms, "image 1")).start()
    t0 = time.monotonic()
    assert buf.nearest(100 * ms, wait_s=2.0) == ("image 1", 0)   # the scan's own image, not image 0
    assert time.monotonic() - t0 < 1.5                            # returned as soon as it arrived
    t0 = time.monotonic()
    assert buf.nearest(200 * ms, wait_s=0.05) == (None, -100 * ms)  # it never comes: gives up
    assert time.monotonic() - t0 >= 0.04
    t0 = time.monotonic()
    assert buf.nearest(5000 * ms, wait_s=2.0) == (None, -4900 * ms)  # camera down for seconds: no wait
    assert time.monotonic() - t0 < 1.0


def test_pose_matrix_roundtrip_and_ego_motion():
    import numpy as np

    from perceptnet.ros2.conversions import EgoMotion, matrix_to_pose, pose_to_matrix

    for yaw, pitch in ((0.3, 0.0), (2.9, 0.1), (-1.2, -0.05)):
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        T = np.eye(4)
        T[:3, :3] = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        T[:3, 3] = [1.0, -2.0, 0.5]
        pos, q = matrix_to_pose(T)
        assert np.allclose(pose_to_matrix(pos, q), T)

    ego = EgoMotion()
    pose0, pose1 = np.eye(4), np.eye(4)
    pose1[0, 3] = 1.5                                     # drove 1.5 m forward
    ego.add(100, pose0)
    assert ego.step(100) is None                          # first frame: no motion yet
    ego.add(200, pose1)
    T = ego.step(200)
    assert np.allclose(T @ [10.0, 0, 0, 1], [8.5, 0, 0, 1])   # a static point 10 m ahead is now 8.5 m ahead
    assert EgoMotion().step(5) is None                    # no odometry at all


def test_track_to_dict_gives_speed_in_metres_per_second_and_scales_the_covariance():
    cov = np.diag([1.0, 2.0, 3.0, 0.04, 0.09, 0.01])
    cov[0, 3] = cov[3, 0] = 0.1                                 # position-velocity cross term
    ts = TrackState(id=3, box=np.zeros(7), velocity=np.array([0.3, 0.4, 0.0]), score=0.9, label=1,
                    age=5, hits=4, time_since_update=1, covariance=cov)
    d = track_to_dict(ts, period_s=0.2)
    assert np.allclose(d["velocity"], [0.3, 0.4, 0.0])         # per scan, unchanged
    assert np.allclose(d["velocity_mps"], [1.5, 2.0, 0.0]) and d["speed_mps"] == pytest.approx(2.5)
    c = np.array(d["covariance"]).reshape(6, 6)
    assert np.allclose(np.diag(c), [1.0, 2.0, 3.0, 1.0, 2.25, 0.25])   # (m/s)^2 = (m/scan)^2 / 0.2^2
    assert c[0, 3] == pytest.approx(0.5) and c[3, 0] == pytest.approx(0.5)
    assert (d["age"], d["hits"], d["time_since_update"]) == (5, 4, 1)
    c2 = np.array(track_to_dict(ts, period_s=0.2, cov_scale=(4.0, 0.25))["covariance"]).reshape(6, 6)
    assert np.allclose(np.diag(c2), np.diag(c) * [4, 4, 4, 0.25, 0.25, 0.25])
    assert c2[0, 3] == pytest.approx(c[0, 3])                   # sqrt(4) * sqrt(0.25) = 1
    assert np.all(np.linalg.eigvalsh(c2) > 0)                   # still a covariance
    assert track_to_dict(TrackState(id=0, box=np.zeros(7), velocity=np.zeros(3), score=1.0, label=0, age=1,
                                    hits=1, time_since_update=0))["covariance"] is None


def test_scan_clock_takes_the_median_interval_and_starts_over_after_a_jump():
    from perceptnet.ros2.conversions import ScanClock

    clock = ScanClock(nominal_s=0.1, window=5, max_gap_s=1.0)
    assert clock.period_s == 0.1 and clock.last_ns is None
    for t in (0, 100, 200, 400, 500, 600):                     # one skipped scan (200 -> 400)
        clock.tick(t * 1_000_000)
    assert clock.period_s == pytest.approx(0.1) and clock.last_ns == 600_000_000
    for t in (800, 1000, 1200, 1400):                          # every other scan from now on
        clock.tick(t * 1_000_000)
    assert clock.period_s == pytest.approx(0.2)
    clock.tick(100_000_000)                                    # back in time: no interval left
    assert clock.period_s == 0.1
    clock.tick(150_000_000)
    clock.tick(5_000_000_000)                                  # a 4.85 s pause: starts over too
    assert clock.period_s == 0.1


def test_stamp_buffer_drops_what_was_stamped_after_a_time():
    buf = StampBuffer(maxlen=10, max_skew_ns=10)
    for t in (100, 200, 300):
        buf.add(t, f"m{t}")
    buf.drop_after(200)
    assert len(buf) == 2 and buf.nearest(300)[0] is None and buf.nearest(200)[0] == "m200"
