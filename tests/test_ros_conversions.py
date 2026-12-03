"""Tests for the ROS-free conversion helpers (no rclpy needed; run on any platform)."""

import numpy as np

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
    image_msg_to_rgb,
    pointcloud2_to_xyzi,
    rgb_to_tensor,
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
    t = rgb_to_tensor(rgb)
    assert t.shape == (3, 4, 5) and float(t.max()) <= 1.0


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
