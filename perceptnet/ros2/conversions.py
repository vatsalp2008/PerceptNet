"""Pure (ROS-free) conversion helpers for the ROS 2 node.

Keeping the numpy -> message-shaping logic here, free of any ``rclpy``/``vision_msgs``
import, means it runs and is unit-tested on macOS; the node module only has to drop
these dicts into real message objects. (Pitfall: vision_msgs is unavailable
off-platform — don't let it leak into testable code.)
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


def quaternion_from_yaw(yaw: float) -> Dict[str, float]:
    """Yaw about +z -> a quaternion dict ``{x, y, z, w}``."""
    return {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2.0), "w": math.cos(yaw / 2.0)}


def track_to_dict(track) -> Dict:
    """Shape a :class:`~perceptnet.tracking.tracker.TrackState` into a plain dict
    mirroring a ``vision_msgs/Detection3D`` (center, size, orientation, velocity, id)."""
    box = np.asarray(track.box, dtype=float)
    return {
        "id": int(track.id),
        "label": int(track.label),
        "score": float(track.score),
        "center": box[:3].tolist(),
        "size": box[3:6].tolist(),
        "orientation": quaternion_from_yaw(float(box[6])),
        "velocity": np.asarray(track.velocity, dtype=float).tolist(),
    }


def tracks_to_dicts(tracks) -> List[Dict]:
    return [track_to_dict(t) for t in tracks]


# --------------------------------------------------------------------------- #
# geometry_msgs/Pose <-> 4x4 (ego-motion from nav_msgs/Odometry)
# --------------------------------------------------------------------------- #
def pose_to_matrix(position, orientation) -> np.ndarray:
    """``(x, y, z)`` + quaternion ``(x, y, z, w)`` -> 4x4 homogeneous transform."""
    x, y, z, w = (float(v) for v in orientation)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [float(v) for v in position]
    return T


def matrix_to_pose(T: np.ndarray):
    """4x4 transform -> ``(position (3,), quaternion (x, y, z, w))`` (Shepperd's method)."""
    R = np.asarray(T, dtype=float)[:3, :3]
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    return np.asarray(T, dtype=float)[:3, 3].copy(), np.array(q)


class EgoMotion:
    """Frame-to-frame sensor motion from odometry poses (sensor -> odom frame).

    ``add(stamp_ns, T)`` buffers odometry; ``step(stamp_ns)`` returns the 4x4 transform
    from the previous step's sensor frame to the sensor frame at ``stamp_ns`` (the
    ``ego_transform`` the tracker takes), using the buffered pose nearest in time, or
    ``None`` on the first step or without odometry.
    """

    def __init__(self, max_poses: int = 50, max_dt_ns: int = 200_000_000):
        self.max_poses, self.max_dt_ns = max_poses, max_dt_ns
        self.poses: List = []
        self.prev = None

    def add(self, stamp_ns: int, T: np.ndarray) -> None:
        self.poses.append((int(stamp_ns), np.asarray(T, dtype=float)))
        del self.poses[:-self.max_poses]

    def step(self, stamp_ns: int):
        if not self.poses:
            return None
        t, T = min(self.poses, key=lambda p: abs(p[0] - int(stamp_ns)))
        if abs(t - int(stamp_ns)) > self.max_dt_ns:
            return None
        prev, self.prev = self.prev, T
        return None if prev is None else np.linalg.inv(T) @ prev


# --------------------------------------------------------------------------- #
# sensor_msgs <-> NumPy, without rclpy (the message's fields are passed in)
# --------------------------------------------------------------------------- #
# sensor_msgs/PointField datatype codes -> NumPy dtypes
_POINTFIELD_DTYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def pointcloud2_to_xyzi(fields, point_step: int, data: bytes, is_bigendian: bool = False) -> np.ndarray:
    """Decode a PointCloud2 payload into ``(N, 4)`` float32 x, y, z, intensity.

    ``fields`` is a sequence of ``(name, offset, datatype)`` (or objects with those
    attributes, i.e. ``msg.fields``). One vectorized ``np.frombuffer`` instead of a
    per-point Python loop: a 120k-point KITTI scan decodes in milliseconds. A missing
    intensity field becomes 0; NaN points are dropped.
    """
    endian = ">" if is_bigendian else "<"
    names, formats, offsets = [], [], []
    for f in fields:
        name, offset, datatype = (f if isinstance(f, (tuple, list)) else (f.name, f.offset, f.datatype))[:3]
        if name in ("x", "y", "z", "intensity"):
            names.append(name)
            formats.append(endian + _POINTFIELD_DTYPES[int(datatype)])
            offsets.append(int(offset))
    for req in ("x", "y", "z"):
        if req not in names:
            raise ValueError(f"PointCloud2 has no '{req}' field")
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": int(point_step)})
    rec = np.frombuffer(bytes(data), dtype=dtype)
    out = np.zeros((len(rec), 4), dtype=np.float32)
    for i, n in enumerate(("x", "y", "z", "intensity")):
        if n in names:
            out[:, i] = rec[n]
    return out[np.isfinite(out[:, :3]).all(axis=1)]


def xyzi_to_pointcloud2_fields(points: np.ndarray):
    """Inverse helper for publishers: ``(fields, point_step, data)`` for float32 x,y,z,intensity."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float32)[:, :4])
    fields = [("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7)]
    return fields, 16, pts.tobytes()


def image_msg_to_rgb(encoding: str, height: int, width: int, step: int, data: bytes) -> np.ndarray:
    """Decode a sensor_msgs/Image payload to an ``(H, W, 3)`` uint8 RGB array."""
    enc = encoding.lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if channels is None:
        raise ValueError(f"unsupported image encoding {encoding!r}")
    buf = np.frombuffer(bytes(data), dtype=np.uint8).reshape(height, step)[:, : width * channels]
    img = buf.reshape(height, width, channels)
    if enc == "mono8":
        return np.repeat(img, 3, axis=2)
    if enc.startswith("bgr"):
        img = img[..., [2, 1, 0]]
    return np.ascontiguousarray(img[..., :3])


def rgb_to_tensor(rgb: np.ndarray):
    """``(H, W, 3)`` uint8 RGB -> ``(3, H, W)`` float tensor in [0, 1] (KITTIDataset format)."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
