"""Pure (ROS-free) conversion helpers for the ROS 2 node.

Keeping the numpy -> message-shaping logic here, free of any ``rclpy``/``vision_msgs``
import, means it runs and is unit-tested on macOS; the node module only has to drop
these dicts into real message objects. (Pitfall: vision_msgs is unavailable
off-platform — don't let it leak into testable code.)
"""

from __future__ import annotations

import array
import collections
import math
import threading
import time
from typing import Dict, List

import numpy as np


def uint8_payload(buf) -> array.array:
    """``buf`` (bytes, or a numpy array taken as its raw bytes) as the ``array.array('B')``
    that a ``uint8[]`` message field (``Image.data``, ``PointCloud2.data``) stores.

    rclpy's generated setter stores an ``array.array`` of type code ``B`` as is but checks
    anything else, ``bytes`` included, element by element in Python: 0.17 s for one
    1242x375 KITTI image, against ~1 ms for this copy.
    """
    raw = np.ascontiguousarray(buf).tobytes() if isinstance(buf, np.ndarray) else bytes(buf)
    return array.array("B", raw)


NODE_STAGES = ("input", "model", "tracking + objects", "debug image")


def format_stages(ms) -> str:
    """Milliseconds per perceptnet_node stage, in ``NODE_STAGES`` order, as one log phrase:
    input (decoding the scan and its paired camera image, camera-FOV crop, copy to the
    device), model (detection and fusion, GPU work included), tracking + objects (AB3DMOT
    and the object / marker messages), debug image (the annotated camera image)."""
    return ", ".join(f"{float(v):.0f} ms {name}" for name, v in zip(NODE_STAGES, ms))


def format_pairing(skew_ms, max_skew_ms: float = 50.0) -> str:
    """How the node's scans found their camera image, as one log phrase. ``skew_ms`` holds,
    per scan, the stamp of the nearest buffered image minus the scan's (``nan``: no image
    buffered); scans within ``max_skew_ms`` were paired. For the others it gives the median
    skew: positive means the images ran ahead of the scans, negative that they lagged."""
    s = np.asarray(skew_ms, dtype=float)
    paired = np.isfinite(s) & (np.abs(s) <= max_skew_ms)
    phrase = f"camera image paired with {int(paired.sum())}/{len(s)} scans"
    if paired.any():
        phrase += f" (|skew| max {np.abs(s[paired]).max():.0f} ms)"
    missed = np.isfinite(s) & ~paired
    if missed.any():
        phrase += f"; nearest image for the rest {np.median(s[missed]):+.0f} ms (median)"
    return phrase


def quaternion_from_yaw(yaw: float) -> Dict[str, float]:
    """Yaw about +z -> a quaternion dict ``{x, y, z, w}``."""
    return {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2.0), "w": math.cos(yaw / 2.0)}


def track_to_dict(track, period_s: float = 0.1, cov_scale=(1.0, 1.0)) -> Dict:
    """Shape a :class:`~perceptnet.tracking.tracker.TrackState` into a plain dict mirroring a
    ``perceptnet_msgs/TrackedObject`` (and the ``vision_msgs/Detection3D`` fields).

    The tracker steps once per processed scan, so its velocity is in metres per scan;
    ``period_s`` (the time between processed scans, :class:`ScanClock`) turns it into m/s
    (``velocity_mps``) and scales the velocity part of the covariance to match. ``covariance``
    is the row-major 6x6 of (x, y, z, vx, vy, vz), m and m/s, or None when the tracker gives none;
    ``cov_scale`` ``(position, velocity)`` multiplies its blocks (``D C D``, D the square roots on
    the diagonal: still a covariance), the calibration of ``load_covariance_scale``.
    """
    box = np.asarray(track.box, dtype=float)
    v = np.asarray(track.velocity, dtype=float)
    mps = v / period_s
    cov = getattr(track, "covariance", None)
    if cov is not None:
        sp, sv = (float(c) for c in cov_scale)
        scale = np.r_[np.full(3, np.sqrt(sp)), np.full(3, np.sqrt(sv) / period_s)]
        cov = (np.asarray(cov, dtype=float) * np.outer(scale, scale)).reshape(-1).tolist()
    return {
        "id": int(track.id),
        "label": int(track.label),
        "score": float(track.score),
        "center": box[:3].tolist(),
        "size": box[3:6].tolist(),
        "orientation": quaternion_from_yaw(float(box[6])),
        "velocity": v.tolist(),                                    # metres per processed scan
        "velocity_mps": mps.tolist(),
        "speed_mps": float(np.hypot(mps[0], mps[1])),             # over the ground plane
        "covariance": cov,
        "age": int(getattr(track, "age", 0)),
        "hits": int(getattr(track, "hits", 0)),
        "time_since_update": int(getattr(track, "time_since_update", 0)),
    }


def tracks_to_dicts(tracks, period_s: float = 0.1, cov_scales=None) -> List[Dict]:
    """``cov_scales``: per label ``(position, velocity)`` (None: unscaled)."""
    return [track_to_dict(t, period_s, (cov_scales or {}).get(int(t.label), (1.0, 1.0))) for t in tracks]


class ScanClock:
    """The time between processed scans, from their stamps: the period a velocity in metres
    per scan is divided by to give m/s.

    ``tick(stamp_ns)`` records one processed scan; ``period_s`` is the median of the last
    ``window`` intervals (``nominal_s`` until there is one). A scan skipped while the node was
    busy makes its interval longer, as it makes the tracker's step longer. An interval of zero
    or less, or longer than ``max_gap_s`` (a replay restarting, a sensor pause), starts the
    count again instead of entering the median.
    """

    def __init__(self, nominal_s: float = 0.1, window: int = 20, max_gap_s: float = 1.0):
        self.nominal_s, self.max_gap_s = float(nominal_s), float(max_gap_s)
        self._intervals = collections.deque(maxlen=int(window))
        self._last = None

    @property
    def last_ns(self):
        """The stamp of the last processed scan (None before the first)."""
        return self._last

    def reset(self) -> None:
        self._intervals.clear()
        self._last = None

    def tick(self, stamp_ns: int) -> None:
        if self._last is not None:
            dt = (int(stamp_ns) - self._last) / 1e9
            if 0.0 < dt <= self.max_gap_s:
                self._intervals.append(dt)
            else:
                self._intervals.clear()
        self._last = int(stamp_ns)

    @property
    def period_s(self) -> float:
        return float(np.median(self._intervals)) if self._intervals else self.nominal_s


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


class StampBuffer:
    """The newest messages of one stream, looked up by time (ADR-005): the node pairs each
    LiDAR scan with the camera image and the odometry pose nearest the scan's stamp.

    ``add(stamp_ns, item)`` keeps the newest ``maxlen`` items. ``nearest(stamp_ns, wait_s)``
    returns ``(item, skew_ns)``: ``skew_ns`` is the nearest item's stamp minus ``stamp_ns``,
    and ``item`` is ``None`` when that is more than ``max_skew_ns`` (both are ``None`` for an
    empty buffer). Messages stamped together can still arrive in either order, so while
    nothing buffered has reached ``stamp_ns`` and the stream is live (its newest stamp at
    most ``live_ns`` older), the lookup waits up to ``wait_s`` for the matching item.
    Thread-safe: the node adds from one callback group and looks up from another.
    """

    def __init__(self, maxlen: int = 10, max_skew_ns: int = 50_000_000, live_ns: int = 1_000_000_000):
        self.max_skew_ns, self.live_ns = int(max_skew_ns), int(live_ns)
        self._items = collections.deque(maxlen=maxlen)
        self._cond = threading.Condition()

    def __len__(self) -> int:
        return len(self._items)

    def add(self, stamp_ns: int, item) -> None:
        with self._cond:
            self._items.append((int(stamp_ns), item))
            self._cond.notify_all()

    def drop_after(self, stamp_ns: int) -> None:
        """Forget items stamped after ``stamp_ns``: what was buffered before time jumped back."""
        with self._cond:
            kept = [p for p in self._items if p[0] <= int(stamp_ns)]
            self._items.clear()
            self._items.extend(kept)

    def nearest(self, stamp_ns: int, wait_s: float = 0.0):
        stamp_ns = int(stamp_ns)
        deadline = time.monotonic() + wait_s
        with self._cond:
            while self._items:
                newest = max(t for t, _ in self._items)
                left = deadline - time.monotonic()
                if not newest < stamp_ns <= newest + self.live_ns or left <= 0:
                    break
                self._cond.wait(left)
            if not self._items:
                return None, None
            t, item = min(self._items, key=lambda p: abs(p[0] - stamp_ns))
        skew = t - stamp_ns
        return (item if abs(skew) <= self.max_skew_ns else None), skew


class Mailbox:
    """Hands the newest message from the subscription callbacks to the node's worker thread.

    ``put(item)`` replaces an item not yet taken (counted in ``skipped``), so a worker slower
    than the sensor always gets the newest scan instead of a queue of stale ones, while the
    callbacks return at once and the middleware's queues never back up. ``get(timeout)``
    waits for an item; it returns ``None`` on timeout or once ``close()`` has been called.
    """

    def __init__(self):
        self.skipped = 0
        self._item, self._full, self._closed = None, False, False
        self._cond = threading.Condition()

    def put(self, item) -> None:
        with self._cond:
            self.skipped += int(self._full)
            self._item, self._full = item, True
            self._cond.notify_all()

    def get(self, timeout=None):
        with self._cond:
            self._cond.wait_for(lambda: self._full or self._closed, timeout)
            if self._closed or not self._full:
                return None
            item, self._item, self._full = self._item, None, False
            return item

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class EgoMotion:
    """Frame-to-frame sensor motion from odometry poses (sensor -> odom frame).

    ``add(stamp_ns, T)`` buffers odometry; ``step(stamp_ns, wait_s)`` returns the 4x4
    transform from the previous step's sensor frame to the sensor frame at ``stamp_ns``
    (the ``ego_transform`` the tracker takes), using the buffered pose nearest in time
    (within ``max_dt_ns``, waiting up to ``wait_s`` for it: :class:`StampBuffer`), or
    ``None`` on the first step or without odometry.
    """

    def __init__(self, max_poses: int = 50, max_dt_ns: int = 200_000_000):
        self.poses = StampBuffer(maxlen=max_poses, max_skew_ns=max_dt_ns)
        self.prev = None

    def add(self, stamp_ns: int, T: np.ndarray) -> None:
        self.poses.add(stamp_ns, np.asarray(T, dtype=float))

    def step(self, stamp_ns: int, wait_s: float = 0.0):
        T, _ = self.poses.nearest(stamp_ns, wait_s)
        if T is None:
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
    buf = data if isinstance(data, (bytes, bytearray, memoryview, array.array, np.ndarray)) else bytes(data)
    layout = sorted(zip(offsets, names, formats))
    if (int(point_step) == 16 and not is_bigendian and layout == [(0, "x", "<f4"), (4, "y", "<f4"),
                                                                  (8, "z", "<f4"), (12, "intensity", "<f4")]):
        # x, y, z, intensity as packed float32 (the KITTI player's layout): one view, no field copies
        out = np.frombuffer(buf, dtype=np.float32).reshape(-1, 4)
        if np.isfinite(out).all():                    # the usual case: one cheap check, then a copy
            return out.copy()
        return out[np.isfinite(out[:, :3]).all(axis=1)]
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": int(point_step)})
    rec = np.frombuffer(buf, dtype=dtype)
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
    """Decode a sensor_msgs/Image payload to an ``(H, W, 3)`` uint8 RGB array of its own
    (writable, so torch.from_numpy takes it without a warning)."""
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
    return np.array(img[..., :3], order="C")


def rgb_to_tensor(rgb: np.ndarray):
    """``(H, W, 3)`` uint8 RGB -> ``(3, H, W)`` float tensor in [0, 1] (KITTIDataset format)."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
