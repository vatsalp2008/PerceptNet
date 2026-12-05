"""KITTI *tracking* benchmark loader (sequences with persistent track ids).

Layout (``data_tracking_{velodyne,image_2,label_2,calib}.zip``)::

    root/training/velodyne/<seq>/<frame:06d>.bin
    root/training/image_02/<seq>/<frame:06d>.png
    root/training/label_02/<seq>.txt      frame track_id type trunc occ alpha x1 y1 x2 y2 h w l x y z ry
    root/training/calib/<seq>.txt         P2, R_rect, Tr_velo_cam, Tr_imu_velo (keys differ from
                                          the object benchmark)
    root/training/oxts/<seq>.txt          GPS/IMU per frame (``data_tracking_oxts.zip``, optional):
                                          ego poses for ego-motion compensation

Frames are numbered by camera image; a few sequences lack some Velodyne scans
(0001 has 443 of 447), and those frames yield an empty cloud so the timeline,
the ground truth and the evaluation keep every frame, as the KITTI devkit does.

Caveat for reporting: KITTI tracking training sequences come from the same raw
drives as many object-benchmark training frames, so a detector trained on the object
``train`` split has seen some of these scenes. AB3DMOT's validation sequences
(:data:`AB3DMOT_VAL_SEQS`) are the usual protocol; numbers should still be read as
optimistic.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from perceptnet.data.calibration import Calibration, boxes_camera_to_lidar
from perceptnet.data.kitti_dataset import KittiLabel, load_velodyne, read_image_shape

EARTH_RADIUS = 6378137.0

AB3DMOT_VAL_SEQS = ("0001", "0006", "0008", "0010", "0012", "0013", "0014", "0015", "0016", "0018", "0019")
# the other ten training sequences: tracker settings are tuned on these, never on the val ones (ADR-009)
TUNING_SEQS = ("0000", "0002", "0003", "0004", "0005", "0007", "0009", "0011", "0017", "0020")


def load_tracking_calib(path) -> Calibration:
    """Parse a tracking ``calib/<seq>.txt`` (``R_rect`` / ``Tr_velo_cam``, colons optional)."""
    return Calibration.from_file(path)


def load_tracking_transform(path, key: str) -> Optional[np.ndarray]:
    """A 3x4 rigid transform from a tracking calib file (e.g. ``Tr_imu_velo``) as 4x4."""
    for line in Path(path).read_text().splitlines():
        parts = line.replace(":", " ").split()
        if parts and parts[0] == key:
            T = np.eye(4)
            T[:3, :4] = np.array([float(v) for v in parts[1:13]]).reshape(3, 4)
            return T
    return None


def load_oxts(path) -> np.ndarray:
    """OXTS rows ``(N, 30)``: lat, lon, alt, roll, pitch, yaw, velocities, ..."""
    return np.loadtxt(path, dtype=np.float64, ndmin=2)


def oxts_to_poses(oxts: np.ndarray) -> np.ndarray:
    """IMU poses ``(N, 4, 4)`` (IMU -> world), as the KITTI devkit's ``convertOxtsToPose``.

    Mercator projection with the scale of the first frame's latitude, rotation
    ``Rz(yaw) Ry(pitch) Rx(roll)``, and the first pose moved to the origin.
    """
    oxts = np.atleast_2d(oxts)
    lat, lon, alt = oxts[:, 0], oxts[:, 1], oxts[:, 2]
    roll, pitch, yaw = oxts[:, 3], oxts[:, 4], oxts[:, 5]
    scale = np.cos(lat[0] * np.pi / 180.0)
    tx = scale * lon * np.pi * EARTH_RADIUS / 180.0
    ty = scale * EARTH_RADIUS * np.log(np.tan((90.0 + lat) * np.pi / 360.0))
    poses = np.zeros((len(oxts), 4, 4))
    for i in range(len(oxts)):
        cr, sr = np.cos(roll[i]), np.sin(roll[i])
        cp, sp = np.cos(pitch[i]), np.sin(pitch[i])
        cy, sy = np.cos(yaw[i]), np.sin(yaw[i])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        poses[i, :3, :3] = Rz @ Ry @ Rx
        poses[i, :3, 3] = (tx[i], ty[i], alt[i])
        poses[i, 3, 3] = 1.0
    return np.linalg.inv(poses[0]) @ poses


def load_tracking_labels(path) -> Dict[int, List[tuple]]:
    """``{frame: [(track_id, KittiLabel), ...]}`` (DontCare rows have track_id -1)."""
    out: Dict[int, List[tuple]] = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) < 17:
            continue
        frame, tid, typ = int(p[0]), int(p[1]), p[2]
        v = [float(x) for x in p[3:17]]
        h, w, l = v[7], v[8], v[9]
        out[frame].append((tid, KittiLabel(type=typ, truncation=v[0], occlusion=int(v[1]), alpha=v[2],
                                           bbox2d=np.array(v[3:7]),
                                           box_cam=np.array([v[10], v[11], v[12], l, w, h, v[13]]))))
    return out


class KittiTrackingSequence:
    """One tracking sequence: frames, FOV-filtered clouds, ego poses, per-frame GT tracks."""

    def __init__(self, root, seq: str, split: str = "training", fov_only: bool = True):
        self.root = Path(root) / split
        self.seq = f"{int(seq):04d}"
        self.fov_only = fov_only
        calib_file = self.root / "calib" / f"{self.seq}.txt"
        self.calib = load_tracking_calib(calib_file)
        self.lidar_frames = {int(p.stem) for p in (self.root / "velodyne" / self.seq).glob("*.bin")}
        image_frames = [int(p.stem) for p in (self.root / "image_02" / self.seq).glob("*.png")]
        label_file = self.root / "label_02" / f"{self.seq}.txt"
        self.labels = load_tracking_labels(label_file) if label_file.exists() else {}
        n = max([*image_frames, *self.lidar_frames, *self.labels.keys(), -1]) + 1
        self.frames = list(range(n))
        self._shape = None
        # ego poses of the LiDAR (velo -> world), when the OXTS file is present
        self.poses = None
        oxts_file = self.root / "oxts" / f"{self.seq}.txt"
        tr_imu_velo = load_tracking_transform(calib_file, "Tr_imu_velo")
        if oxts_file.exists() and tr_imu_velo is not None:
            self.poses = oxts_to_poses(load_oxts(oxts_file)) @ np.linalg.inv(tr_imu_velo)

    def __len__(self) -> int:
        return len(self.frames)

    def image_path(self, frame: int) -> Path:
        return self.root / "image_02" / self.seq / f"{frame:06d}.png"

    def image_shape(self) -> tuple:
        if self._shape is None:
            self._shape = read_image_shape(self.image_path(self.frames[0]))
        return self._shape

    def has_points(self, frame: int) -> bool:
        return frame in self.lidar_frames

    def ego_motion(self, frame_from: int, frame_to: int) -> Optional[np.ndarray]:
        """4x4 transform taking LiDAR coordinates at ``frame_from`` to ``frame_to``
        (``None`` without OXTS poses)."""
        if self.poses is None or max(frame_from, frame_to) >= len(self.poses):
            return None
        return np.linalg.inv(self.poses[frame_to]) @ self.poses[frame_from]

    def points(self, frame: int) -> np.ndarray:
        if not self.has_points(frame):
            return np.zeros((0, 4), dtype=np.float32)
        pts = load_velodyne(self.root / "velodyne" / self.seq / f"{frame:06d}.bin")
        if self.fov_only:
            _, _, mask = self.calib.project_lidar_to_image(pts[:, :3], self.image_shape())
            pts = pts[mask]
        return pts

    def gt(self, frame: int, classes: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
        """GT tracks of a frame: ``{ids (M,), names (M,), boxes (M, 7) LiDAR frame}``."""
        rows = [(tid, lbl) for tid, lbl in self.labels.get(frame, [])
                if lbl.type != "DontCare" and (classes is None or lbl.type in classes)]
        if not rows:
            return {"ids": np.zeros(0, dtype=np.int64), "names": np.zeros(0, dtype=object), "boxes": np.zeros((0, 7))}
        boxes = boxes_camera_to_lidar(np.stack([lbl.box_cam for _, lbl in rows]), self.calib)
        return {"ids": np.array([t for t, _ in rows], dtype=np.int64),
                "names": np.array([lbl.type for _, lbl in rows], dtype=object), "boxes": boxes}

    def annotations(self, frame: int) -> Dict[str, np.ndarray]:
        """Every labeled row of a frame, for the KITTI MOT evaluation
        (:func:`perceptnet.evaluation.kitti_mot.eval_kitti_mot`).

        ``ids, types`` (lower case), ``truncation`` / ``occlusion`` (the tracking
        benchmark's integer levels), ``bbox`` ``(M, 4)`` and ``boxes`` ``(M, 7)`` LiDAR
        frame. DontCare rows have id -1 and NaN boxes.
        """
        rows = self.labels.get(frame, [])
        boxes = np.full((len(rows), 7), np.nan)
        real = [i for i, (_, lbl) in enumerate(rows) if lbl.type != "DontCare"]
        if real:
            boxes[real] = boxes_camera_to_lidar(np.stack([rows[i][1].box_cam for i in real]), self.calib)
        return {
            "ids": np.array([t for t, _ in rows], dtype=np.int64),
            "types": np.array([lbl.type.lower() for _, lbl in rows], dtype=object),
            "truncation": np.array([int(lbl.truncation) for _, lbl in rows], dtype=np.int64),
            "occlusion": np.array([int(lbl.occlusion) for _, lbl in rows], dtype=np.int64),
            "bbox": np.array([lbl.bbox2d for _, lbl in rows], dtype=np.float64).reshape(-1, 4),
            "boxes": boxes,
        }
