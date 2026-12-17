"""nuScenes keyframes for the native nuScenes model (ADR-013, step 2).

Reads the records of ``scripts/create_nuscenes_infos.py`` (``perceptnet.data.nuscenes_infos``) and
returns samples with the keys of :class:`perceptnet.data.kitti_dataset.KITTIDataset`, plus each
box's velocity:

* ``points`` ``(N, 5)``: x, y, z in the keyframe's vehicle frame, intensity rescaled from 0-255 to
  0-1, and the time lag in seconds (0 for the keyframe). Earlier sweeps are moved into the
  keyframe's frame with their records' transforms; their points within ``ego_radius`` of their
  sensor (the car's own body) are dropped first, as OpenPCDet does.
* ``boxes_3d`` ``(M, 7)`` and ``labels`` over the 10 detection classes, keeping boxes with at least
  ``min_points`` LiDAR points (objects the LiDAR never saw cannot be learned from it).
* ``velocity`` ``(M, 2)`` in m/s, and ``velocity_valid`` ``(M,)``: False where the annotation has
  no velocity (NaN in the record; its velocity reads 0 and must not be trained on).

Augmentation (training only) flips along both axes, rotates and scales the scene with its boxes
and velocities (``perceptnet.data.augmentation``), drawing from per-sample streams (ADR-009).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from perceptnet.data.augmentation import AugmentationPipeline
from perceptnet.data.nuscenes_infos import DETECTION_CLASSES
from perceptnet.utils import sample_rng


def load_records(infos) -> list:
    """Records from a ``nuscenes_infos_*.pkl`` path, or a list of records as they are."""
    if isinstance(infos, (str, Path)):
        with open(infos, "rb") as f:
            return pickle.load(f)
    return list(infos)


def read_lidar(path, ego_radius: float = 0.0) -> np.ndarray:
    """``(N, 4)`` float64 x, y, z (sensor frame), intensity 0-1 from a nuScenes ``.pcd.bin``
    (five float32 per point: x, y, z, intensity 0-255, ring). Points with both |x| and |y| below
    ``ego_radius`` are dropped (the car itself)."""
    raw = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
    if ego_radius > 0:
        raw = raw[~((np.abs(raw[:, 0]) < ego_radius) & (np.abs(raw[:, 1]) < ego_radius))]
    out = raw[:, :4].astype(np.float64)
    out[:, 3] /= 255.0
    return out


def transform_points(xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    return xyz @ T[:3, :3].T + T[:3, 3]


class NuScenesNativeDataset:
    """Native nuScenes samples (see the module docstring).

    Args:
        root: nuScenes root (``samples/``, ``sweeps/``).
        infos: a ``nuscenes_infos_*.pkl`` path or a list of records.
        classes: detection classes, in the model's order (default the devkit's 10).
        max_sweeps: LiDAR sweeps per sample, the keyframe included (at most the records').
        augment, augment_cfg: training augmentation (flip_prob, flip_y_prob, rot_range,
            scale_range, point_dropout_prob/max, shuffle_points).
        seed: the run's seed for the per-sample random streams.
        pc_range: drop points and boxes outside ``[x0, y0, z0, x1, y1, z1]``.
        min_points: boxes with fewer LiDAR points are left out.
        ego_radius: sweep points this close to their sensor are dropped (OpenPCDet: 1.0 m).
        scenes: keep only these scenes (default all the records').
    """

    def __init__(self, root, infos, classes: Sequence[str] = DETECTION_CLASSES, max_sweeps: int = 10,
                 augment: bool = False, augment_cfg: Optional[dict] = None, seed: int = 0, pc_range=None,
                 min_points: int = 1, ego_radius: float = 1.0, scenes: Optional[Sequence[str]] = None):
        self.root = Path(root)
        records = load_records(infos)
        if scenes is not None:
            wanted = set(scenes)
            records = [r for r in records if r["scene"] in wanted]
        self.records = records
        self.frame_ids = [r["token"] for r in records]
        self.classes = tuple(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.max_sweeps = max(1, int(max_sweeps))
        self.augment = augment
        self.seed = int(seed)
        self.pc_range = None if pc_range is None else [float(v) for v in pc_range]
        self.min_points = int(min_points)
        self.ego_radius = float(ego_radius)
        cfg = dict(augment_cfg or {})
        self._augmenter = AugmentationPipeline(
            flip_prob=cfg.get("flip_prob", 0.5), flip_y_prob=cfg.get("flip_y_prob", 0.5),
            rot_range=tuple(cfg.get("rot_range", (-np.pi / 4, np.pi / 4))),
            scale_range=tuple(cfg.get("scale_range", (0.95, 1.05))),
            point_dropout_prob=cfg.get("point_dropout_prob", 0.0),
            point_dropout_max=cfg.get("point_dropout_max", 0.0),
            shuffle_points=cfg.get("shuffle_points", True), seed=seed) if augment else None

    def __len__(self) -> int:
        return len(self.records)

    def get_points(self, rec: dict) -> np.ndarray:
        """``(N, 5)`` float32 cloud of a record: the keyframe and its sweeps (see the module docstring)."""
        key = read_lidar(self.root / rec["lidar_path"])
        clouds = [np.c_[transform_points(key[:, :3], rec["T_lidar"]), key[:, 3], np.zeros(len(key))]]
        for sweep in rec["sweeps"][: self.max_sweeps - 1]:
            pts = read_lidar(self.root / sweep["path"], self.ego_radius)
            clouds.append(np.c_[transform_points(pts[:, :3], sweep["T"]), pts[:, 3],
                                np.full(len(pts), sweep["time_lag"])])
        return np.concatenate(clouds).astype(np.float32)

    def get_labels(self, rec: dict):
        """Boxes ``(M, 7)``, velocities ``(M, 2)`` (NaN kept), labels ``(M,)`` of the model's classes
        with at least ``min_points`` LiDAR points."""
        names = np.asarray(rec["gt_names"], dtype=object)
        keep = np.array([n in self.class_to_idx for n in names], dtype=bool)
        keep &= np.asarray(rec["num_lidar_pts"]) >= self.min_points
        labels = np.array([self.class_to_idx[n] for n in names[keep]], dtype=np.int64)
        return (np.asarray(rec["gt_boxes"], dtype=np.float64)[keep],
                np.asarray(rec["gt_velocity"], dtype=np.float64)[keep], labels)

    def get_annotation(self, key) -> Dict:
        """A record's ground truth for the nuScenes metrics, by index or token: every
        detection-class box (no point filter: the metric drops objects no sensor saw itself),
        velocities, attributes, counts and bicycle racks."""
        if isinstance(key, str):
            if not hasattr(self, "_index"):
                self._index = {t: i for i, t in enumerate(self.frame_ids)}
            key = self._index[key]
        rec = self.records[key]
        names = np.asarray(rec["gt_names"], dtype=object)
        keep = np.array([n in self.class_to_idx for n in names], dtype=bool)
        return {"frame_id": rec["token"], "scene": rec["scene"], "description": rec.get("description", ""),
                "name": names[keep], "boxes_lidar": np.asarray(rec["gt_boxes"], dtype=np.float64)[keep],
                "velocity": np.asarray(rec["gt_velocity"], dtype=np.float64)[keep],
                "attributes": np.asarray(rec["attributes"], dtype=object)[keep],
                "num_points": (np.asarray(rec["num_lidar_pts"]) + np.asarray(rec["num_radar_pts"]))[keep],
                "bike_racks": np.asarray(rec.get("bike_racks", np.zeros((0, 7))), dtype=np.float64).reshape(-1, 7),
                **({"ego_rotation": np.asarray(rec["ego_rotation"], dtype=np.float64)} if "ego_rotation" in rec else {})}

    def __getitem__(self, key) -> Dict:
        epoch, idx = key if isinstance(key, tuple) else (None, key)
        rec = self.records[idx]
        points = self.get_points(rec)
        boxes, velocity, labels = self.get_labels(rec)
        valid = np.isfinite(velocity).all(axis=1)
        boxes9 = np.c_[boxes, np.where(np.isfinite(velocity), velocity, 0.0)].reshape(-1, 9)
        if self._augmenter is not None:
            rng = sample_rng(self.seed, 0 if epoch is None else epoch, idx, "augment")
            pts, boxes9 = self._augmenter(points.astype(np.float64), boxes9, rng=rng)
            points = pts.astype(np.float32)
        if self.pc_range is not None:
            x0, y0, z0, x1, y1, z1 = self.pc_range
            p = points
            points = p[(p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
                       & (p[:, 2] >= z0) & (p[:, 2] < z1)]
            inside = ((boxes9[:, 0] >= x0) & (boxes9[:, 0] < x1) & (boxes9[:, 1] >= y0) & (boxes9[:, 1] < y1))
            boxes9, labels, valid = boxes9[inside], labels[inside], valid[inside]
        return {
            "frame_id": rec["token"],
            "image": None,
            "image_shape": None,
            "points": torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)),
            "boxes_3d": torch.from_numpy(np.ascontiguousarray(boxes9[:, :7], dtype=np.float32)),
            "velocity": torch.from_numpy(np.ascontiguousarray(boxes9[:, 7:9], dtype=np.float32)),
            "velocity_valid": torch.from_numpy(valid.astype(bool)),
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "ignore_boxes": torch.zeros((0, 7), dtype=torch.float32),
            "ignore_labels": torch.zeros((0,), dtype=torch.int64),
            "calib": None,
            "paint_channels": 0,
        }
