"""Ground-truth database sampling ("GT-paste" augmentation, SECOND / PointPillars).

KITTI's train split has ~14k cars but only ~2k pedestrians and ~700 cyclists, and
most frames contain none of the rare classes. GT sampling cuts every labeled object's
points out of the training frames once (:func:`build_gt_database`), then at training
time pastes random objects into each scene until it holds ``sample_groups[class]``
objects of that class, skipping any whose BEV box would collide with something
already there (:class:`GTSampler`). Points of the scene that fall inside a pasted box
are removed so the pasted object is not interpenetrated by background.

Only the ``train`` split goes into the database, so validation objects cannot leak
into training. Pasting breaks LiDAR-camera consistency (the image does not show the
pasted object), so it is used for the LiDAR branch only, not for fusion training.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from perceptnet.geometry.iou import iou_bev


def points_in_boxes(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """``(N, M)`` bool: point ``n`` lies inside (rotated) box ``m``."""
    points = np.asarray(points, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    if len(points) == 0 or len(boxes) == 0:
        return np.zeros((len(points), len(boxes)), dtype=bool)
    d = points[:, None, :3] - boxes[None, :, :3]                     # (N, M, 3)
    c, s = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    local_x = d[..., 0] * c[None] + d[..., 1] * s[None]
    local_y = -d[..., 0] * s[None] + d[..., 1] * c[None]
    half = boxes[None, :, 3:6] / 2.0
    return (np.abs(local_x) <= half[..., 0]) & (np.abs(local_y) <= half[..., 1]) & (np.abs(d[..., 2]) <= half[..., 2])


def kitti_difficulty(height_px: float, occlusion: int, truncation: float) -> int:
    """0 easy, 1 moderate, 2 hard, -1 none of them (too small / occluded / truncated)."""
    if height_px >= 40 and occlusion <= 0 and truncation <= 0.15:
        return 0
    if height_px >= 25 and occlusion <= 1 and truncation <= 0.30:
        return 1
    if height_px >= 25 and occlusion <= 2 and truncation <= 0.50:
        return 2
    return -1


def build_gt_database(dataset, out_dir, info_path, log_every: int = 500) -> Dict[str, List[dict]]:
    """Cut every GT object's points out of ``dataset`` (a KITTIDataset, train split).

    Writes ``<out_dir>/<frame>_<class>_<i>.bin`` (float32 ``(n, 4)``, xyz relative to
    the box center) and a pickle of per-class info dicts at ``info_path``.
    """
    from perceptnet.data.kitti_dataset import load_kitti_labels

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    infos: Dict[str, List[dict]] = {c: [] for c in dataset.classes}
    for n, frame_id in enumerate(dataset.frame_ids):
        calib = dataset.get_calib(frame_id)
        points = dataset.get_points(frame_id, calib)
        boxes, labels, raw = dataset.get_labels_lidar(frame_id, calib)
        if len(boxes) == 0:
            continue
        inside = points_in_boxes(points[:, :3], boxes)
        for i, (b, lbl, r) in enumerate(zip(boxes, labels, raw)):
            name = dataset.classes[int(lbl)]
            obj = points[inside[:, i]].copy()
            obj[:, :3] -= b[:3]
            rel = f"{frame_id}_{name}_{i}.bin"
            obj.astype(np.float32).tofile(out_dir / rel)
            infos[name].append({
                "name": name, "path": rel, "frame_id": frame_id, "box": b.astype(np.float64),
                "num_points": int(len(obj)), "difficulty": kitti_difficulty(r.height_px, r.occlusion, r.truncation),
            })
        if log_every and (n + 1) % log_every == 0:
            print(f"  gt database: {n + 1}/{len(dataset.frame_ids)} frames")
    Path(info_path).parent.mkdir(parents=True, exist_ok=True)
    with open(info_path, "wb") as f:
        pickle.dump({"db_dir": str(out_dir), "infos": infos}, f)
    return infos


class GTSampler:
    """Paste database objects into a scene (callable used by :class:`KITTIDataset`).

    Args:
        info_path: pickle written by :func:`build_gt_database`.
        classes: class names in label-index order.
        sample_groups: target number of objects per class in each scene.
        min_points: drop database objects with fewer points than this.
        skip_difficulty: database objects of these difficulties are not used
            (OpenPCDet drops -1: objects outside every KITTI difficulty).
    """

    def __init__(self, info_path, classes: Sequence[str], sample_groups: Dict[str, int],
                 min_points: Optional[Dict[str, int]] = None, skip_difficulty: Sequence[int] = (-1,),
                 seed: Optional[int] = None):
        with open(info_path, "rb") as f:
            db = pickle.load(f)
        self.db_dir = Path(db["db_dir"])
        if not self.db_dir.is_absolute() or not self.db_dir.exists():
            self.db_dir = Path(info_path).parent / self.db_dir.name
        self.classes = tuple(classes)
        self.sample_groups = dict(sample_groups)
        min_points = min_points or {}
        self.pools = {
            c: [i for i in db["infos"].get(c, [])
                if i["num_points"] >= min_points.get(c, 0) and i["difficulty"] not in skip_difficulty]
            for c in self.classes
        }
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return sum(len(p) for p in self.pools.values())

    def __call__(self, points: np.ndarray, boxes: np.ndarray, labels: np.ndarray,
                 avoid: Optional[np.ndarray] = None):
        """Paste objects into the scene. ``avoid``: boxes of objects that are not
        training targets (Van, Truck, ...) but must not be pasted over either."""
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        avoid = np.zeros((0, 7)) if avoid is None else np.asarray(avoid, dtype=np.float64).reshape(-1, 7)
        occupied = np.concatenate([boxes, avoid])
        existing = occupied.copy()
        new_boxes, new_labels, new_points = [], [], []
        for cls_idx, name in enumerate(self.classes):
            want = self.sample_groups.get(name, 0) - int((labels == cls_idx).sum())
            pool = self.pools.get(name, [])
            if want <= 0 or not pool:
                continue
            cand = [pool[i] for i in self.rng.choice(len(pool), size=min(want, len(pool)), replace=False)]
            cand_boxes = np.stack([c["box"] for c in cand])
            # collisions with the scene (and already accepted pastes), then among candidates
            ok = np.ones(len(cand), dtype=bool)
            if len(existing):
                ok &= ~(iou_bev(cand_boxes, existing) > 0).any(axis=1)
            for k in range(len(cand)):
                if not ok[k]:
                    continue
                later = np.arange(k + 1, len(cand))
                later = later[ok[later]]
                if len(later):
                    ok[later] &= ~(iou_bev(cand_boxes[k:k + 1], cand_boxes[later])[0] > 0)
            for c, b, keep in zip(cand, cand_boxes, ok):
                if not keep:
                    continue
                pts = np.fromfile(self.db_dir / c["path"], dtype=np.float32).reshape(-1, 4).copy()
                pts[:, :3] += b[:3]
                new_points.append(pts)
                new_boxes.append(b)
                new_labels.append(cls_idx)
            if new_boxes:
                existing = np.concatenate([occupied, np.stack(new_boxes)])
        if not new_boxes:
            return points, boxes, labels
        sampled = np.stack(new_boxes)
        inside = points_in_boxes(points[:, :3], sampled).any(axis=1)
        points = np.concatenate([points[~inside]] + new_points).astype(np.float32)
        return points, np.concatenate([boxes, sampled]), np.concatenate([labels, np.array(new_labels, dtype=np.int64)])
