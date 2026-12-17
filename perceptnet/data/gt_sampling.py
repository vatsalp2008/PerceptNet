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

from perceptnet.data.road_plane import ground_height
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


def thinned_below(min_points: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Objects that point dropout thinned below their class's minimum: they had at least
    ``min_points`` points before and have fewer after ("PD-safe" dropout, ADR-006)."""
    return (np.asarray(after) < np.asarray(min_points)) & (np.asarray(before) >= np.asarray(min_points))


def kitti_difficulty(height_px: float, occlusion: int, truncation: float) -> int:
    """0 easy, 1 moderate, 2 hard, -1 none of them (too small / occluded / truncated)."""
    if height_px >= 40 and occlusion <= 0 and truncation <= 0.15:
        return 0
    if height_px >= 25 and occlusion <= 1 and truncation <= 0.30:
        return 1
    if height_px >= 25 and occlusion <= 2 and truncation <= 0.50:
        return 2
    return -1


def build_gt_database(dataset, out_dir, info_path, log_every: int = 500,
                      difficulty_height_offset: float = 0.0, rings: bool = False) -> Dict[str, List[dict]]:
    """Cut every GT object's points out of ``dataset`` (a KITTIDataset, train split).

    Writes ``<out_dir>/<frame>_<class>_<i>.bin`` (float32 ``(n, 4)``, xyz relative to
    the box center) and a pickle of per-class info dicts at ``info_path``. Build it from full
    scans (a dataset with ``fov_only=False``) so objects at the image border keep all their
    points. ``difficulty_height_offset``: added to the 2D box height when grading difficulty
    (OpenPCDet counts pixels inclusively, ``y2 - y1 + 1``). ``rings``: also write each object's
    laser rings (``<path>.ring``, uint8, :mod:`perceptnet.data.lidar_rings`; full scans only),
    which beam simulation needs for pasted objects.
    """
    from perceptnet.data.kitti_dataset import load_kitti_labels
    from perceptnet.data.lidar_rings import point_rings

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
        scan_rings = point_rings(points) if rings else None
        for i, (b, lbl, r) in enumerate(zip(boxes, labels, raw)):
            name = dataset.classes[int(lbl)]
            obj = points[inside[:, i]].copy()
            obj[:, :3] -= b[:3]
            rel = f"{frame_id}_{name}_{i}.bin"
            obj.astype(np.float32).tofile(out_dir / rel)
            info = {
                "name": name, "path": rel, "frame_id": frame_id, "box": b.astype(np.float64),
                "num_points": int(len(obj)),
                "difficulty": kitti_difficulty(r.height_px + difficulty_height_offset, r.occlusion, r.truncation),
            }
            if scan_rings is not None:
                scan_rings[inside[:, i]].astype(np.uint8).tofile(out_dir / f"{rel}.ring")
                info["ring_path"] = f"{rel}.ring"
            infos[name].append(info)
        if log_every and (n + 1) % log_every == 0:
            print(f"  gt database: {n + 1}/{len(dataset.frame_ids)} frames")
    Path(info_path).parent.mkdir(parents=True, exist_ok=True)
    with open(info_path, "wb") as f:
        pickle.dump({"db_dir": str(out_dir), "infos": infos}, f)
    return infos


def add_rings_to_database(dataset, info_path, log_every: int = 500) -> int:
    """Write the laser rings of every object of an existing database built from ``dataset``'s full
    scans (``<path>.ring`` next to each object's points, ``ring_path`` in its info), checking that
    the objects' points are the ones the scans give now. Returns the number of objects."""
    from perceptnet.data.lidar_rings import point_rings

    info_path = Path(info_path)
    with open(info_path, "rb") as f:
        db = pickle.load(f)
    db_dir = Path(db["db_dir"])
    if not db_dir.is_absolute() or not db_dir.exists():
        db_dir = info_path.parent / db_dir.name
    by_frame: Dict[str, List[dict]] = {}
    for infos in db["infos"].values():
        for info in infos:
            by_frame.setdefault(info["frame_id"], []).append(info)
    done = 0
    for n, frame_id in enumerate(sorted(by_frame)):
        calib = dataset.get_calib(frame_id)
        points = dataset.get_points(frame_id, calib)
        boxes, _, _ = dataset.get_labels_lidar(frame_id, calib)
        inside = points_in_boxes(points[:, :3], boxes)
        scan_rings = point_rings(points)
        for info in by_frame[frame_id]:
            i = int(Path(info["path"]).stem.rsplit("_", 1)[1])
            stored = np.fromfile(db_dir / info["path"], dtype=np.float32).reshape(-1, 4)
            obj = points[inside[:, i]].astype(np.float32)
            obj[:, :3] -= boxes[i, :3].astype(np.float32)
            if stored.shape != obj.shape or not np.allclose(stored, obj, atol=1e-4):
                raise ValueError(f"{info['path']}: the database was not built from these scans")
            scan_rings[inside[:, i]].astype(np.uint8).tofile(db_dir / f"{info['path']}.ring")
            info["ring_path"] = f"{info['path']}.ring"
            done += 1
        if log_every and (n + 1) % log_every == 0:
            print(f"  rings: {n + 1}/{len(by_frame)} frames")
    tmp = info_path.with_suffix(info_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(db, f)
    tmp.replace(info_path)
    return done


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
                 seed: Optional[int] = None, limit_whole_scene: bool = True, collision: str = "keep_first",
                 use_road_plane: bool = False, rings: bool = False):
        """``limit_whole_scene``: ``sample_groups`` caps the scene's objects of a class, existing
        ones included (the first models); False draws ``sample_groups`` new candidates per class
        whatever the scene holds (OpenPCDet's PointPillars). ``collision``: among candidates that
        overlap each other, ``keep_first`` keeps the earlier one; ``drop_both`` drops all of them
        (OpenPCDet). ``use_road_plane``: stand each pasted object on the target frame's road plane
        when the caller passes one (``plane=``, :mod:`perceptnet.data.road_plane`). ``rings``: pasted
        points carry their laser ring as a 5th column (the scene's points must too; beam
        simulation, :mod:`perceptnet.data.lidar_rings`); needs a database built with rings."""
        self.use_road_plane = use_road_plane
        self.rings = rings
        if collision not in ("keep_first", "drop_both"):
            raise ValueError(f"collision must be 'keep_first' or 'drop_both', got {collision!r}")
        self.limit_whole_scene = limit_whole_scene
        self.collision = collision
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
        if rings and any("ring_path" not in i for pool in self.pools.values() for i in pool):
            raise ValueError(f"{info_path} has no laser rings: add them with "
                             "scripts/create_gt_database.py --add-rings")
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return sum(len(p) for p in self.pools.values())

    def __call__(self, points: np.ndarray, boxes: np.ndarray, labels: np.ndarray,
                 avoid: Optional[np.ndarray] = None, rng: Optional[np.random.Generator] = None,
                 plane: Optional[np.ndarray] = None, paint=None):
        """Paste objects into the scene. ``avoid``: boxes of objects that are not
        training targets (Van, Truck, ...) but must not be pasted over either. Candidates are
        drawn from ``rng`` (a per-sample generator, ADR-009), else from the sampler's own stream.
        ``paint``: ``(info, points relative to the box) -> (n, C)``, the paint columns pasted points
        carry (box painting, :meth:`perceptnet.data.painting.Painter.paint_object`: the paint of the
        object's own source frame); the scene's points must carry them too."""
        if paint is not None and self.rings:
            raise ValueError("pasted points carry either laser rings or paint, not both")
        rng = self.rng if rng is None else rng
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        avoid = np.zeros((0, 7)) if avoid is None else np.asarray(avoid, dtype=np.float64).reshape(-1, 7)
        occupied = np.concatenate([boxes, avoid])
        existing = occupied.copy()
        new_boxes, new_labels, new_points = [], [], []
        for cls_idx, name in enumerate(self.classes):
            want = self.sample_groups.get(name, 0)
            if self.limit_whole_scene:
                want -= int((labels == cls_idx).sum())
            pool = self.pools.get(name, [])
            if want <= 0 or not pool:
                continue
            cand = [pool[i] for i in rng.choice(len(pool), size=min(want, len(pool)), replace=False)]
            cand_boxes = np.stack([c["box"] for c in cand])
            # collisions with the scene (and already accepted pastes), then among candidates
            ok = np.ones(len(cand), dtype=bool)
            if len(existing):
                ok &= ~(iou_bev(cand_boxes, existing) > 0).any(axis=1)
            if self.collision == "drop_both":           # any candidate touching another goes
                among = iou_bev(cand_boxes, cand_boxes) > 0
                np.fill_diagonal(among, False)
                ok &= ~among.any(axis=1)
            else:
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
                if plane is not None and self.use_road_plane:    # bottom onto this frame's road
                    b = b.copy()
                    b[2] -= (b[2] - b[5] / 2.0) - float(ground_height(plane, b[0], b[1]))
                pts = np.fromfile(self.db_dir / c["path"], dtype=np.float32).reshape(-1, 4).copy()
                if self.rings:
                    pts = np.c_[pts, np.fromfile(self.db_dir / c["ring_path"], dtype=np.uint8).astype(np.float32)]
                if paint is not None:                       # painted in its source frame, before moving
                    pts = np.c_[pts, np.asarray(paint(c, pts[:, :3]), dtype=np.float32)]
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
