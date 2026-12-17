"""Box painting: the camera's 2D boxes on the LiDAR points (plan A8, early fusion).

Before PointPillars sees a scan, each point gets one extra value per class: the highest score among
that class's 2D boxes containing the point's pixel, 0 if there is none. A pedestrian the camera is
sure of but the LiDAR hits with only a few points then arrives at the pillar network already
marked, which late fusion (the ROI head) cannot do: it only re-scores boxes the LiDAR found.

The 2D boxes come from a per-frame cache (:class:`DetectionCache`, written by
``scripts/cache_detections_2d.py``), so training and evaluation paint with exactly the detections a
given camera produced. Training frames are painted *cross-fitted*: by a camera fine-tuned on the
other fold, one that never saw the image (A6). A camera that memorized its training images would
paint them more cleanly than it ever paints a new drive, and the detector would learn to trust the
paint too much.

Objects pasted by GT sampling keep the paint of their own source frame (:meth:`Painter.paint_object`):
the image of the frame they are pasted into does not show them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

CACHE_VERSION = 1


def paint_pixels(uv: np.ndarray, visible: np.ndarray, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
                 num_classes: int, min_score: float = 0.0) -> np.ndarray:
    """``(N, num_classes)`` float32: per point and class, the highest score of that class's boxes
    (``(M, 4)`` x1 y1 x2 y2 pixels, edges included) containing the point's pixel ``uv``; 0 for a
    point that is not ``visible`` or lies in no box of the class. Boxes below ``min_score`` and
    labels outside ``[0, num_classes)`` are ignored."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    out = np.zeros((len(uv), num_classes), dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    keep = (scores >= min_score) & (labels >= 0) & (labels < num_classes)
    if not len(uv) or not keep.any():
        return out
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    vis = np.flatnonzero(np.asarray(visible, dtype=bool).reshape(-1))
    if not len(vis):
        return out
    u, v = uv[vis, 0:1], uv[vis, 1:2]
    inside = (u >= boxes[None, :, 0]) & (u <= boxes[None, :, 2]) & (v >= boxes[None, :, 1]) & (v <= boxes[None, :, 3])
    vals = np.where(inside, scores[None, :], np.float32(0.0))           # (V, M)
    for c in np.unique(labels):
        out[vis, c] = vals[:, labels == c].max(axis=1)
    return out


def paint_cloud(points: np.ndarray, calib, image_shape, boxes, scores, labels, num_classes: int,
                min_score: float = 0.0) -> np.ndarray:
    """:func:`paint_pixels` for LiDAR points ``(N, >=3)``: projected with ``calib``, visible when in
    front of the camera and inside ``image_shape`` ``(height, width)`` (the camera-view crop's test)."""
    points = np.asarray(points)
    if len(points) == 0 or len(np.asarray(boxes).reshape(-1, 4)) == 0:
        return np.zeros((len(points), num_classes), dtype=np.float32)
    uv, depth = calib.velo_to_image(np.asarray(points[:, :3], dtype=np.float64))
    h, w = image_shape[:2]
    visible = (depth > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return paint_pixels(uv, visible, boxes, scores, labels, num_classes, min_score)


class DetectionCache:
    """2D detections per frame, with what produced them.

    Stored as one ``.npz`` without pickled objects: ``frame_ids``, ``image_hw`` ``(F, 2)``,
    ``offsets`` ``(F + 1,)`` into the flat ``boxes`` ``(D, 4)`` / ``scores`` / ``labels`` (class
    indices in ``meta["classes"]``), ``camera`` ``(F,)`` (index into ``meta["cameras"]``) and
    ``meta`` (JSON: the cameras by file name and SHA-256, the folds they were fine-tuned on, the
    thresholds and the decoding).
    """

    def __init__(self, frame_ids: Sequence[str], image_hw, offsets, boxes, scores, labels, camera, meta: dict):
        self.frame_ids = [str(f) for f in frame_ids]
        self.index = {f: i for i, f in enumerate(self.frame_ids)}
        if len(self.index) != len(self.frame_ids):
            raise ValueError("a frame appears twice in the detection cache")
        self.image_hw = np.asarray(image_hw, dtype=np.int32).reshape(-1, 2)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        self.labels = np.asarray(labels, dtype=np.int8).reshape(-1)
        self.camera = np.asarray(camera, dtype=np.int8).reshape(-1)
        self.meta = dict(meta)
        n = len(self.frame_ids)
        if len(self.image_hw) != n or len(self.offsets) != n + 1 or len(self.camera) != n:
            raise ValueError("detection cache arrays disagree on the number of frames")
        if not (len(self.boxes) == len(self.scores) == len(self.labels) == int(self.offsets[-1])):
            raise ValueError("detection cache arrays disagree on the number of detections")

    @classmethod
    def from_frames(cls, frames: Dict[str, dict], meta: dict) -> "DetectionCache":
        """From ``{frame_id: {boxes, scores, labels, image_hw, camera}}``, in sorted frame order."""
        ids = sorted(frames)
        counts = [len(np.asarray(frames[f]["scores"]).reshape(-1)) for f in ids]
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

        def cat(key, shape, dtype):
            parts = [np.asarray(frames[f][key], dtype=dtype).reshape(shape) for f in ids]
            return np.concatenate(parts) if parts else np.zeros((0,) + shape[1:], dtype=dtype)

        return cls(ids, [frames[f]["image_hw"] for f in ids], offsets, cat("boxes", (-1, 4), np.float32),
                   cat("scores", (-1,), np.float32), cat("labels", (-1,), np.int8),
                   [frames[f].get("camera", 0) for f in ids], meta)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, frame_ids=np.array(self.frame_ids), image_hw=self.image_hw, offsets=self.offsets,
                            boxes=self.boxes, scores=self.scores, labels=self.labels, camera=self.camera,
                            meta=np.array(json.dumps({**self.meta, "version": CACHE_VERSION})))
        tmp.replace(path)

    @classmethod
    def load(cls, path) -> "DetectionCache":
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            if meta.get("version") != CACHE_VERSION:
                raise ValueError(f"{path}: detection cache version {meta.get('version')}, expected {CACHE_VERSION}")
            return cls(d["frame_ids"], d["image_hw"], d["offsets"], d["boxes"], d["scores"], d["labels"],
                       d["camera"], meta)

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __contains__(self, frame_id) -> bool:
        return str(frame_id) in self.index

    def get(self, frame_id) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
        """``(boxes, scores, labels, (height, width))`` of a frame."""
        i = self.index.get(str(frame_id))
        if i is None:
            raise KeyError(f"frame {frame_id} is not in the 2D detection cache ({len(self)} frames); "
                           f"cache it with scripts/cache_detections_2d.py")
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.boxes[a:b], self.scores[a:b], self.labels[a:b].astype(np.int64), tuple(int(x) for x in self.image_hw[i])

    def camera_of(self, frame_id) -> dict:
        return self.meta["cameras"][int(self.camera[self.index[str(frame_id)]])]


class Painter:
    """Paints scans and pasted objects from a :class:`DetectionCache`.

    Args:
        cache: the 2D detections of every frame that will be painted (and, in training, of every
            frame a pasted object comes from).
        classes: the detector's classes, in order; they must be the cache's.
        min_score: boxes below this are ignored (A8: 0.1).
        calib_dir: KITTI ``calib`` directory, for pasted objects' source frames.
        channels: the classes that get a paint column, in the detector's order (None: every class,
            A8; A10: Pedestrian only).
    """

    def __init__(self, cache: DetectionCache, classes: Sequence[str], min_score: float = 0.1, calib_dir=None,
                 channels: Optional[Sequence[str]] = None):
        if tuple(cache.meta.get("classes", ())) != tuple(classes):
            raise ValueError(f"the detection cache has classes {cache.meta.get('classes')}, the model {list(classes)}")
        self.cache, self.classes, self.min_score = cache, tuple(classes), float(min_score)
        self.channel_names = channel_names(classes, channels)
        self._keep = [self.classes.index(c) for c in self.channel_names]
        self.calib_dir = Path(calib_dir) if calib_dir is not None else None
        self._calibs: Dict[str, object] = {}

    @property
    def channels(self) -> int:
        return len(self.channel_names)

    def paint(self, frame_id, points: np.ndarray, calib, image_shape=None) -> np.ndarray:
        """``(N, C)`` paint of ``points`` (that frame's LiDAR frame) from the frame's detections, one
        column per paint channel."""
        boxes, scores, labels, hw = self.cache.get(frame_id)
        full = paint_cloud(points, calib, image_shape or hw, boxes, scores, labels, len(self.classes),
                           self.min_score)
        return full if len(self._keep) == len(self.classes) else np.ascontiguousarray(full[:, self._keep])

    def _calib(self, frame_id):
        if frame_id not in self._calibs:
            from perceptnet.data.calibration import Calibration

            if self.calib_dir is None:
                raise ValueError("painting pasted objects needs the calib directory")
            self._calibs[frame_id] = Calibration.from_file(self.calib_dir / f"{frame_id}.txt")
        return self._calibs[frame_id]

    def paint_object(self, info: dict, rel_points: np.ndarray) -> np.ndarray:
        """Paint a GT-database object (:func:`perceptnet.data.gt_sampling.build_gt_database`) from its
        source frame: its points are stored relative to ``info["box"]``'s center in that frame."""
        fid = str(info["frame_id"])
        src = np.asarray(rel_points, dtype=np.float64)[:, :3] + np.asarray(info["box"], dtype=np.float64)[:3]
        return self.paint(fid, src, self._calib(fid))


def zero_paint(num_classes: int):
    """A stand-in for :meth:`Painter.paint_object` when the camera is off: zeros."""
    def paint(_info, rel_points):
        return np.zeros((len(rel_points), num_classes), dtype=np.float32)
    return paint


def painting_config(cfg_dict: dict) -> Optional[dict]:
    """The ``painting:`` section when painting is on, else None."""
    p = (cfg_dict or {}).get("painting") or {}
    return p if p.get("enabled") else None


def channel_names(classes: Sequence[str], channels: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    """The classes that get a paint column, in the detector's class order: ``channels`` (a subset of
    ``classes``) or every class when None."""
    classes = tuple(classes)
    if channels is None:
        return classes
    if isinstance(channels, str):                     # one class, e.g. --set +painting.channels=Pedestrian
        channels = [channels]
    unknown = [c for c in channels if c not in classes]
    if unknown or not channels:
        raise ValueError(f"painting.channels must be a non-empty subset of {list(classes)}, got {list(channels)}")
    return tuple(c for c in classes if c in set(channels))


def check_point_features(cfg_dict: dict) -> int:
    """Paint channels of a config (0 without painting); raises if ``model.num_point_features`` does
    not leave room for them."""
    p = painting_config(cfg_dict)
    if p is None:
        return 0
    channels = len(channel_names(cfg_dict["dataset"]["classes"], p.get("channels")))
    nf = int(cfg_dict["model"].get("num_point_features", 4))
    if nf != 4 + channels:
        raise ValueError(f"painting adds {channels} channels to x, y, z, intensity: model.num_point_features must be "
                         f"{4 + channels}, not {nf}")
    return channels


def resolve_cache_path(root, path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def build_painter(cfg_dict: dict, root, which: str, cache=None) -> Optional[Painter]:
    """The :class:`Painter` of a config's ``painting:`` section (None without painting): the cache
    ``cache`` if given, else ``painting.<which>_cache`` (``train`` or ``eval``), relative to the
    dataset root."""
    p = painting_config(cfg_dict)
    if p is None:
        return None
    check_point_features(cfg_dict)
    path = cache or p.get(f"{which}_cache")
    if not path:
        raise ValueError(f"painting is enabled, but painting.{which}_cache names no 2D detection cache")
    path = resolve_cache_path(root, path)
    if not path.is_file():
        raise FileNotFoundError(f"2D detection cache {path} missing: run scripts/cache_detections_2d.py")
    return Painter(DetectionCache.load(path), cfg_dict["dataset"]["classes"], min_score=p.get("min_score", 0.1),
                   calib_dir=Path(root) / "training" / "calib", channels=p.get("channels"))
