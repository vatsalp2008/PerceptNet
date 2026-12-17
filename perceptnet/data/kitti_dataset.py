"""KITTI 3D Object Detection dataset loader.

Returns, per frame, the synchronized camera image + LiDAR cloud, ground-truth 3D
boxes in the **LiDAR frame** (canonical ``[x, y, z, dx, dy, dz, heading]``), integer
class labels, and the frame's :class:`~perceptnet.data.calibration.Calibration`.

Directory layout (see README "Dataset setup")::

    root/<split>/{image_2, velodyne, label_2, calib}/<frame_id>.{png,bin,txt,txt}

Frame lists: the standard 3,712 / 3,769 ``train`` / ``val`` partition of KITTI's
7,481 labeled frames (Chen et al., 3DOP, NeurIPS 2015) ships in
``perceptnet/data/splits``; pass ``frame_ids=read_split("train")``. Training on
``val`` frames and then reporting val AP is the classic leak this guards against.

Field of view: KITTI only labels objects visible in the front camera, so LiDAR
points outside the image are dropped by default (``fov_only=True``). Otherwise the
unlabeled cars beside the vehicle become "background" in training and false
positives in evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from perceptnet.data.calibration import Calibration, boxes_camera_to_lidar
from perceptnet.data.gt_sampling import points_in_boxes, thinned_below
from perceptnet.utils import sample_rng

try:  # torch is required to use the Dataset, but importing this module must not need it
    import torch
    from torch.utils.data import Dataset as _TorchDataset

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised only in torch-less envs
    _HAS_TORCH = False

    class _TorchDataset:  # minimal shim so the class can still be defined/imported
        pass


DEFAULT_CLASSES = ("Car", "Pedestrian", "Cyclist")
SPLITS_DIR = Path(__file__).resolve().parent / "splits"


def read_split(split) -> List[str]:
    """Frame ids of a named split (``"train"``, ``"val"``) or of a split file path."""
    path = Path(split)
    if not path.is_file():
        path = SPLITS_DIR / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"unknown split {split!r}: not a file and not in {SPLITS_DIR}")
    return path.read_text().split()


def read_image_shape(path) -> tuple:
    """``(height, width)`` of an image, reading only its header."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
    return h, w


@dataclass
class KittiLabel:
    """One parsed KITTI ``label_2`` row."""

    type: str
    truncation: float
    occlusion: int
    alpha: float
    bbox2d: np.ndarray        # (4,) x1, y1, x2, y2 in the image
    box_cam: np.ndarray       # (7,) [x, y, z, l, w, h, rotation_y] (camera frame)

    @property
    def height_px(self) -> float:
        return float(self.bbox2d[3] - self.bbox2d[1])


def load_kitti_labels(path, keep_dontcare: bool = False) -> List[KittiLabel]:
    """Parse a KITTI ``label_2/<id>.txt`` file (``DontCare`` rows skipped by default)."""
    labels: List[KittiLabel] = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 15:
            continue
        typ = parts[0]
        if typ == "DontCare" and not keep_dontcare:
            continue
        vals = [float(p) for p in parts[1:15]]
        truncation, occlusion, alpha = vals[0], int(vals[1]), vals[2]
        bbox2d = np.array(vals[3:7])
        h, w, l = vals[7], vals[8], vals[9]
        x, y, z = vals[10], vals[11], vals[12]
        rotation_y = vals[13]
        labels.append(
            KittiLabel(
                type=typ,
                truncation=truncation,
                occlusion=occlusion,
                alpha=alpha,
                bbox2d=bbox2d,
                box_cam=np.array([x, y, z, l, w, h, rotation_y]),
            )
        )
    return labels


def load_velodyne(path) -> np.ndarray:
    """Load a KITTI ``.bin`` Velodyne scan as ``(N, 4)`` float32 (x, y, z, intensity)."""
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)


class KITTIDataset(_TorchDataset):
    """KITTI 3D detection dataset (torch ``Dataset``).

    Args:
        root: dataset root containing the ``<split>`` directory.
        split: ``"training"`` or ``"testing"``.
        classes: class names kept (others are dropped); label index is the position
            in this tuple.
        augment: apply LiDAR augmentation (training only).
        frame_ids: explicit list of frame ids (e.g. ``read_split("train")``); if
            ``None`` they are discovered from the ``velodyne`` directory.
        fov_only: keep only LiDAR points that project into the camera image.
        pc_range: optional ``(xmin, ymin, zmin, xmax, ymax, zmax)``; points outside it
            are dropped, and so are GT boxes whose center leaves it (applied after
            augmentation, so rotated-out objects are not supervised).
        load_image: read the camera image (set False for LiDAR-only training; the
            sample's ``image`` is then ``None``).
        gt_sampler: optional callable ``(points, boxes, labels, avoid=...) -> (points,
            boxes, labels)`` applied before the global augmentations (GT-database
            sampling); ``avoid`` holds the boxes of labeled non-target objects (Van,
            Truck, ...) so nothing is pasted over them. Indexed with ``(epoch, index)``
            pairs, the dataset also passes ``rng=`` (the sample's generator).
        augment_cfg: keyword arguments for :class:`AugmentationPipeline`.
        seed: run seed. Indexed with ``(epoch, index)`` pairs (from :class:`EpochSampler`), a
            sample's augmentation and pasted objects come from generators seeded by ``(seed,
            epoch, frame number)`` (ADR-009), so they don't depend on workers or on resumes.
            A plain integer index uses the components' own streams instead.
        road_planes: frame id -> road plane ``(a, b, c)`` (:mod:`perceptnet.data.road_plane`),
            passed to the GT sampler as ``plane=`` so pasted objects stand on this frame's road.
        ignore_thinned: class name -> minimum points. Objects that point dropout thins below
            their class's minimum stop being training targets and become ``ignore_boxes``, so
            the detector is not taught to find a pedestrian from one or two points (ADR-006).
        painter: box painting (plan A8, :class:`perceptnet.data.painting.Painter`): every point gets
            one column per class after intensity, the camera's score at its pixel; pasted objects
            get their source frame's.
        paint_off: paint columns of zeros, as when the camera is off (needs no painter).
        paint_channels: with ``paint_off``, how many zero columns (default one per class; a painted
            config's count is ``perceptnet.data.painting.check_point_features``). A painter sets its own.
        paint_dropout: share of training frames whose paint is all set to zero (ADR-006), drawn
            from the sample's own stream.
    """

    def __init__(
        self,
        root,
        split: str = "training",
        classes: Sequence[str] = DEFAULT_CLASSES,
        augment: bool = False,
        frame_ids: Optional[Sequence[str]] = None,
        fov_only: bool = True,
        pc_range: Optional[Sequence[float]] = None,
        load_image: bool = True,
        gt_sampler=None,
        augment_cfg: Optional[dict] = None,
        seed: int = 0,
        road_planes: Optional[Dict[str, np.ndarray]] = None,
        ignore_thinned: Optional[Dict[str, int]] = None,
        beam_sim: Optional[dict] = None,
        painter=None,
        paint_off: bool = False,
        paint_dropout: float = 0.0,
        paint_channels: Optional[int] = None,
    ):
        if not _HAS_TORCH:
            raise ImportError("KITTIDataset requires torch; install requirements.txt")
        self.root = Path(root) / split
        self.split = split
        self.classes = tuple(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.image_dir = self.root / "image_2"
        self.velodyne_dir = self.root / "velodyne"
        self.label_dir = self.root / "label_2"
        self.calib_dir = self.root / "calib"

        if frame_ids is not None:
            self.frame_ids = list(frame_ids)
        else:
            self.frame_ids = sorted(p.stem for p in self.velodyne_dir.glob("*.bin"))

        self.fov_only = fov_only
        self.pc_range = tuple(pc_range) if pc_range is not None else None
        self.load_image = load_image
        self.gt_sampler = gt_sampler if augment else None
        self.augment = augment
        self.seed = int(seed)
        self.road_planes = road_planes                # frame id -> (a, b, c), for GT sampling
        self.ignore_thinned = ignore_thinned          # class -> min points ("PD-safe" point dropout)
        # beam simulation (plan A5): {"prob", "modes"}; scans then carry their laser rings until thinned
        self.beam_sim = beam_sim if augment and beam_sim and float(beam_sim.get("prob", 0)) > 0 else None
        if self.beam_sim is not None and gt_sampler is not None and not getattr(gt_sampler, "rings", False):
            raise ValueError("beam simulation needs a GT sampler with rings (GTSampler(rings=True))")
        self.painter = painter
        self.paint_off = bool(paint_off)
        if painter is not None:
            self.paint_channels = painter.channels
        elif self.paint_off:
            self.paint_channels = int(paint_channels) if paint_channels else len(self.classes)
        else:
            self.paint_channels = 0
        self.paint_dropout = float(paint_dropout) if augment else 0.0
        if self.paint_channels and self.beam_sim is not None:
            raise ValueError("box painting and beam simulation cannot be combined (both add point columns)")
        self._augmenter = None
        if augment:
            from perceptnet.data.augmentation import AugmentationPipeline

            self._augmenter = AugmentationPipeline(**(augment_cfg or {}))

    def __len__(self) -> int:
        return len(self.frame_ids)

    def reseed(self, seed: int) -> None:
        """Give this copy of the dataset its own augmentation random stream."""
        if self._augmenter is not None:
            self._augmenter.reseed(seed)
        if self.gt_sampler is not None and hasattr(self.gt_sampler, "reseed"):
            self.gt_sampler.reseed(seed + 1)

    def _load_image(self, frame_id: str):
        import cv2

        path = self.image_dir / f"{frame_id}.png"
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"could not read image {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # CHW float tensor in [0, 1]
        return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

    def get_calib(self, frame_id: str) -> Calibration:
        return Calibration.from_file(self.calib_dir / f"{frame_id}.txt")

    def get_image_shape(self, frame_id: str) -> tuple:
        return read_image_shape(self.image_dir / f"{frame_id}.png")

    def get_points(self, frame_id: str, calib: Optional[Calibration] = None,
                   image_shape: Optional[tuple] = None) -> np.ndarray:
        """``(N, 4)`` float32 cloud, restricted to the camera FOV if ``fov_only``."""
        points = load_velodyne(self.velodyne_dir / f"{frame_id}.bin")
        if self.fov_only:
            calib = calib or self.get_calib(frame_id)
            image_shape = image_shape or self.get_image_shape(frame_id)
            _, _, mask = calib.project_lidar_to_image(points[:, :3], image_shape)
            points = points[mask]
        return points

    def get_points_with_rings(self, frame_id: str, calib: Optional[Calibration] = None,
                              image_shape: Optional[tuple] = None) -> np.ndarray:
        """``(N, 5)``: :meth:`get_points` plus each point's laser ring, from the full scan's
        order before the camera-view crop (:mod:`perceptnet.data.lidar_rings`)."""
        from perceptnet.data.lidar_rings import point_rings

        points = load_velodyne(self.velodyne_dir / f"{frame_id}.bin")
        points = np.c_[points, point_rings(points).astype(np.float32)]
        if self.fov_only:
            calib = calib or self.get_calib(frame_id)
            image_shape = image_shape or self.get_image_shape(frame_id)
            _, _, mask = calib.project_lidar_to_image(points[:, :3], image_shape)
            points = points[mask]
        return points

    def _beam_sim(self, points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Thin ``(N, 5)`` points to a sparser sensor's rings on ``prob`` of the frames."""
        from perceptnet.data.lidar_rings import BEAM_SIM_MODES, beam_sim_keep

        if rng.random() >= float(self.beam_sim["prob"]):
            return points
        modes = tuple(self.beam_sim.get("modes") or BEAM_SIM_MODES)
        return points[beam_sim_keep(points[:, 4], modes[int(rng.integers(len(modes)))], rng)]

    def get_annotation(self, frame_id: str) -> Dict:
        """Every label row of a frame, in the form the KITTI evaluator needs.

        Unlike the training targets this keeps ``DontCare`` and non-target classes
        (``Van`` and ``Person_sitting`` are "ignored", not "wrong", for Car and
        Pedestrian). ``boxes_lidar`` is NaN for ``DontCare`` rows, which have no 3D box.
        ``boxes_camera`` holds the label rows' own camera-frame boxes ``[x, y, z, l, w, h,
        ry]``, which the evaluator intersects, as the devkit does.
        """
        calib = self.get_calib(frame_id)
        rows = load_kitti_labels(self.label_dir / f"{frame_id}.txt", keep_dontcare=True)
        n = len(rows)
        names = np.array([r.type for r in rows], dtype=object)
        boxes_lidar = np.full((n, 7), np.nan)
        boxes_camera = np.full((n, 7), np.nan)
        real = names != "DontCare"
        if real.any():
            boxes_camera[real] = np.stack([r.box_cam for r in rows])[real]
            boxes_lidar[real] = boxes_camera_to_lidar(boxes_camera[real], calib)
        return {
            "frame_id": frame_id,
            "name": names,
            "truncated": np.array([r.truncation for r in rows], dtype=np.float64),
            "occluded": np.array([r.occlusion for r in rows], dtype=np.int64),
            "alpha": np.array([r.alpha for r in rows], dtype=np.float64),
            "bbox": np.stack([r.bbox2d for r in rows]) if n else np.zeros((0, 4)),
            "boxes_lidar": boxes_lidar,
            "boxes_camera": boxes_camera,
            "image_shape": self.get_image_shape(frame_id),
        }

    def get_labels_lidar(self, frame_id: str, calib: Calibration):
        """Return ``(boxes_lidar (M,7), labels (M,), raw_labels)`` for a frame."""
        raw = [lbl for lbl in load_kitti_labels(self.label_dir / f"{frame_id}.txt")
               if lbl.type in self.class_to_idx]
        if not raw:
            return np.zeros((0, 7)), np.zeros((0,), dtype=np.int64), []
        boxes_cam = np.stack([lbl.box_cam for lbl in raw])
        boxes_lidar = boxes_camera_to_lidar(boxes_cam, calib)
        labels = np.array([self.class_to_idx[lbl.type] for lbl in raw], dtype=np.int64)
        return boxes_lidar, labels, raw

    def get_other_boxes_lidar(self, frame_id: str, calib: Calibration) -> np.ndarray:
        """``(K, 7)`` LiDAR-frame boxes of labeled objects that are not training targets
        (Van, Truck, Tram, Misc, Person_sitting; not DontCare, which has no 3D box)."""
        rows = [lbl for lbl in load_kitti_labels(self.label_dir / f"{frame_id}.txt")
                if lbl.type not in self.class_to_idx]
        if not rows:
            return np.zeros((0, 7))
        return boxes_camera_to_lidar(np.stack([lbl.box_cam for lbl in rows]), calib)

    def __getitem__(self, key) -> Dict:
        epoch, idx = key if isinstance(key, tuple) else (None, key)
        frame_id = self.frame_ids[idx]
        calib = self.get_calib(frame_id)
        image = self._load_image(frame_id) if self.load_image else None
        image_shape = tuple(image.shape[-2:]) if image is not None else self.get_image_shape(frame_id)
        if self.beam_sim is not None:
            points = self.get_points_with_rings(frame_id, calib, image_shape)
        else:
            points = self.get_points(frame_id, calib, image_shape)
        if self.paint_channels:
            points = np.c_[points, self.paint(frame_id, points, calib, image_shape)].astype(np.float32)
        boxes_lidar, labels, _ = self.get_labels_lidar(frame_id, calib)

        ignore_boxes, ignore_labels = np.zeros((0, 7)), np.zeros((0,), dtype=np.int64)
        if self.augment:
            rng_gt = rng_aug = None
            if epoch is not None:                     # per-sample streams (ADR-009)
                n = frame_number(frame_id)
                rng_gt = sample_rng(self.seed, epoch, n, "gt_sampling")
                rng_aug = sample_rng(self.seed, epoch, n, "augment")
            if self.gt_sampler is not None:
                kwargs = {"avoid": self.get_other_boxes_lidar(frame_id, calib)}
                if rng_gt is not None:
                    kwargs["rng"] = rng_gt
                if self.road_planes is not None:
                    kwargs["plane"] = self.road_planes.get(frame_id)
                if self.paint_channels:
                    kwargs["paint"] = self._paint_object
                points, boxes_lidar, labels = self.gt_sampler(points, boxes_lidar, labels, **kwargs)
            if self.paint_dropout > 0:                # the camera lost for the whole frame (ADR-006)
                rng_pd = sample_rng(self.seed, 0 if epoch is None else epoch, frame_number(frame_id), "paint_dropout")
                if rng_pd.random() < self.paint_dropout:
                    points = points.copy()
                    points[:, 4:4 + self.paint_channels] = 0.0
            need = before = None
            if self.ignore_thinned and len(boxes_lidar):
                need = np.array([self.ignore_thinned.get(self.classes[int(c)], 0) for c in labels])
                before = points_in_boxes(points[:, :3], boxes_lidar).sum(0)
            if self.beam_sim is not None:
                rng_bs = sample_rng(self.seed, 0 if epoch is None else epoch, frame_number(frame_id), "beam_sim")
                points = self._beam_sim(points, rng_bs)[:, :4]
            if self._augmenter is not None:
                # every column goes through (paint included): only x, y, z move; beam simulation's
                # rings were dropped above
                pts_aug, boxes_aug = self._augmenter(points.astype(np.float64), boxes_lidar, rng=rng_aug)
                points = pts_aug.astype(np.float32)
                boxes_lidar = boxes_aug
            if need is not None:                # beam simulation and dropout thin; the rest is rigid
                thinned = thinned_below(need, before, points_in_boxes(points[:, :3], boxes_lidar).sum(0))
                if thinned.any():
                    ignore_boxes, ignore_labels = boxes_lidar[thinned], labels[thinned]
                    boxes_lidar, labels = boxes_lidar[~thinned], labels[~thinned]

        if self.pc_range is not None:
            points, boxes_lidar, labels = filter_to_range(points, boxes_lidar, labels, self.pc_range)

        sample = {
            "frame_id": frame_id,
            "image": image,
            "image_shape": image_shape,
            "points": torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)),
            "boxes_3d": torch.from_numpy(np.asarray(boxes_lidar, dtype=np.float32).reshape(-1, 7)),
            "labels": torch.from_numpy(np.asarray(labels, dtype=np.int64).reshape(-1)),
            "ignore_boxes": torch.from_numpy(np.asarray(ignore_boxes, dtype=np.float32).reshape(-1, 7)),
            "ignore_labels": torch.from_numpy(np.asarray(ignore_labels, dtype=np.int64).reshape(-1)),
            "calib": calib,
            "paint_channels": self.paint_channels,
        }
        return sample

    def paint(self, frame_id: str, points: np.ndarray, calib: Calibration, image_shape) -> np.ndarray:
        """``(N, C)`` paint columns for a frame's points (zeros with ``paint_off``)."""
        if self.painter is None:
            return np.zeros((len(points), self.paint_channels), dtype=np.float32)
        return self.painter.paint(frame_id, points, calib, image_shape)

    def _paint_object(self, info: dict, rel_points: np.ndarray) -> np.ndarray:
        if self.painter is None:
            return np.zeros((len(rel_points), self.paint_channels), dtype=np.float32)
        return self.painter.paint_object(info, rel_points)


def filter_to_range(points: np.ndarray, boxes: np.ndarray, labels: np.ndarray, pc_range):
    """Drop points outside ``pc_range`` and boxes whose BEV center is outside it."""
    x0, y0, z0, x1, y1, z1 = pc_range
    p = np.asarray(points)
    keep_p = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1) & (p[:, 2] >= z0) & (p[:, 2] < z1)
    b = np.asarray(boxes).reshape(-1, 7)
    keep_b = (b[:, 0] >= x0) & (b[:, 0] < x1) & (b[:, 1] >= y0) & (b[:, 1] < y1)
    return p[keep_p], b[keep_b], np.asarray(labels).reshape(-1)[keep_b]


def frame_number(frame_id: str) -> int:
    """Stable integer for a frame id: the number itself for KITTI ids, else a CRC32."""
    if frame_id.isdigit():
        return int(frame_id)
    import zlib

    return zlib.crc32(frame_id.encode())


class EpochSampler:
    """Training sampler yielding ``(epoch, index)`` pairs (ADR-009).

    The order is a permutation drawn from ``(seed, epoch)`` alone, and the epoch travels with
    every index into the dataset's per-sample random streams. Call :meth:`set_epoch` before
    each epoch; a resumed run then sees exactly the data it would have seen uninterrupted.
    """

    def __init__(self, num_samples: int, seed: int = 0, shuffle: bool = True):
        self.num_samples, self.seed, self.shuffle, self.epoch = int(num_samples), int(seed), shuffle, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def order(self) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.num_samples)
        return sample_rng(self.seed, self.epoch, 0, "shuffle").permutation(self.num_samples)

    def __iter__(self):
        return iter([(self.epoch, int(i)) for i in self.order()])

    def __len__(self) -> int:
        return self.num_samples


def worker_init_fn(worker_id: int) -> None:
    """DataLoader hook: reseed each worker's augmentation RNGs.

    Workers start as copies of the main process, so without this every worker would
    replay the same NumPy random stream (identical flips/rotations/pastes).
    """
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "reseed"):
        info.dataset.reseed(int(info.seed % (2 ** 32)))


def kitti_collate_fn(batch: List[Dict]) -> Dict:
    """Collate variable-length detection samples.

    Images are stacked when they share a size (else left as a list, or ``None`` when
    not loaded); points / boxes / labels / calibs stay lists because their lengths
    differ per frame.
    """
    images = [b["image"] for b in batch]
    if any(im is None for im in images):
        image = None
    elif _HAS_TORCH and len({tuple(im.shape) for im in images}) == 1:
        image = torch.stack(images)
    else:  # KITTI image sizes vary by a few pixels between drives
        image = images
    return {
        "frame_id": [b["frame_id"] for b in batch],
        "image": image,
        "image_shape": [b.get("image_shape") for b in batch],
        "points": [b["points"] for b in batch],
        "boxes_3d": [b["boxes_3d"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "calib": [b["calib"] for b in batch],
    }
