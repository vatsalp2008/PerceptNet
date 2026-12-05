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
            Truck, ...) so nothing is pasted over them.
        augment_cfg: keyword arguments for :class:`AugmentationPipeline`.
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

    def __getitem__(self, idx: int) -> Dict:
        frame_id = self.frame_ids[idx]
        calib = self.get_calib(frame_id)
        image = self._load_image(frame_id) if self.load_image else None
        image_shape = tuple(image.shape[-2:]) if image is not None else self.get_image_shape(frame_id)
        points = self.get_points(frame_id, calib, image_shape)
        boxes_lidar, labels, _ = self.get_labels_lidar(frame_id, calib)

        if self.augment:
            if self.gt_sampler is not None:
                points, boxes_lidar, labels = self.gt_sampler(
                    points, boxes_lidar, labels, avoid=self.get_other_boxes_lidar(frame_id, calib))
            if self._augmenter is not None:
                pts_aug, boxes_aug = self._augmenter(points[:, :4].astype(np.float64), boxes_lidar)
                points = pts_aug.astype(np.float32)
                boxes_lidar = boxes_aug

        if self.pc_range is not None:
            points, boxes_lidar, labels = filter_to_range(points, boxes_lidar, labels, self.pc_range)

        sample = {
            "frame_id": frame_id,
            "image": image,
            "image_shape": image_shape,
            "points": torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)),
            "boxes_3d": torch.from_numpy(np.asarray(boxes_lidar, dtype=np.float32).reshape(-1, 7)),
            "labels": torch.from_numpy(np.asarray(labels, dtype=np.int64).reshape(-1)),
            "calib": calib,
        }
        return sample


def filter_to_range(points: np.ndarray, boxes: np.ndarray, labels: np.ndarray, pc_range):
    """Drop points outside ``pc_range`` and boxes whose BEV center is outside it."""
    x0, y0, z0, x1, y1, z1 = pc_range
    p = np.asarray(points)
    keep_p = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1) & (p[:, 2] >= z0) & (p[:, 2] < z1)
    b = np.asarray(boxes).reshape(-1, 7)
    keep_b = (b[:, 0] >= x0) & (b[:, 0] < x1) & (b[:, 1] >= y0) & (b[:, 1] < y1)
    return p[keep_p], b[keep_b], np.asarray(labels).reshape(-1)[keep_b]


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
