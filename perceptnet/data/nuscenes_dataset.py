"""nuScenes frames in KITTI's form, for testing the KITTI-trained model on another dataset.

nuScenes (Motional; Boston and Singapore) differs from KITTI in everything the model learned
from: a 32-beam LiDAR mounted higher (KITTI: 64 beams), other cameras, other streets. The spec's
generalization test runs the KITTI model on it *without retraining* and measures the drop. This
loader reads the nuScenes tables directly (no ``nuscenes-devkit``) and returns frames with the
same keys as :class:`~perceptnet.data.kitti_dataset.KITTIDataset`, so the model, the evaluation
runner and the KITTI metric run unchanged:

* **LiDAR.** The ``LIDAR_TOP`` keyframe in a KITTI-like frame: origin at the sensor, axes of the
  vehicle (x forward, y left, z up). Intensity is rescaled from nuScenes' 0-255 to KITTI's 0-1.
  ``sweeps > 1`` adds that many earlier sweeps (20 Hz), moved into the keyframe with the ego
  poses, to make up for the sparser scanner; ``align_height`` shifts z so the ground sits where
  it does under KITTI's lower-mounted LiDAR (``kitti_lidar_height``).
* **Camera.** ``CAM_FRONT``, resized so its focal length is KITTI's (721.5 px): objects then
  appear at the pixel scale the camera branch was trained on, and KITTI's 2D-height difficulty
  rules mean the same distances. ``calib`` is a :class:`Calibration` from that frame to the
  resized image (``P2`` = the scaled intrinsics, ``R0`` = I).
* **Labels.** Car (``vehicle.car``, which in nuScenes includes vans), Pedestrian
  (``human.pedestrian.{adult,child,police_officer,construction_worker}``) and Cyclist
  (``vehicle.bicycle`` with a rider). Like KITTI's labels, only objects that appear in the
  camera image are kept and every other category is left out, so detections on trucks or
  parked bicycles count as false positives, as they would on KITTI. Visibility maps onto
  KITTI's occlusion levels (80-100% -> 0, 40-80% -> 1, 0-40% -> 2) and truncation is the share
  of the projected box outside the image. Objects without a single LiDAR point are ignored
  (occlusion 3), as nuScenes' own evaluation drops them.

The annotations carry no camera-frame boxes, so the metric intersects the LiDAR-frame boxes,
which here are exact for ground truth and detections alike.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from perceptnet.data.calibration import Calibration

KITTI_FOCAL = 721.5377               # KITTI P2 fx = fy (px)
KITTI_LIDAR_HEIGHT = 1.73            # KITTI Velodyne above the road (m)
DEFAULT_CLASSES = ("Car", "Pedestrian", "Cyclist")
PEDESTRIAN_CATEGORIES = {"human.pedestrian.adult", "human.pedestrian.child", "human.pedestrian.police_officer",
                         "human.pedestrian.construction_worker"}
VISIBILITY_TO_OCCLUSION = {"4": 0, "3": 1, "2": 1, "1": 2}      # v80-100, v60-80, v40-60, v0-40


def quaternion_to_matrix(q) -> np.ndarray:
    """Rotation matrix of a unit quaternion ``(w, x, y, z)`` (nuScenes' order)."""
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def make_transform(rotation, translation) -> np.ndarray:
    """4x4 homogeneous transform from a nuScenes ``rotation`` quaternion and ``translation``."""
    T = np.eye(4)
    T[:3, :3] = quaternion_to_matrix(rotation)
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def kitti_class(category: str, attributes: Sequence[str]) -> Optional[str]:
    """KITTI class of a nuScenes annotation, or None for categories KITTI does not label."""
    if category == "vehicle.car":
        return "Car"
    if category in PEDESTRIAN_CATEGORIES:
        return "Pedestrian"
    if category == "vehicle.bicycle" and "cycle.with_rider" in attributes:
        return "Cyclist"
    return None


def box_corners(boxes: np.ndarray) -> np.ndarray:
    """``(N, 8, 3)`` corners of ``[x, y, z, dx, dy, dz, yaw]`` boxes (z = center)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    unit = np.array([[sx, sy, sz] for sz in (-0.5, 0.5) for sx, sy in ((0.5, 0.5), (0.5, -0.5), (-0.5, -0.5),
                                                                        (-0.5, 0.5))])
    local = unit[None] * boxes[:, None, 3:6]
    c, s = np.cos(boxes[:, 6])[:, None], np.sin(boxes[:, 6])[:, None]
    x = local[..., 0] * c - local[..., 1] * s
    y = local[..., 0] * s + local[..., 1] * c
    return np.stack([x, y, local[..., 2]], axis=-1) + boxes[:, None, :3]


class NuScenesDataset:
    """nuScenes keyframes as KITTI-style samples (see the module docstring).

    Args:
        root: directory with ``<version>/`` (the JSON tables), ``samples/`` and ``sweeps/``.
        version: table directory, e.g. ``v1.0-mini``.
        scenes: scene names to use (default: all, in table order).
        sweeps: LiDAR sweeps per frame (1 = the keyframe only).
        align_height: shift z so the road is ``kitti_lidar_height`` below the sensor.
        fov_only: keep only points that project into the (front) camera image, as for KITTI.
        load_image: read and resize ``CAM_FRONT`` (``image`` is None otherwise).
    """

    def __init__(self, root, version: str = "v1.0-mini", scenes: Optional[Sequence[str]] = None,
                 classes: Sequence[str] = DEFAULT_CLASSES, sweeps: int = 1, align_height: bool = False,
                 fov_only: bool = True, load_image: bool = True, camera: str = "CAM_FRONT",
                 kitti_lidar_height: float = KITTI_LIDAR_HEIGHT):
        self.root = Path(root)
        self.version = version
        self.classes = tuple(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.sweeps = max(1, int(sweeps))
        self.align_height = align_height
        self.fov_only = fov_only
        self.load_image = load_image
        self.camera = camera
        self.kitti_lidar_height = kitti_lidar_height

        def table(name):
            return json.loads((self.root / version / f"{name}.json").read_text())

        self.samples = {r["token"]: r for r in table("sample")}
        self.sample_data = {r["token"]: r for r in table("sample_data")}
        self.calibrated = {r["token"]: r for r in table("calibrated_sensor")}
        self.ego_pose = {r["token"]: r for r in table("ego_pose")}
        sensors = {r["token"]: r["channel"] for r in table("sensor")}
        categories = {r["token"]: r["name"] for r in table("category")}
        attributes = {r["token"]: r["name"] for r in table("attribute")}
        instances = {r["token"]: categories[r["category_token"]] for r in table("instance")}
        self.keyframe: Dict[tuple, dict] = {}
        for sd in self.sample_data.values():
            if sd["is_key_frame"]:
                channel = sensors[self.calibrated[sd["calibrated_sensor_token"]]["sensor_token"]]
                self.keyframe[(sd["sample_token"], channel)] = sd
        self.annotations: Dict[str, List[dict]] = defaultdict(list)
        for a in table("sample_annotation"):
            a = dict(a, category=instances[a["instance_token"]],
                     attributes=[attributes[t] for t in a["attribute_tokens"]])
            self.annotations[a["sample_token"]].append(a)
        scene_rows = table("scene")
        if scenes is not None:
            wanted = set(scenes)
            scene_rows = [s for s in scene_rows if s["name"] in wanted]
        self.frame_ids: List[str] = []
        for scene in scene_rows:                         # keyframes in driving order
            token = scene["first_sample_token"]
            while token:
                self.frame_ids.append(token)
                token = self.samples[token]["next"]
        self._cache: Dict[str, dict] = {}

    def __len__(self) -> int:
        return len(self.frame_ids)

    # ------------------------------------------------------------------ #
    # geometry
    # ------------------------------------------------------------------ #
    def _lidar(self, token: str) -> dict:
        return self.keyframe[(token, "LIDAR_TOP")]

    def _frame(self, token: str) -> dict:
        """Transforms of one keyframe, cached: global -> KITTI-like LiDAR frame, and that
        frame -> camera."""
        if token in self._cache:
            return self._cache[token]
        sd = self._lidar(token)
        cs = self.calibrated[sd["calibrated_sensor_token"]]
        T_ego_global = np.linalg.inv(make_transform(**{k: self.ego_pose[sd["ego_pose_token"]][k]
                                                       for k in ("rotation", "translation")}))
        lidar_pos = np.asarray(cs["translation"], dtype=np.float64)
        dz = (lidar_pos[2] - self.kitti_lidar_height) if self.align_height else 0.0
        # KITTI-like frame: vehicle axes, origin at the LiDAR, z shifted by dz
        T_frame_ego = np.eye(4)
        T_frame_ego[:3, 3] = -lidar_pos + np.array([0.0, 0.0, dz])
        T_frame_global = T_frame_ego @ T_ego_global

        cam = self.keyframe[(token, self.camera)]
        cam_cs = self.calibrated[cam["calibrated_sensor_token"]]
        T_global_camego = make_transform(**{k: self.ego_pose[cam["ego_pose_token"]][k]
                                            for k in ("rotation", "translation")})
        T_cam_frame = (np.linalg.inv(make_transform(cam_cs["rotation"], cam_cs["translation"]))
                       @ np.linalg.inv(T_global_camego) @ np.linalg.inv(T_frame_global))
        K = np.asarray(cam_cs["camera_intrinsic"], dtype=np.float64)
        scale = KITTI_FOCAL / K[0, 0]
        K_v = K.copy()
        K_v[:2] *= scale                                  # the camera resized to KITTI's focal length
        shape = (int(round(cam["height"] * scale)), int(round(cam["width"] * scale)))
        calib = Calibration(np.c_[K_v, np.zeros(3)], np.eye(3), T_cam_frame[:3])
        self._cache[token] = {"T_frame_global": T_frame_global, "T_frame_ego": T_frame_ego, "calib": calib,
                              "image_shape": shape, "scale": scale, "camera_file": cam["filename"], "dz": dz}
        return self._cache[token]

    def get_calib(self, token: str) -> Calibration:
        return self._frame(token)["calib"]

    def get_image_shape(self, token: str) -> tuple:
        return self._frame(token)["image_shape"]

    def get_points(self, token: str) -> np.ndarray:
        """``(N, 4)`` float32 cloud (x, y, z, intensity 0-1) in the KITTI-like frame."""
        f = self._frame(token)
        sd = self._lidar(token)
        clouds = []
        for _ in range(self.sweeps):
            raw = np.fromfile(self.root / sd["filename"], dtype=np.float32).reshape(-1, 5)
            T = f["T_frame_global"] @ make_transform(**{k: self.ego_pose[sd["ego_pose_token"]][k]
                                                        for k in ("rotation", "translation")}) \
                @ make_transform(**{k: self.calibrated[sd["calibrated_sensor_token"]][k]
                                    for k in ("rotation", "translation")})
            xyz = raw[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]
            clouds.append(np.c_[xyz, raw[:, 3:4] / 255.0])
            if not sd["prev"]:
                break
            sd = self.sample_data[sd["prev"]]
        points = np.concatenate(clouds).astype(np.float32)
        if self.fov_only:
            _, _, mask = f["calib"].project_lidar_to_image(points[:, :3], f["image_shape"])
            points = points[mask]
        return points

    def _load_image(self, token: str):
        import cv2
        import torch

        f = self._frame(token)
        bgr = cv2.imread(str(self.root / f["camera_file"]))
        if bgr is None:
            raise FileNotFoundError(f"could not read {self.root / f['camera_file']}")
        h, w = f["image_shape"]
        rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

    # ------------------------------------------------------------------ #
    # labels
    # ------------------------------------------------------------------ #
    def _labelled(self, token: str):
        """Annotations of the KITTI classes that appear in the camera image, with their
        boxes in the KITTI-like frame, 2D boxes, truncation and occlusion."""
        f = self._frame(token)
        calib, (h, w) = f["calib"], f["image_shape"]
        rows = []
        for a in self.annotations.get(token, []):
            cls = kitti_class(a["category"], a["attributes"])
            if cls is None or cls not in self.class_to_idx:
                continue
            center = f["T_frame_global"] @ np.r_[a["translation"], 1.0]
            R = f["T_frame_global"][:3, :3] @ quaternion_to_matrix(a["rotation"])
            width, length, height = a["size"]
            box = np.r_[center[:3], length, width, height, np.arctan2(R[1, 0], R[0, 0])]
            uv, depth = calib.velo_to_image(box_corners(box)[0])
            if np.any(depth <= 0.1):
                continue                                 # (partly) behind the camera
            x1, y1 = uv.min(axis=0)
            x2, y2 = uv.max(axis=0)
            cx1, cy1, cx2, cy2 = max(x1, 0.0), max(y1, 0.0), min(x2, w - 1.0), min(y2, h - 1.0)
            if cx2 <= cx1 or cy2 <= cy1:
                continue                                 # outside the image: not labelled, as in KITTI
            truncation = 1.0 - (cx2 - cx1) * (cy2 - cy1) / max((x2 - x1) * (y2 - y1), 1e-9)
            occlusion = VISIBILITY_TO_OCCLUSION.get(a["visibility_token"], 3) if a["num_lidar_pts"] > 0 else 3
            rows.append({"name": cls, "box": box, "bbox": np.array([cx1, cy1, cx2, cy2]),
                         "truncated": float(truncation), "occluded": int(occlusion),
                         "num_points": int(a["num_lidar_pts"]) + int(a.get("num_radar_pts", 0))})
        return rows

    def get_annotation(self, token: str) -> Dict:
        """Ground truth in the form the KITTI evaluator reads (no camera-frame boxes: the
        metric intersects the LiDAR-frame boxes), plus each object's LiDAR + radar point
        count, which the nuScenes metrics use (perceptnet/evaluation/nuscenes_metrics.py)."""
        rows = self._labelled(token)
        return {
            "frame_id": token,
            "name": np.array([r["name"] for r in rows], dtype=object),
            "truncated": np.array([r["truncated"] for r in rows], dtype=np.float64),
            "occluded": np.array([r["occluded"] for r in rows], dtype=np.int64),
            "alpha": np.zeros(len(rows)),
            "bbox": np.stack([r["bbox"] for r in rows]) if rows else np.zeros((0, 4)),
            "boxes_lidar": np.stack([r["box"] for r in rows]) if rows else np.zeros((0, 7)),
            "num_points": np.array([r["num_points"] for r in rows], dtype=np.int64),
            "image_shape": self.get_image_shape(token),
        }

    def __getitem__(self, idx: int) -> Dict:
        import torch

        token = self.frame_ids[idx]
        rows = self._labelled(token)
        boxes = np.stack([r["box"] for r in rows]) if rows else np.zeros((0, 7))
        return {
            "frame_id": token,
            "image": self._load_image(token) if self.load_image else None,
            "image_shape": self.get_image_shape(token),
            "points": torch.from_numpy(self.get_points(token)),
            "boxes_3d": torch.from_numpy(boxes.astype(np.float32)),
            "labels": torch.as_tensor([self.class_to_idx[r["name"]] for r in rows], dtype=torch.long),
            "calib": self.get_calib(token),
        }
