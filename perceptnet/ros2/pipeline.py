"""What perceptnet_node does with each scan, without ROS: decode, pair, crop, detect, track, draw.

The node (:mod:`perceptnet.ros2.perceptnet_node`) receives messages and publishes results;
everything in between is :class:`ScanProcessor`, so the same code can be timed and tested
offline (``scripts/benchmark.py --node``, ``tests/test_ros_pipeline.py``). Messages are
duck-typed: anything with a ROS message's attributes works.

* scan: ``fields``, ``point_step``, ``data``, ``is_bigendian``, ``header.stamp.sec`` / ``.nanosec``;
* image: ``encoding``, ``height``, ``width``, ``step``, ``data``, ``header.frame_id``.

Each processed message reports the host time of its stages (:data:`STAGES`), and, with
:mod:`perceptnet.profiling` on, the model's own stages (host and GPU).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from perceptnet import profiling
from perceptnet.data.calibration import fov_mask_torch
from perceptnet.ros2.conversions import (EgoMotion, ScanClock, StampBuffer, image_msg_to_rgb,
                                         pointcloud2_to_xyzi, rgb_to_tensor, tracks_to_dicts)
from perceptnet.tracking.tracker import Tracker

CLASS_NAMES = ("Car", "Pedestrian", "Cyclist")
# host stages of one scan, in order; the node's four log stages group them (NODE_GROUPS)
STAGES = ("decode", "pair", "image_decode", "fov_crop", "upload", "model", "d2h", "tracking", "objects", "debug")
NODE_GROUPS = {"input": ("decode", "pair", "image_decode", "fov_crop", "upload"), "model": ("model",),
               "tracking + objects": ("d2h", "tracking", "objects", "publish"), "debug image": ("debug",)}


def make_publisher(tracking_config, profile: str, tracker_configs: Optional[dict] = None):
    """The node's :class:`~perceptnet.tracking.publish.TrackPublisher` for a ``configs/tracking.yaml``
    profile, or None when the profile has no ``publish`` thresholds."""
    from perceptnet.tracking.publish import TrackPublisher
    from perceptnet.tracking.tracker import load_publish_rule, load_publish_thresholds

    thresholds = load_publish_thresholds(tracking_config, profile, CLASS_NAMES)
    if not thresholds:
        return None
    camera_off = load_publish_thresholds(tracking_config, profile, CLASS_NAMES, key="publish_camera_off")
    longest = max((c.max_age + c.coast_frames for c in (tracker_configs or {}).values()), default=3)
    return TrackPublisher({CLASS_NAMES.index(c): v for c, v in thresholds.items()}, forget_after=longest + 1,
                          rule=load_publish_rule(tracking_config, profile),
                          camera_off={CLASS_NAMES.index(c): v for c, v in camera_off.items()})


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


@dataclass
class ScanResult:
    """One processed message: the tracks to publish and how long each stage took."""

    tracks: List[dict]
    n_points: int                               # points given to the detector; with the end-to-end engine
                                                # cropping on the GPU, the scan's (the crop happens inside)
    stages_ms: Dict[str, float]
    skew_ms: Optional[float] = None             # paired image stamp - scan stamp (nan: no image buffered)
    image_frame: Optional[str] = None
    debug_bgr: Optional[np.ndarray] = None      # annotated camera image, when drawing is on
    model_ms: Dict[str, float] = field(default_factory=dict)       # profiling: model stages, host
    model_gpu_ms: Dict[str, float] = field(default_factory=dict)   # profiling: model stages, GPU
    period_s: float = 0.1                       # time between processed scans (velocities are per scan)
    ego_compensated: bool = False               # odometry seen: velocities are over the ground

    def node_stages_ms(self) -> tuple:
        """The node's four log stages (input, model, tracking + objects, debug image)."""
        return tuple(sum(self.stages_ms.get(s, 0.0) for s in group) for group in NODE_GROUPS.values())


class ScanProcessor:
    """Detection and tracking for a stream of scans (or images, in ``camera_only``).

    Args:
        model: :class:`~perceptnet.models.perceptnet.PerceptNet`.
        calib: :class:`~perceptnet.data.calibration.Calibration`, or None (no camera fusion,
            no camera-view crop, no debug image).
        modality: ``fusion``, ``lidar_only`` or ``camera_only``.
        conf: score a detection needs to reach the tracker (0.1, as ``scripts/track.py`` scores tracking).
        images: :class:`StampBuffer` of camera image messages (the node fills it), or None.
        ego: :class:`EgoMotion` fed with odometry, or None (no ego-motion compensation).
        sync_wait_s: how long a scan waits for its image or pose when it arrives first.
        draw_debug: draw the tracks into the paired camera image.
        tracker_backend: the trackers' implementation (``reference`` or ``batched``, the same
            tracks; None: the default).
        tracker_configs: per class name a :class:`~perceptnet.tracking.tracker.TrackerConfig`
            (a ``configs/tracking.yaml`` profile, :func:`load_tracking_profile`); None: the spec's
            tracker with ``track_iou_threshold`` and ``max_track_age`` for every class.
        publisher: a :class:`~perceptnet.tracking.publish.TrackPublisher`: only tracks whose mean
            score so far reaches their class's threshold are returned (None: every reported track).
        max_gap_s: a scan stamped earlier than the last one (a replay looping back) or more than
            this after it restarts tracking (:meth:`reset_tracking`), counted in ``tracking_resets``.
        covariance_scale: per class name ``(position, velocity)`` factors for the published
            covariance (:func:`~perceptnet.tracking.tracker.load_covariance_scale`); None: unscaled.

    Each class's tracker takes what the model's tracker input says
    (:meth:`PerceptNet.tracker_detections`): the detections, or the fusion head's plain
    re-scoring of the same frame.
    """

    def __init__(self, model, calib=None, modality: str = "fusion", conf: float = 0.1,
                 track_iou_threshold: float = 0.1, max_track_age: int = 3,
                 images: Optional[StampBuffer] = None, ego: Optional[EgoMotion] = None,
                 sync_wait_s: float = 0.02, draw_debug: bool = True, device=None, tracker_backend=None,
                 tracker_configs: Optional[dict] = None, publisher=None, max_gap_s: float = 1.0,
                 covariance_scale: Optional[dict] = None):
        self.model, self.calib, self.conf = model, calib, float(conf)
        self.publisher = publisher
        self.clock = ScanClock(max_gap_s=max_gap_s)
        self.max_gap_ns = int(max_gap_s * 1e9)
        self.tracking_resets = 0
        self.cov_scales = ({CLASS_NAMES.index(c): v for c, v in covariance_scale.items()}
                           if covariance_scale else None)
        self.use_fusion = modality == "fusion" and model.fusion is not None
        self.camera_only = modality == "camera_only"
        self.images, self.ego, self.sync_wait_s = images, ego, float(sync_wait_s)
        self.draw_debug = bool(draw_debug)
        self.device = torch.device(device) if device is not None else model.device
        self.gpu_fov_crop = True                 # on CUDA: crop to the camera's view on the GPU (plan P2)
        self._ids = itertools.count()            # shared by the per-class trackers, and kept across resets
        self._tracker_args = (tracker_configs, float(track_iou_threshold), int(max_track_age), tracker_backend or None)
        self.trackers = self._new_trackers()
        self.image_shape = None                  # (height, width) of the camera images seen
        self._pinned_image = None                # on CUDA: the image's bytes, staged for the copy
        self._pinned_points = None               # on CUDA: the scan's points, staged for the copy

    def _new_trackers(self) -> list:
        configs, iou, max_age, backend = self._tracker_args
        if configs is not None:
            return [Tracker(config=configs[c], id_source=self._ids, backend=backend) for c in CLASS_NAMES]
        return [Tracker(iou_threshold=iou, max_age=max_age, id_source=self._ids, backend=backend)
                for _ in CLASS_NAMES]

    def reset_tracking(self, stamp_ns: Optional[int] = None) -> None:
        """Start tracking afresh: new trackers (ids keep counting up, so none is reused), the
        publisher's per-track means and the scan clock forgotten, and no ego-motion step across
        the jump. Buffered odometry and images stamped more than a second after ``stamp_ns`` (what
        arrived before time jumped back) are dropped."""
        self.trackers = self._new_trackers()
        if self.publisher is not None and hasattr(self.publisher, "reset"):
            self.publisher.reset()
        self.clock.reset()
        if self.ego is not None:
            self.ego.prev = None
            if stamp_ns is not None:
                self.ego.poses.drop_after(stamp_ns + self.ego.poses.live_ns)
        if self.images is not None and stamp_ns is not None:
            self.images.drop_after(stamp_ns + self.images.live_ns)
        self.tracking_resets += 1

    # ------------------------------------------------------------------ #
    def process_scan(self, msg) -> Optional[ScanResult]:
        """Detect and track in one PointCloud2-like scan; None for an empty scan."""
        st = {}
        with profiling.frame() as rec:
            t = time.perf_counter()
            pts = pointcloud2_to_xyzi(msg.fields, msg.point_step, msg.data, msg.is_bigendian)
            t = _lap(st, "decode", t)
            if len(pts) == 0:
                return None
            stamp = stamp_ns(msg.header.stamp)
            rgb = image_frame = None
            skew = None
            if self.calib is not None and self.images is not None and (self.use_fusion or self.draw_debug):
                img, skew_ns = self.images.nearest(stamp, self.sync_wait_s)
                skew = np.nan if skew_ns is None else skew_ns / 1e6
                t = _lap(st, "pair", t)
                if img is not None:
                    rgb = image_msg_to_rgb(img.encoding, img.height, img.width, img.step, img.data)
                    image_frame = img.header.frame_id
                    self.image_shape = rgb.shape[:2]
                t = _lap(st, "image_decode", t)
            shape = rgb.shape[:2] if rgb is not None else self.image_shape
            crop = self.calib is not None and shape is not None
            keep = None
            if crop and self.gpu_fov_crop and self.device.type == "cuda":
                # restrict to the camera FOV, as in training (KITTI labels only cover it), on the GPU
                points = self._upload_points(pts)
                t = _lap(st, "upload", t)
                keep = fov_mask_torch(self.calib, points, shape)
                if getattr(self.model, "lidar_engine", None) is None:
                    points, keep = points[keep], None    # the PyTorch path indexes: a host synchronization
                    n_points = len(points)
                else:                                    # the engine compacts on the GPU: no synchronization
                    n_points = len(pts)
                t = _lap(st, "fov_crop", t)
            else:
                if crop:
                    _, _, mask = self.calib.project_lidar_to_image(pts[:, :3], shape)
                    pts = pts[mask]
                n_points = len(pts)
                t = _lap(st, "fov_crop", t)
                points = torch.from_numpy(pts).to(self.device)
                t = _lap(st, "upload", t)
            if self.use_fusion and rgb is not None:
                with profiling.stage("image_tensor"):
                    image = self._image_input(rgb)
                out = self.model.predict(points, image, self.calib, modality="fusion", image_shape=rgb.shape[:2],
                                         keep=keep)
            else:                                  # no image within the skew gate: as a camera dropout
                out = self.model.predict(points, modality="fusion" if self.use_fusion else "lidar_only", keep=keep)
            if self.device.type == "cuda":
                with profiling.stage("sync"):
                    torch.cuda.synchronize()       # GPU time counts as the model's, not the first copy's
            _lap(st, "model", t)
            tracks = self._track(out, stamp, st, camera=self.use_fusion and rgb is not None)
            debug = self._draw(rgb, tracks, st)
        result = ScanResult(tracks, n_points, st, skew, image_frame, debug, period_s=self.clock.period_s,
                            ego_compensated=self.ego is not None and self.ego.prev is not None)
        if rec is not None:
            result.model_ms, result.model_gpu_ms = rec.host_ms(), rec.gpu_ms()
        return result

    def _upload_points(self, pts: np.ndarray) -> torch.Tensor:
        """The scan's points on the GPU, copied from a pinned buffer reused every scan: the copy does
        not wait for the host, and reuse is safe since every scan ends with a device
        synchronization."""
        buf = self._pinned_points
        if buf is None or len(buf) < len(pts) or buf.shape[1] != pts.shape[1]:
            buf = self._pinned_points = torch.empty((max(len(pts), 1 << 17), pts.shape[1]),
                                                    dtype=torch.float32).pin_memory()
        staged = buf[: len(pts)]
        np.copyto(staged.numpy(), pts)
        return staged.to(self.device, non_blocking=True)

    def _image_input(self, rgb: np.ndarray):
        """The camera's input. On CUDA: the decoded bytes in a pinned buffer reused every scan (its
        copy to the GPU does not wait for the host, and the camera converts it there to the same
        values, :func:`perceptnet.models.camera_branch.network_input`). Reusing the buffer is safe:
        every scan ends with a device synchronization, so the previous copy is done. Otherwise
        the float tensor."""
        if self.device.type != "cuda":
            return rgb_to_tensor(rgb)
        if self._pinned_image is None or tuple(self._pinned_image.shape) != rgb.shape:
            self._pinned_image = torch.empty(rgb.shape, dtype=torch.uint8).pin_memory()
        np.copyto(self._pinned_image.numpy(), rgb)
        return self._pinned_image

    def process_image(self, msg) -> Optional[ScanResult]:
        """``camera_only``: detect (monocular fallback) and track in one image message."""
        if self.calib is None:
            return None
        st = {}
        t = time.perf_counter()
        rgb = image_msg_to_rgb(msg.encoding, msg.height, msg.width, msg.step, msg.data)
        t = _lap(st, "image_decode", t)
        out = self.model.predict(None, rgb_to_tensor(rgb), self.calib, modality="camera_only")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        _lap(st, "model", t)
        tracks = self._track(out, stamp_ns(msg.header.stamp), st)
        return ScanResult(tracks, 0, st, None, msg.header.frame_id, self._draw(rgb, tracks, st),
                          period_s=self.clock.period_s)

    # ------------------------------------------------------------------ #
    def _track(self, out: dict, stamp: int, st: dict, camera: bool = True) -> List[dict]:
        """``camera``: whether the detections used the camera image (the publisher's rule may differ)."""
        t = time.perf_counter()
        det = self.model.tracker_detections(out) if hasattr(self.model, "tracker_detections") else out
        # one device-to-host copy of boxes, scores and labels (labels are small integers: exact
        # as floats), filtered on the host
        packed = torch.cat([det["boxes"].detach().float(), det["scores"].detach().float()[:, None],
                            det["labels"].detach()[:, None].float()], 1).cpu().numpy()
        keep = packed[:, 7] >= self.conf
        boxes, scores, labels = packed[keep, :7], packed[keep, 7], packed[keep, 8].astype(np.int64)
        t = _lap(st, "d2h", t)
        last = self.clock.last_ns
        if last is not None and (stamp < last or stamp - last > self.max_gap_ns):
            self.reset_tracking(stamp)                      # a replay looped back, or the sensor paused
        self.clock.tick(stamp)
        ego_T = self.ego.step(stamp, self.sync_wait_s) if self.ego is not None else None
        tracks = []
        for k, tracker in enumerate(self.trackers):         # a car track never takes a pedestrian
            m = labels == k
            tracks += tracker.update(boxes[m], scores[m], labels[m], ego_transform=ego_T)
        if self.publisher is not None:
            tracks = self.publisher(tracks, camera=camera)
        t = _lap(st, "tracking", t)
        dicts = tracks_to_dicts(tracks, self.clock.period_s, self.cov_scales)
        _lap(st, "objects", t)
        return dicts

    def _draw(self, rgb, tracks: List[dict], st: dict):
        if not (self.draw_debug and rgb is not None and self.calib is not None):
            return None
        from perceptnet.visualization.image_viz import draw_projected_boxes_3d

        t = time.perf_counter()
        boxes = np.array([d["center"] + d["size"] + [_yaw(d["orientation"])] for d in tracks]).reshape(-1, 7)
        bgr = draw_projected_boxes_3d(rgb[..., ::-1].copy(), boxes, self.calib, labels=[d["label"] for d in tracks])
        _lap(st, "debug", t)
        return bgr


def _lap(stages: dict, name: str, t0: float) -> float:
    t1 = time.perf_counter()
    stages[name] = stages.get(name, 0.0) + 1000.0 * (t1 - t0)
    return t1


def _yaw(q: dict) -> float:
    return float(2.0 * np.arctan2(q["z"], q["w"]))
