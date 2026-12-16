"""PerceptNet ROS 2 (Humble) perception node.

Subscribes to a camera image + LiDAR point cloud, runs the detector (LiDAR-only or
ROI fusion) and the AB3DMOT tracker, and publishes:

    /perception/tracked_objects  perceptnet_msgs/TrackedObjectArray  tracks with velocity (m/s),
                              covariance, age and hits (needs the perceptnet_msgs package built)
    /perception/objects       vision_msgs/Detection3DArray   tracked boxes (LiDAR frame)
    /perception/markers       visualization_msgs/MarkerArray boxes + track-id labels for RViz2
    /perception/camera_debug  sensor_msgs/Image              3D boxes projected on the image
    /diagnostics              diagnostic_msgs/DiagnosticArray input ages, latency, skipped scans,
                              working mode, GPU memory (perceptnet/ros2/health.py), once a second

Threading: the subscription callbacks only store messages (images and odometry poses in
time-indexed buffers, scans in a one-slot mailbox), so the middleware's queues never back
up; a worker thread processes the newest scan. A node slower than the sensor therefore
skips scans (it logs how many) instead of working through stale ones.

Time sync (ADR-005): each scan is fused with the image nearest its stamp if that is
within ``max_sync_skew_ms``, waiting up to ``sync_wait_ms`` for an image still on its way;
otherwise the scan runs without the camera, as in a camera dropout. Projection needs the
camera calibration, given as a KITTI ``calib`` file of either benchmark (``calib_file``
parameter).

Degrading (ADR-006): a scan without its camera image runs LiDAR-only; in ``fusion``, once no scan
has arrived for ``lidar_fallback_ms`` while images still do, the images drive detection through
the monocular fallback until scans return.

Tracking: one AB3DMOT tracker per class (ids unique across them). With ``odom_topic``
set (``nav_msgs/Odometry`` whose child frame is the LiDAR), tracks are ego-motion
compensated between scans, as in ``scripts/track.py`` (ADR-003); the KITTI player
publishes such odometry from OXTS when it replays a tracking sequence.

Requires a sourced ROS 2 Humble environment (rclpy + vision_msgs). Message decoding
lives in :mod:`perceptnet.ros2.conversions` (ROS-free, unit-tested). Run with
``ros2 launch perceptnet/ros2/launch/perceptnet.launch.py`` inside
``docker/Dockerfile.ros2``. See ADR-007.
"""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
import torch
import yaml
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point, Quaternion, Vector3
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Header
from vision_msgs.msg import (
    BoundingBox3D,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)
from visualization_msgs.msg import Marker, MarkerArray

from perceptnet.data.calibration import Calibration
from perceptnet.models.builder import build_perceptnet
from perceptnet.ros2.health import ChangeLog, HealthMonitor
from perceptnet.ros2.conversions import (EgoMotion, Mailbox, StampBuffer, format_pairing, format_stages,
                                         pose_to_matrix, uint8_payload, xyzi_to_pointcloud2_fields)
from perceptnet.ros2.pipeline import CLASS_NAMES, ScanProcessor, make_publisher, stamp_ns
from perceptnet.tracking.tracker import load_covariance_scale, load_tracking_profile
from perceptnet.utils import get_device, limit_cpu_threads

try:                                   # built from ros2_ws/src/perceptnet_msgs (docker/Dockerfile.ros2)
    from perceptnet_msgs.msg import TrackedObject, TrackedObjectArray
except ImportError:                    # not built: the node publishes the other topics only
    TrackedObject = TrackedObjectArray = None

REPO = Path(__file__).resolve().parents[2]
COLORS = [(0.0, 1.0, 0.0), (1.0, 0.5, 0.0), (0.0, 0.6, 1.0)]


def _resolve(path: str) -> str:
    """Config/checkpoint paths may be given relative to the repository root."""
    p = Path(path)
    return str(p if p.is_absolute() or p.exists() else REPO / p)


class PerceptNetNode(Node):
    def __init__(self):
        super().__init__("perceptnet_node")
        # --- parameters (configs/ros2.yaml) ---
        defaults = {
            "confidence_threshold": 0.1, "track_iou_threshold": 0.1, "max_track_age": 3,
            "tracker_backend": "",                          # reference / batched (same tracks); "" = default
            "tracking_profile": "tuned",                    # per-class settings (configs/tracking.yaml); "" = the
            "tracking_config": "configs/tracking.yaml",     # spec's, with track_iou_threshold / max_track_age
            "publish_thresholds": True,                     # publish tracks by the profile's publish map
            "modality": "fusion", "use_tensorrt": False,
            "lidar_config": "configs/kitti_pointpillars.yaml", "fusion_config": "configs/fusion.yaml",
            "lidar_checkpoint": "", "fusion_checkpoint": "", "camera_weights": "", "calib_file": "",
            "camera_topic": "/sensor/camera/image_raw", "lidar_topic": "/sensor/lidar/points",
            "objects_topic": "/perception/objects", "markers_topic": "/perception/markers",
            "tracked_objects_topic": "/perception/tracked_objects",
            "camera_debug_topic": "/perception/camera_debug", "publish_debug_image": True,
            "debug_image_every_n": 1,                      # draw the debug image on every n-th scan
            "odom_topic": "",
            "lidar_engine": "", "camera_engine": "",       # TensorRT engines (scripts/benchmark.py builds them)
            "max_sync_skew_ms": 50.0, "sync_wait_ms": 20.0,  # image <-> scan pairing (ADR-005)
            "latency_budget_ms": 100.0,                     # /diagnostics: per-scan time it must stay within
            "camera_fallback": True, "lidar_fallback_ms": 300.0,  # fusion: images drive detection without scans
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)
        P = lambda k: self.get_parameter(k).value  # noqa: E731

        self.modality = P("modality")
        if self.modality not in ("fusion", "lidar_only", "camera_only"):
            raise ValueError(f"modality must be 'fusion', 'lidar_only' or 'camera_only'; got {self.modality!r}")
        self.conf = float(P("confidence_threshold"))
        self.device = get_device()
        # one BLAS thread, PyTorch on the rest: two full-size pools starve each other (plan P1)
        threads = limit_cpu_threads()

        # --- model + tracker ---
        lcfg = yaml.safe_load(Path(_resolve(P("lidar_config"))).read_text())
        fcfg = yaml.safe_load(Path(_resolve(P("fusion_config"))).read_text())
        lidar_ckpt = _resolve(P("lidar_checkpoint")) if P("lidar_checkpoint") else None
        fusion_ckpt = _resolve(P("fusion_checkpoint")) if P("fusion_checkpoint") else None
        use_fusion = self.modality == "fusion" and fusion_ckpt is not None
        self.camera_only = self.modality == "camera_only"
        if self.modality == "fusion" and fusion_ckpt is None:
            self.get_logger().warn("modality=fusion but no fusion_checkpoint: running LiDAR-only")
        if lidar_ckpt is None and not self.camera_only:
            self.get_logger().warn("no lidar_checkpoint: untrained detector (pipeline test only)")
        need_camera = use_fusion or self.camera_only
        self.model = build_perceptnet(lcfg, fcfg if need_camera else None, lidar_ckpt,
                                      fusion_ckpt if use_fusion else None, use_camera=need_camera,
                                      camera_weights=P("camera_weights") or None, device=self.device)
        self.use_fusion = use_fusion
        if P("use_tensorrt"):
            self._use_tensorrt(P("lidar_engine"), P("camera_engine"))
        self.calib = Calibration.from_file(_resolve(P("calib_file"))) if P("calib_file") else None
        if self.calib is None and (need_camera or P("publish_debug_image")):
            self.get_logger().warn("no calib_file: camera fusion, camera_only and the debug image are disabled")
        self.ego = EgoMotion() if P("odom_topic") else None
        self.max_skew_ms = float(P("max_sync_skew_ms"))
        self.images = StampBuffer(maxlen=10, max_skew_ns=int(self.max_skew_ms * 1e6))
        self.sync_wait_s = float(P("sync_wait_ms")) / 1000.0
        self.publish_debug = bool(P("publish_debug_image"))
        self.debug_every_n = max(1, int(P("debug_image_every_n")))
        profile = str(P("tracking_profile"))
        tracker_configs = (load_tracking_profile(_resolve(P("tracking_config")), profile, CLASS_NAMES)
                           if profile else None)
        publisher = (make_publisher(_resolve(P("tracking_config")), profile, tracker_configs)
                     if profile and P("publish_thresholds") else None)
        # decoding, pairing, detection, tracking and drawing (ROS-free, perceptnet/ros2/pipeline.py)
        self.processor = ScanProcessor(self.model, self.calib, self.modality, conf=self.conf,
                                       track_iou_threshold=float(P("track_iou_threshold")),
                                       max_track_age=int(P("max_track_age")), images=self.images, ego=self.ego,
                                       tracker_backend=str(P("tracker_backend")) or None,
                                       sync_wait_s=self.sync_wait_s, draw_debug=self.publish_debug,
                                       device=self.device, tracker_configs=tracker_configs, publisher=publisher,
                                       covariance_scale=(load_covariance_scale(_resolve(P("tracking_config")),
                                                                               profile, CLASS_NAMES)
                                                         if profile else None))
        self._frame_ms = []                            # per-scan processing time (scan in -> objects out)
        self._stage_ms = []                            # per scan: input, model, tracking + objects, debug image
        self._skew_ms = []                             # per scan: nearest image's stamp - scan stamp (nan: none)

        # --- pub / sub ---
        # The callbacks only store messages; the worker thread processes the newest scan
        # (camera_only: the newest image) from the mailbox.
        self.mailbox = Mailbox()
        self.create_subscription(Image, P("camera_topic"), self._on_image, 5)
        self.create_subscription(PointCloud2, P("lidar_topic"), self._on_points, 5)
        if self.ego is not None:
            self.create_subscription(Odometry, P("odom_topic"), self._on_odom, 20)
        self.pub_objects = self.create_publisher(Detection3DArray, P("objects_topic"), 10)
        self.pub_tracked = None
        if TrackedObjectArray is not None:
            self.pub_tracked = self.create_publisher(TrackedObjectArray, P("tracked_objects_topic"), 10)
        else:
            self.get_logger().warn("perceptnet_msgs is not built: no tracked objects with velocity "
                                   f"on {P('tracked_objects_topic')} (see docker/Dockerfile.ros2)")
        self.pub_markers = self.create_publisher(MarkerArray, P("markers_topic"), 10)
        self.pub_debug = self.create_publisher(Image, P("camera_debug_topic"), 5)
        mode = "camera_only" if self.camera_only else ("fusion" if use_fusion else "lidar_only")
        # health: input ages, latency, skipped scans, working mode (perceptnet/ros2/health.py)
        self.camera_fallback = bool(P("camera_fallback")) and use_fusion and self.calib is not None
        self.health = HealthMonitor(mode, odometry=self.ego is not None, budget_ms=float(P("latency_budget_ms")),
                                    camera_fallback=self.camera_fallback,
                                    lidar_fallback_s=float(P("lidar_fallback_ms")) / 1000.0)
        self._changes = ChangeLog(hold=2)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(1.0, self._publish_diagnostics)
        self._warm = threading.Event()
        self._worker = threading.Thread(target=self._work, name="perceptnet_worker")
        self._worker.start()
        self._warm.wait()                              # the worker warms the model up on its own thread
        self.get_logger().info(
            f"perceptnet_node up: modality={mode} device={self.device} "
            f"lidar={lidar_ckpt} fusion={fusion_ckpt if use_fusion else None} "
            f"ego-motion={'on' if self.ego else 'off'} cpu threads={threads}")

    def _warm_up(self) -> None:
        """Two predictions on a synthetic frame before the node reports ready, so CUDA context
        creation, moving the camera network to the GPU, lazy kernel loading and TensorRT
        execution contexts happen now instead of stalling the first real scans. The synthetic
        scan holds no objects, so the score threshold is lifted for it, and the second stage also
        runs on synthetic proposals (an end-to-end LiDAR engine keeps its own threshold): the
        camera, ROIAlign and the fusion head only run when there are proposals."""
        image = torch.zeros(3, 375, 1242)
        # the fusion path gets what the scan pipeline passes on CUDA: the decoded bytes, pinned
        frame = torch.zeros((375, 1242, 3), dtype=torch.uint8).pin_memory() if self.device.type == "cuda" else image
        pts = torch.zeros((2000, 4), device=self.device)
        pts[:, 0] = torch.linspace(5.0, 60.0, 2000, device=self.device)        # inside the BEV range
        pts[:, 1] = torch.linspace(-10.0, 10.0, 2000, device=self.device)
        pts[:, 2] = -1.0
        threshold = self.model.score_threshold
        try:
            self.model.score_threshold = 0.0
            for _ in range(2):
                if self.camera_only:
                    if self.calib is not None:
                        self.model.predict(None, image, self.calib, modality="camera_only")
                elif self.use_fusion and self.calib is not None:
                    self.model.predict(pts, frame, self.calib, modality="fusion", image_shape=(375, 1242))
                    # and the second stage, which an end-to-end engine never reaches on an empty scan
                    self.model.warm_up_second_stage(frame, self.calib, (375, 1242))
                else:
                    self.model.predict(pts, modality="lidar_only")
            if not self.camera_only:
                # the per-scan code around the model too (decoding, the camera-view crop on the GPU,
                # the copy back), through a throw-away processor so no track survives the warm-up
                fields, step, data = xyzi_to_pointcloud2_fields(pts.cpu().numpy())
                scan = SimpleNamespace(fields=fields, point_step=step, data=data, is_bigendian=False,
                                       header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)))
                proc = ScanProcessor(self.model, self.calib, self.modality, conf=0.0, draw_debug=False,
                                     device=self.device)
                proc.image_shape = (375, 1242)
                for _ in range(2):
                    proc.process_scan(scan)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        except Exception as exc:                                                # never block startup
            self.get_logger().warn(f"warm-up failed ({exc.__class__.__name__}: {exc}); the first scan will be slow")
        finally:
            self.model.score_threshold = threshold

    def _use_tensorrt(self, lidar_engine: str, camera_engine: str) -> None:
        """Serve the LiDAR stage and the camera backbone + neck from TensorRT engines (CUDA +
        TensorRT only); anything missing stays in PyTorch, with a warning. An end-to-end LiDAR
        engine (scripts/build_engines.py) runs the whole stage, points to detections; a dense one
        the backbone and head."""
        from perceptnet.optimization.build_trt import tensorrt_available

        if not (torch.cuda.is_available() and tensorrt_available()):
            self.get_logger().warn("use_tensorrt=true but CUDA/TensorRT is unavailable: running PyTorch")
            return
        from perceptnet.optimization.trt_runtime import attach_lidar_engine

        if lidar_engine and Path(_resolve(lidar_engine)).exists():
            kind = attach_lidar_engine(self.model, _resolve(lidar_engine))
            what = "points to detections" if kind == "e2e" else "backbone + head"
            self.get_logger().info(f"LiDAR {what}: TensorRT {lidar_engine}")
        else:
            self.get_logger().warn(f"lidar_engine {lidar_engine!r} not found: LiDAR network in PyTorch")
        if self.model.camera is not None:
            if camera_engine and Path(_resolve(camera_engine)).exists():
                self.model.camera.use_tensorrt(_resolve(camera_engine))
                self.get_logger().info(f"camera backbone + neck: TensorRT {camera_engine}")
            else:
                self.get_logger().warn(f"camera_engine {camera_engine!r} not found: camera in PyTorch")

    # ------------------------------------------------------------------ #
    # Subscription callbacks (the executor's thread): store the message and return
    def _on_image(self, msg: Image):
        self.health.message("camera")
        self.processor.image_shape = (msg.height, msg.width)  # the scans' camera-FOV crop needs it
        if self.camera_only or (self.camera_fallback and self.health.lidar_stale()):
            self.mailbox.put(msg)                              # images drive the pipeline (camera_only / fallback)
        else:
            self.images.add(stamp_ns(msg.header.stamp), msg)   # decoded only if a scan pairs with it

    def _on_odom(self, msg: Odometry):
        self.health.message("odometry")
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.ego.add(stamp_ns(msg.header.stamp), pose_to_matrix((p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))

    def _on_points(self, msg: PointCloud2):
        self.health.message("lidar")
        if not self.camera_only:
            self.mailbox.put(msg)

    # ------------------------------------------------------------------ #
    # Worker thread: the newest message in the mailbox, one at a time
    def _work(self) -> None:
        self._warm_up()                                        # CUDA keeps per-thread state: warm this one
        self._warm.set()
        while True:
            msg = self.mailbox.get()
            if msg is None:                                    # stop() closed the mailbox
                return
            try:
                self._process_image(msg) if isinstance(msg, Image) else self._process_scan(msg)
            except Exception:
                if not rclpy.ok():                             # shut down mid-scan: publishing fails
                    return
                traceback.print_exc()                          # one bad message must not stop the node

    def stop(self) -> None:
        """Stop the worker once the message it is processing is done (at shutdown)."""
        self.mailbox.close()
        self._worker.join()

    def _process_image(self, msg: Image):
        t0 = time.perf_counter()
        self.processor.draw_debug = self.publish_debug and self.pub_debug.get_subscription_count() > 0
        result = self.processor.process_image(msg)
        if result is not None:
            self._publish_result(result, msg.header)
            self.health.scan((time.perf_counter() - t0) * 1000, self.mailbox.skipped, None, len(result.tracks),
                             self.processor.tracking_resets)

    def _process_scan(self, msg: PointCloud2):
        t0 = time.perf_counter()
        # the debug image costs a copy, the drawing and a 1.4 MB message: only for a viewer
        self.processor.draw_debug = (self.publish_debug and self.pub_debug.get_subscription_count() > 0
                                     and len(self._frame_ms) % self.debug_every_n == 0)
        result = self.processor.process_scan(msg)
        if result is None:                             # empty scan
            return
        self._publish_result(result, msg.header)
        ms = (time.perf_counter() - t0) * 1000
        self.get_logger().debug(f"{result.n_points} pts -> {len(result.tracks)} tracks in {ms:.0f} ms")
        self._frame_ms.append(ms)
        self._stage_ms.append(result.node_stages_ms())
        paired = None
        if self.use_fusion:
            paired = result.skew_ms is not None and bool(np.isfinite(result.skew_ms)) and \
                abs(result.skew_ms) <= self.max_skew_ms
        self.health.scan(ms, self.mailbox.skipped, paired, len(result.tracks), self.processor.tracking_resets)
        if result.skew_ms is not None:
            self._skew_ms.append(result.skew_ms)
        if len(self._frame_ms) % 50 == 0:              # throughput on this host, scan in -> objects out
            recent = self._frame_ms[-50:]
            sync = f"; {format_pairing(self._skew_ms[-50:], self.max_skew_ms)}" if self._skew_ms else ""
            self.get_logger().info(f"{len(self._frame_ms)} scans processed ({self.mailbox.skipped} skipped while "
                                   f"busy); last 50: {np.mean(recent):.0f} ms/scan mean, "
                                   f"{np.percentile(recent, 99):.0f} ms p99 "
                                   f"({format_stages(np.mean(self._stage_ms[-50:], axis=0))}){sync}")

    def _publish_result(self, result, header) -> None:
        """Objects and markers, then the debug image; their time goes into the result's stages."""
        t = time.perf_counter()
        self._publish(result.tracks, header)
        if self.pub_tracked is not None:
            self.pub_tracked.publish(self._tracked_objects(result, header))
        result.stages_ms["publish"] = 1000 * (time.perf_counter() - t)
        if result.debug_bgr is not None:
            t = time.perf_counter()
            self._publish_debug_image(result.debug_bgr, header, result.image_frame)
            result.stages_ms["debug"] = result.stages_ms.get("debug", 0.0) + 1000 * (time.perf_counter() - t)

    def _publish_diagnostics(self) -> None:
        """/diagnostics once a second; a status that changes level and holds it for 2 s is also logged."""
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            self.health.gpu(total - free, total)
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        statuses = self.health.statuses()
        for st in statuses:
            arr.status.append(DiagnosticStatus(level=bytes([st.level]), name=st.name, message=st.message,
                                               hardware_id="perceptnet",
                                               values=[KeyValue(key=k, value=v) for k, v in st.values.items()]))
        self.pub_diag.publish(arr)
        for st in self._changes.changes(statuses):
            # one call per severity: rclpy refuses a call site that logs at more than one
            text = f"{st.name}: {st.message}"
            if st.level >= 2:
                self.get_logger().error(text)
            elif st.level == 1:
                self.get_logger().warn(text)
            else:
                self.get_logger().info(text)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _tracked_objects(result, header):
        """The scan's tracks as a perceptnet_msgs/TrackedObjectArray (fields from track_to_dict)."""
        arr = TrackedObjectArray(header=header, ego_motion_compensated=bool(result.ego_compensated),
                                 scan_period=float(result.period_s))
        for d in result.tracks:
            o = TrackedObject(id=int(d["id"]), score=float(d["score"]), age=int(d["age"]), hits=int(d["hits"]),
                              scans_since_detection=int(d["time_since_update"]), speed=float(d["speed_mps"]))
            o.class_id = CLASS_NAMES[d["label"]] if d["label"] < len(CLASS_NAMES) else str(d["label"])
            o.pose.position = Point(x=d["center"][0], y=d["center"][1], z=d["center"][2])
            o.pose.orientation = Quaternion(**d["orientation"])
            o.size = Vector3(x=d["size"][0], y=d["size"][1], z=d["size"][2])
            vx, vy, vz = d["velocity_mps"]
            o.velocity = Vector3(x=vx, y=vy, z=vz)
            if d["covariance"] is not None:
                o.covariance = [float(c) for c in d["covariance"]]
            arr.objects.append(o)
        return arr

    def _publish(self, track_dicts, header):
        det_array = Detection3DArray(header=header)
        markers = self.pub_markers.get_subscription_count() > 0       # RViz boxes only for a viewer
        marker_array = MarkerArray()
        clear = Marker(header=header, ns="perceptnet", action=Marker.DELETEALL)
        marker_array.markers.append(clear)
        for d in track_dicts:
            det = Detection3D(header=header)
            det.id = str(d["id"])
            det.bbox = BoundingBox3D()
            det.bbox.center.position = Point(x=d["center"][0], y=d["center"][1], z=d["center"][2])
            det.bbox.center.orientation = Quaternion(**d["orientation"])
            det.bbox.size = Vector3(x=d["size"][0], y=d["size"][1], z=d["size"][2])
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = CLASS_NAMES[d["label"]] if d["label"] < len(CLASS_NAMES) else str(d["label"])
            hyp.hypothesis.score = d["score"]
            det.results.append(hyp)
            det_array.detections.append(det)
            if not markers:
                continue

            r, g, b = COLORS[d["label"] % len(COLORS)]
            box = Marker(header=header, ns="perceptnet", id=2 * d["id"], type=Marker.CUBE, action=Marker.ADD)
            box.pose.position = det.bbox.center.position
            box.pose.orientation = det.bbox.center.orientation
            box.scale = det.bbox.size
            box.color.r, box.color.g, box.color.b, box.color.a = r, g, b, 0.4
            text = Marker(header=header, ns="perceptnet", id=2 * d["id"] + 1, type=Marker.TEXT_VIEW_FACING,
                          action=Marker.ADD)
            text.pose.position = Point(x=d["center"][0], y=d["center"][1], z=d["center"][2] + d["size"][2])
            text.scale.z = 0.8
            text.color.r = text.color.g = text.color.b = text.color.a = 1.0
            text.text = f"{hyp.hypothesis.class_id} #{d['id']} {d['speed_mps']:.1f} m/s"
            marker_array.markers += [box, text]

        self.pub_objects.publish(det_array)
        if markers:
            self.pub_markers.publish(marker_array)

    def _publish_debug_image(self, bgr, header, image_frame=None):
        msg = Image(header=Header(stamp=header.stamp, frame_id=image_frame or "camera"))
        msg.height, msg.width = bgr.shape[:2]
        msg.encoding, msg.step = "bgr8", bgr.shape[1] * 3
        msg.data = uint8_payload(bgr)
        self.pub_debug.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PerceptNetNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl-C / SIGINT (Humble raises the latter)
        pass
    finally:
        node.stop()                            # the scan being processed finishes first
        if node._frame_ms:                     # printed directly: the ROS logger may be shut down already
            ms = np.array(node._frame_ms)
            print(f"perceptnet_node: {len(ms)} scans processed ({node.mailbox.skipped} skipped while busy), "
                  f"{ms.mean():.0f} ms/scan mean, {np.median(ms):.0f} median, {np.percentile(ms, 99):.0f} p99; "
                  f"stage medians: {format_stages(np.median(node._stage_ms, axis=0))}", flush=True)
        if node._skew_ms:
            print(f"perceptnet_node: {format_pairing(node._skew_ms, node.max_skew_ms)}", flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
