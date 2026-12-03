"""PerceptNet ROS 2 (Humble) perception node.

Subscribes to a camera image + LiDAR point cloud, runs the detector (LiDAR-only or
ROI fusion) and the AB3DMOT tracker, and publishes:

    /perception/objects       vision_msgs/Detection3DArray   tracked boxes (LiDAR frame)
    /perception/markers       visualization_msgs/MarkerArray boxes + track-id labels for RViz2
    /perception/camera_debug  sensor_msgs/Image              3D boxes projected on the image

Time sync: each point cloud is fused with the most recent image (KITTI streams are
already synchronized; ADR-005 discusses buffering/interpolation for real sensors).
Projection needs the camera calibration, given as a KITTI ``calib`` file of either
benchmark (``calib_file`` parameter).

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

import itertools
import time
from pathlib import Path

import numpy as np
import rclpy
import torch
import yaml
from geometry_msgs.msg import Point, Quaternion, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from vision_msgs.msg import (
    BoundingBox3D,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)
from visualization_msgs.msg import Marker, MarkerArray

from perceptnet.data.calibration import Calibration
from perceptnet.models.builder import build_perceptnet
from perceptnet.ros2.conversions import (EgoMotion, image_msg_to_rgb, pointcloud2_to_xyzi, pose_to_matrix,
                                         rgb_to_tensor, tracks_to_dicts)
from perceptnet.tracking.tracker import Tracker
from perceptnet.utils import get_device

REPO = Path(__file__).resolve().parents[2]
CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"]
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
            "confidence_threshold": 0.5, "track_iou_threshold": 0.1, "max_track_age": 3,
            "modality": "fusion", "use_tensorrt": False,
            "lidar_config": "configs/kitti_pointpillars.yaml", "fusion_config": "configs/fusion.yaml",
            "lidar_checkpoint": "", "fusion_checkpoint": "", "camera_weights": "", "calib_file": "",
            "camera_topic": "/sensor/camera/image_raw", "lidar_topic": "/sensor/lidar/points",
            "objects_topic": "/perception/objects", "markers_topic": "/perception/markers",
            "camera_debug_topic": "/perception/camera_debug", "publish_debug_image": True,
            "odom_topic": "",
            "lidar_engine": "", "camera_engine": "",       # TensorRT engines (scripts/benchmark.py builds them)
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)
        P = lambda k: self.get_parameter(k).value  # noqa: E731

        self.modality = P("modality")
        if self.modality not in ("fusion", "lidar_only", "camera_only"):
            raise ValueError(f"modality must be 'fusion', 'lidar_only' or 'camera_only'; got {self.modality!r}")
        self.conf = float(P("confidence_threshold"))
        self.device = get_device()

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
        ids = itertools.count()
        self.trackers = [Tracker(iou_threshold=float(P("track_iou_threshold")), max_age=int(P("max_track_age")),
                                 id_source=ids) for _ in CLASS_NAMES]
        self.ego = EgoMotion() if P("odom_topic") else None
        self._latest_rgb = None
        self._latest_image_header = None
        self.publish_debug = bool(P("publish_debug_image"))

        # --- pub / sub ---
        self.create_subscription(Image, P("camera_topic"), self._on_image, 5)
        self.create_subscription(PointCloud2, P("lidar_topic"), self._on_points, 5)
        if self.ego is not None:
            self.create_subscription(Odometry, P("odom_topic"), self._on_odom, 20)
        self.pub_objects = self.create_publisher(Detection3DArray, P("objects_topic"), 10)
        self.pub_markers = self.create_publisher(MarkerArray, P("markers_topic"), 10)
        self.pub_debug = self.create_publisher(Image, P("camera_debug_topic"), 5)
        mode = "camera_only" if self.camera_only else ("fusion" if use_fusion else "lidar_only")
        self.get_logger().info(
            f"perceptnet_node up: modality={mode} device={self.device} "
            f"lidar={lidar_ckpt} fusion={fusion_ckpt if use_fusion else None} "
            f"ego-motion={'on' if self.ego else 'off'}")

    def _use_tensorrt(self, lidar_engine: str, camera_engine: str) -> None:
        """Serve the LiDAR backbone + head and the camera backbone + neck from TensorRT
        engines (CUDA + TensorRT only); anything missing stays in PyTorch, with a warning."""
        from perceptnet.optimization.build_trt import tensorrt_available

        if not (torch.cuda.is_available() and tensorrt_available()):
            self.get_logger().warn("use_tensorrt=true but CUDA/TensorRT is unavailable: running PyTorch")
            return
        from perceptnet.optimization.trt_runtime import TRTBackboneHead

        if lidar_engine and Path(_resolve(lidar_engine)).exists():
            self.model.lidar.dense_backend = TRTBackboneHead(_resolve(lidar_engine))
            self.get_logger().info(f"LiDAR backbone + head: TensorRT {lidar_engine}")
        else:
            self.get_logger().warn(f"lidar_engine {lidar_engine!r} not found: LiDAR network in PyTorch")
        if self.model.camera is not None:
            if camera_engine and Path(_resolve(camera_engine)).exists():
                self.model.camera.use_tensorrt(_resolve(camera_engine))
                self.get_logger().info(f"camera backbone + neck: TensorRT {camera_engine}")
            else:
                self.get_logger().warn(f"camera_engine {camera_engine!r} not found: camera in PyTorch")

    # ------------------------------------------------------------------ #
    def _on_image(self, msg: Image):
        self._latest_rgb = image_msg_to_rgb(msg.encoding, msg.height, msg.width, msg.step, msg.data)
        self._latest_image_header = msg.header
        if self.camera_only and self.calib is not None:      # camera frames drive the pipeline
            out = self.model.predict(None, rgb_to_tensor(self._latest_rgb), self.calib, modality="camera_only")
            self._track_and_publish(out, msg.header, self._latest_rgb)

    def _on_odom(self, msg: Odometry):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.ego.add(_stamp_ns(msg.header.stamp), pose_to_matrix((p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))

    def _on_points(self, msg: PointCloud2):
        if self.camera_only:
            return
        t0 = time.perf_counter()
        pts = pointcloud2_to_xyzi(msg.fields, msg.point_step, msg.data, msg.is_bigendian)
        if len(pts) == 0:
            return
        rgb = self._latest_rgb
        if self.calib is not None and rgb is not None:
            # restrict to the camera FOV, as in training (KITTI labels only cover it)
            _, _, mask = self.calib.project_lidar_to_image(pts[:, :3], rgb.shape[:2])
            pts = pts[mask]
        points = torch.from_numpy(pts).to(self.device)

        if self.use_fusion and rgb is not None and self.calib is not None:
            out = self.model.predict(points, rgb_to_tensor(rgb), self.calib, modality="fusion",
                                     image_shape=rgb.shape[:2])
        else:
            out = self.model.predict(points, modality="fusion" if self.use_fusion else "lidar_only")
        n = self._track_and_publish(out, msg.header, rgb)
        self.get_logger().debug(f"{len(pts)} pts -> {n} tracks in {(time.perf_counter() - t0) * 1000:.0f} ms")

    def _track_and_publish(self, out: dict, header, rgb) -> int:
        keep = out["scores"] >= self.conf
        boxes = out["boxes"][keep].detach().cpu().numpy()
        scores = out["scores"][keep].detach().cpu().numpy()
        labels = out["labels"][keep].detach().cpu().numpy()
        ego_T = self.ego.step(_stamp_ns(header.stamp)) if self.ego is not None else None
        tracks = []
        for k, tracker in enumerate(self.trackers):          # a car track never takes a pedestrian
            m = labels == k
            tracks += tracker.update(boxes[m], scores[m], labels[m], ego_transform=ego_T)
        dicts = tracks_to_dicts(tracks)
        self._publish(dicts, header)
        if self.publish_debug and rgb is not None and self.calib is not None:
            self._publish_debug(rgb, dicts, header)
        return len(dicts)

    # ------------------------------------------------------------------ #
    def _publish(self, track_dicts, header):
        det_array = Detection3DArray(header=header)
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
            speed = float(np.linalg.norm(d["velocity"][:2])) * 10.0          # m/frame -> m/s at 10 Hz
            text.text = f"{hyp.hypothesis.class_id} #{d['id']} {speed:.1f} m/s"
            marker_array.markers += [box, text]

        self.pub_objects.publish(det_array)
        self.pub_markers.publish(marker_array)

    def _publish_debug(self, rgb, track_dicts, header):
        from perceptnet.visualization.image_viz import draw_projected_boxes_3d

        boxes = np.array([d["center"] + d["size"] + [_yaw(d["orientation"])] for d in track_dicts]).reshape(-1, 7)
        labels = [d["label"] for d in track_dicts]
        bgr = draw_projected_boxes_3d(rgb[..., ::-1].copy(), boxes, self.calib, labels=labels)
        msg = Image(header=header)
        msg.header.frame_id = self._latest_image_header.frame_id if self._latest_image_header else "camera"
        msg.height, msg.width = bgr.shape[:2]
        msg.encoding, msg.step = "bgr8", bgr.shape[1] * 3
        msg.data = np.ascontiguousarray(bgr).tobytes()
        self.pub_debug.publish(msg)


def _stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _yaw(q: dict) -> float:
    return float(2.0 * np.arctan2(q["z"], q["w"]))


def main(args=None):
    rclpy.init(args=args)
    node = PerceptNetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
