"""Replay a KITTI-layout directory as ROS 2 sensor topics (stand-in for a rosbag).

Publishes each frame's camera image and Velodyne scan with the same stamp, at ``rate``
Hz, on the topics the perception node subscribes to:

    /sensor/camera/image_raw   sensor_msgs/Image        (rgb8, frame_id "camera")
    /sensor/lidar/points       sensor_msgs/PointCloud2  (x,y,z,intensity, frame_id "velodyne")
    /sensor/odometry           nav_msgs/Odometry        (tracking sequences with OXTS only:
                                                         LiDAR pose, frame "odom" -> "velodyne")

    # object benchmark: independent frames (detection demo)
    python -m perceptnet.ros2.kitti_player --ros-args -p root:=data/kitti/training -p rate:=10.0
    # tracking benchmark: one continuous drive + ego odometry (tracking demo)
    python -m perceptnet.ros2.kitti_player --ros-args -p root:=data/kitti_tracking/training -p sequence:=0001

With ``loop:=false`` every frame is published once and the player exits, which is what
``docker/ros2_bag.sh record`` (``make ros2-record``) uses to turn a drive into a ROS 2 bag
(spec Module 7: "record KITTI data as a ROS 2 bag").
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import rclpy
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField

from perceptnet.data.kitti_dataset import load_velodyne
from perceptnet.data.kitti_tracking import KittiTrackingSequence
from perceptnet.ros2.conversions import matrix_to_pose, uint8_payload, xyzi_to_pointcloud2_fields


class KittiPlayer(Node):
    def __init__(self):
        super().__init__("kitti_player")
        self.declare_parameter("root", "tests/fixtures/mini_kitti/training")
        self.declare_parameter("rate", 10.0)
        self.declare_parameter("loop", True)
        self.declare_parameter("max_frames", 0)
        self.declare_parameter("start_delay", 0.0)      # s before the first frame: lets a recorder subscribe
        # build every frame's messages up front, so publishing keeps the rate exactly even where
        # reading images and scans is slower than 1 / rate (recording a bag at the drive's 10 Hz)
        self.declare_parameter("preload", False)
        self.declare_parameter("camera_topic", "/sensor/camera/image_raw")
        self.declare_parameter("lidar_topic", "/sensor/lidar/points")
        # tracking benchmark: root is <kitti_tracking>/training. Pass the sequence quoted,
        # `-p sequence:="'0015'"`: ROS reads parameter values as YAML, and an unquoted zero-padded
        # number is octal there, so 0015 arrives as 13 (the wrong drive) and 0001 only works by
        # luck. Dynamically typed so an integer still loads (0 is sequence 0000, not "unset").
        self.declare_parameter("sequence", "", ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("odom_topic", "/sensor/odometry")
        root = Path(self.get_parameter("root").value)
        self.seq = None
        self.pub_odom = None                    # odometry only for tracking sequences with OXTS
        sequence = self.get_parameter("sequence").value
        if isinstance(sequence, int):
            self.get_logger().warn(f"sequence arrived as the number {sequence}: an unquoted zero-padded id is read "
                                   f"as octal (0015 -> 13); pass it quoted, sequence:=\"'0015'\"")
        if sequence not in ("", None):
            self.seq = KittiTrackingSequence(root.parent, str(sequence), split=root.name, fov_only=False)
            # frames with sensor data (a partial copy of a drive replays what is there)
            self.frames = [f for f in self.seq.frames if self.seq.has_points(f) or self.seq.image_path(f).exists()]
            self.pub_odom = self.create_publisher(Odometry, self.get_parameter("odom_topic").value, 20)
            if self.seq.poses is None:
                self.get_logger().warn("no oxts/ for this sequence: odometry is not published")
        else:
            self.frames = sorted(p.stem for p in (root / "velodyne").glob("*.bin"))
        n = int(self.get_parameter("max_frames").value)
        if n > 0:
            self.frames = self.frames[:n]
        if not self.frames:
            raise FileNotFoundError(f"no frames under {root}")
        self.root = root
        self.loop = bool(self.get_parameter("loop").value)
        self.done = False                # every frame published once (loop:=false)
        self.i = 0
        self.pub_img = self.create_publisher(Image, self.get_parameter("camera_topic").value, 5)
        self.pub_pts = self.create_publisher(PointCloud2, self.get_parameter("lidar_topic").value, 5)
        self.cache = None
        if bool(self.get_parameter("preload").value):
            self.cache = [self._messages(f) for f in self.frames]
            self.get_logger().info(f"preloaded {len(self.cache)} frames")
        self.t_start = time.monotonic() + float(self.get_parameter("start_delay").value)
        self.timer = self.create_timer(1.0 / float(self.get_parameter("rate").value), self._tick)
        self.get_logger().info(f"replaying {len(self.frames)} frames from {root}")

    def _tick(self):
        if time.monotonic() < self.t_start:
            return
        if self.i >= len(self.frames):
            if not self.loop:
                self.done = True
                return
            self.i = 0
        msgs = self.cache[self.i] if self.cache is not None else self._messages(self.frames[self.i])
        self.i += 1
        stamp = self.get_clock().now().to_msg()
        for pub, msg in zip((self.pub_odom, self.pub_img, self.pub_pts), msgs):
            if msg is not None:                      # odometry first, so the node has it for this scan
                msg.header.stamp = stamp
                pub.publish(msg)

    def _messages(self, fid):
        """``(odometry or None, image or None, point cloud or None)`` of one frame, unstamped."""
        odom = None
        if self.seq is not None:
            if self.seq.poses is not None:
                pos, q = matrix_to_pose(self.seq.poses[fid])
                odom = Odometry()
                odom.header.frame_id, odom.child_frame_id = "odom", "velodyne"
                odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = map(float, pos)
                o = odom.pose.pose.orientation
                o.x, o.y, o.z, o.w = map(float, q)
            image_path, points = self.seq.image_path(fid), self.seq.points(fid)
        else:
            image_path, points = self.root / "image_2" / f"{fid}.png", load_velodyne(self.root / "velodyne" / f"{fid}.bin")

        img = None
        bgr = cv2.imread(str(image_path))
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image()
            img.header.frame_id = "camera"
            img.height, img.width = rgb.shape[:2]
            img.encoding, img.step = "rgb8", rgb.shape[1] * 3
            img.data = uint8_payload(rgb)

        pc = None
        if len(points):                              # a few tracking frames have no scan
            fields, step, data = xyzi_to_pointcloud2_fields(points)
            pc = PointCloud2()
            pc.header.frame_id = "velodyne"
            pc.height, pc.width = 1, len(data) // step
            pc.fields = [PointField(name=n, offset=o, datatype=t, count=1) for n, o, t in fields]
            pc.is_bigendian, pc.point_step, pc.row_step = False, step, len(data)
            pc.is_dense = True
            pc.data = uint8_payload(data)
        return odom, img, pc


def main(args=None):
    rclpy.init(args=args)
    node = KittiPlayer()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.done:
            node.get_logger().info(f"published all {len(node.frames)} frames")
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl-C / SIGINT (Humble raises the latter)
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
