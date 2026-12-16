"""Relay a sensor topic, dropping it for a while: a sensor outage on demand, for testing.

    python -m perceptnet.ros2.topic_gate --ros-args -p input:=/sensor/lidar/raw \\
        -p output:=/sensor/lidar/points -p type:=pointcloud2 -p drop_from_s:=10.0 -p drop_to_s:=20.0

Times count from the first message relayed. ``type`` is ``pointcloud2`` or ``image``. The node
logs when the outage starts and ends, with the number of messages it dropped.
"""

from __future__ import annotations

import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2

TYPES = {"pointcloud2": PointCloud2, "image": Image}


def dropping(elapsed_s: float, drop_from_s: float, drop_to_s: float) -> bool:
    return drop_from_s <= elapsed_s < drop_to_s


class TopicGate(Node):
    def __init__(self):
        super().__init__("topic_gate")
        for k, v in {"input": "", "output": "", "type": "pointcloud2", "drop_from_s": 10.0, "drop_to_s": 20.0}.items():
            self.declare_parameter(k, v)
        P = lambda k: self.get_parameter(k).value  # noqa: E731
        msg_type = TYPES[P("type")]
        self.drop_from, self.drop_to = float(P("drop_from_s")), float(P("drop_to_s"))
        self.pub = self.create_publisher(msg_type, P("output"), 5)
        self.create_subscription(msg_type, P("input"), self._on_msg, 5)
        self.t0, self.dropped, self.was_dropping = None, 0, False

    def _on_msg(self, msg):
        now = time.monotonic()
        self.t0 = self.t0 if self.t0 is not None else now
        drop = dropping(now - self.t0, self.drop_from, self.drop_to)
        if drop != self.was_dropping:
            self.get_logger().info(f"outage {'starts' if drop else f'ends ({self.dropped} dropped)'} "
                                   f"at {now - self.t0:.1f} s")
            self.was_dropping = drop
        if drop:
            self.dropped += 1
        else:
            self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TopicGate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
