"""ROS 2 launch file: PerceptNet node (+ optional KITTI player and RViz2).

Launched by path, so the repo needs no colcon/ament build:

    ros2 launch perceptnet/ros2/launch/perceptnet.launch.py
    ros2 launch perceptnet/ros2/launch/perceptnet.launch.py player:=true kitti_root:=data/kitti/training
    ros2 launch perceptnet/ros2/launch/perceptnet.launch.py modality:=lidar_only rviz:=true
    # tracking demo: replay one KITTI tracking drive with OXTS odometry (ego-motion compensation)
    ros2 launch perceptnet/ros2/launch/perceptnet.launch.py player:=true \
        kitti_root:=data/kitti_tracking/training sequence:=0001

Node parameters come from ``configs/ros2.yaml`` (``params_file``); ``modality``
overrides the file. With ``sequence`` set, the node also gets that sequence's
calibration file and subscribes to the player's odometry.
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, LaunchConfigurationEquals, LaunchConfigurationNotEquals
from launch.substitutions import LaunchConfiguration, PythonExpression

REPO = Path(__file__).resolve().parents[3]


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")
    modality = LaunchConfiguration("modality")
    root = LaunchConfiguration("kitti_root")
    seq = LaunchConfiguration("sequence")
    player = LaunchConfiguration("player")
    node = ["python3", "-m", "perceptnet.ros2.perceptnet_node", "--ros-args",
            "--params-file", params_file, "-p", ["modality:=", modality]]
    play = ["python3", "-m", "perceptnet.ros2.kitti_player", "--ros-args",
            "-p", ["root:=", root], "-p", ["rate:=", LaunchConfiguration("rate")]]
    player_and = lambda cond: IfCondition(PythonExpression(["'", player, "' == 'true' and '", seq, "' ", cond]))  # noqa: E731
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=str(REPO / "configs" / "ros2.yaml")),
        DeclareLaunchArgument("modality", default_value="fusion"),
        DeclareLaunchArgument("player", default_value="false"),
        DeclareLaunchArgument("kitti_root", default_value=str(REPO / "tests" / "fixtures" / "mini_kitti" / "training")),
        DeclareLaunchArgument("sequence", default_value="", description="KITTI tracking sequence, e.g. 0001"),
        DeclareLaunchArgument("rate", default_value="10.0"),
        DeclareLaunchArgument("rviz", default_value="false"),
        # detection (object benchmark frames, or live sensors)
        ExecuteProcess(cmd=node, cwd=str(REPO), output="screen", condition=LaunchConfigurationEquals("sequence", "")),
        # tracking sequence: its calibration + the player's OXTS odometry
        ExecuteProcess(
            cmd=node + ["-p", ["calib_file:=", root, "/calib/", seq, ".txt"], "-p", "odom_topic:=/sensor/odometry"],
            cwd=str(REPO), output="screen", condition=LaunchConfigurationNotEquals("sequence", ""),
        ),
        ExecuteProcess(cmd=play, cwd=str(REPO), output="screen", condition=player_and("== ''")),
        # quoted: unquoted, ROS reads 0015 as the octal number 13
        ExecuteProcess(cmd=play + ["-p", ["sequence:='", seq, "'"]], cwd=str(REPO), output="screen",
                       condition=player_and("!= ''")),
        ExecuteProcess(cmd=["rviz2"], output="screen", condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
