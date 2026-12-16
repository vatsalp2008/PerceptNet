#!/bin/bash
# Record a KITTI tracking drive as a ROS 2 bag, and replay a bag into the perception node
# (spec Module 7). Runs inside the ROS 2 image, from the repository root (make ros2-record /
# make ros2-replay mount the working tree there).
#
#   bash docker/ros2_bag.sh record <kitti_tracking/training> <sequence> <bag dir> [rate Hz]
#   bash docker/ros2_bag.sh replay <bag dir> <calib file> [rate factor] [-p name:=value ...]
#
# record: the KITTI player publishes every frame of the drive once (camera image, Velodyne
#   scan, OXTS odometry) while `ros2 bag record` captures the three topics.
# replay: perceptnet_node starts, `ros2 bag play --rate` feeds it the bag, and its
#   /perception/objects output is recorded next to the input bag (<bag>_perception_<rate>x),
#   so `ros2 bag info` on both shows how many scans went in and how many results came out.
#   The node logs its processing time per scan (and per stage) to <bag>_perception_<rate>x.log.
#   Extra -p arguments go to the node. make ros2-replay and the cluster job send the messages
#   over shared memory (FASTRTPS_DEFAULT_PROFILES_FILE=docker/fastdds_shm.xml; ADR-007).
set -eo pipefail
source /opt/ros/humble/setup.bash
# the node's messages (perceptnet_msgs): the Docker image's overlay or the Apptainer image's
for ws in /workspace/ros2_ws /opt/perceptnet_ws; do
  [ -f "$ws/install/setup.bash" ] && source "$ws/install/setup.bash"
done
TOPICS=(/sensor/camera/image_raw /sensor/lidar/points /sensor/odometry)
count() {  # <bag dir> <topic>: messages recorded on that topic
  ros2 bag info "$1" | sed -n "s|.*Topic: $2 .*Count: \([0-9]*\).*|\1|p"
}
cmd=${1:?record or replay}; shift
case $cmd in
  record)
    root=${1:?kitti_tracking/training dir}; seq=${2:?sequence}; bag=${3:?output bag dir}; rate=${4:-10.0}
    rm -rf "$bag"; mkdir -p "$(dirname "$bag")"
    ros2 bag record -o "$bag" "${TOPICS[@]}" > "/tmp/record_$$.log" 2>&1 &
    rec=$!
    python3 -m perceptnet.ros2.kitti_player --ros-args -p root:="$root" -p sequence:="'$seq'" \
        -p loop:=false -p preload:=true -p rate:="$rate" -p start_delay:=3.0
    sleep 2                                    # the last messages reach the recorder
    kill -INT $rec; wait $rec || true
    ros2 bag info "$bag"
    ;;
  replay)
    bag=${1:?bag dir}; calib=${2:?calib file}; rate=${3:-1.0}; shift 3 || shift $#
    out="${bag}_perception_${rate}x"
    rm -rf "$out"
    log="$out.log"
    python3 -m perceptnet.ros2.perceptnet_node --ros-args --params-file configs/ros2.yaml \
        -p calib_file:="$calib" -p odom_topic:=/sensor/odometry "$@" > "$log" 2>&1 &
    node=$!
    until grep -q "perceptnet_node up" "$log"; do         # the model is loaded
      kill -0 $node 2>/dev/null || { cat "$log"; exit 1; }
      sleep 1
    done
    out_topics=(/perception/objects)
    python3 -c "import perceptnet_msgs" 2>/dev/null && out_topics+=(/perception/tracked_objects)
    ros2 bag record -o "$out" "${out_topics[@]}" > "/tmp/record_$$.log" 2>&1 &
    rec=$!
    viewers=()
    if [ -n "${VIEWER:-}" ]; then          # stand-ins for RViz: subscribe to the debug image and markers
      ros2 topic hz /perception/camera_debug > "$out.debug_hz.log" 2>&1 & viewers+=($!)
      ros2 topic hz /perception/markers > "$out.markers_hz.log" 2>&1 & viewers+=($!)
    fi
    sleep 3
    t0=$(date +%s.%N)
    ros2 bag play "$bag" --rate "$rate"
    t1=$(date +%s.%N)
    sleep 5                                    # frames still in the node finish
    kill -INT $rec; wait $rec || true
    for v in "${viewers[@]}"; do kill -INT "$v" 2>/dev/null; wait "$v" 2>/dev/null || true; done
    kill -INT $node; wait $node || true
    if [ -n "${VIEWER:-}" ]; then
      echo "viewer: debug image $(grep -o "average rate: [0-9.]*" "$out.debug_hz.log" | tail -1)"
    fi
    grep -E "perceptnet_node up|backbone|not found|unavailable|scans processed|image paired|Traceback|Error" "$log" || true
    scans=$(count "$bag" /sensor/lidar/points); results=$(count "$out" /perception/objects)
    secs=$(python3 -c "print(f'{$t1 - $t0:.1f}')")
    echo "replayed $scans scans at ${rate}x in $secs s; perceptnet_node published $results detection arrays ($out)"
    ;;
  *) echo "usage: $0 record|replay ..." >&2; exit 2 ;;
esac
