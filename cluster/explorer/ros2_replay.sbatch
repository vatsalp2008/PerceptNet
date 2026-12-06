#!/bin/bash
# ROS 2 node on a GPU (Module 7): replay a recorded KITTI drive into perceptnet_node inside the
# Apptainer image (docker/perceptnet_ros2_cuda.def), once per rate in RATES, and report scans
# in, detection arrays out and the node's time per scan. Record the bag first with
# `docker/ros2_bag.sh record` in the same image.
# Timing needs a GPU of its own: a partition that suspends jobs between time slices (here,
# `sharing`) stalls the node while the bag keeps playing. The bag is played from a node-local
# copy (see below).
#   sbatch -A <account> -p courses-gpu --gres=gpu:v100-sxm2:1 cluster/explorer/ros2_replay.sbatch
# Env: SEQ (default 0015) and BAG (default /scratch/$USER/ros2_bags/kitti_$SEQ); LIDAR_RUN,
#      FUSION_RUN, CAMERA_WEIGHTS; ENGINES: a TensorRT engine dir from benchmark.sbatch (the node
#      then runs LIDAR_ENGINE, by default the FP16 engine that ADR-004's rule ships, and the FP16
#      camera engine; TensorRT 11 needs compute capability 7.5+), unset for PyTorch;
#      RATES (default "1.0 2.0"); SIF (the image); DDS_PROFILE (default docker/fastdds_shm.xml);
#      VIEWER=1 subscribes to the debug image and markers during the replay, as RViz would (without
#      a subscriber the node draws neither).
#SBATCH --job-name=pn_ros2
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
REPO=${REPO:-$HOME/perceptnet}
RUNS=${RUNS:-/scratch/$USER/perceptnet_runs}
cd "$REPO"
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
SIF=${SIF:-/scratch/$USER/containers/perceptnet_ros2_cuda.sif}
SEQ=${SEQ:-0015}
BAG=${BAG:-/scratch/$USER/ros2_bags/kitti_$SEQ}
CALIB=${TRACK_ROOT:-/scratch/$USER/kitti_tracking}/training/calib/$SEQ.txt
L=$RUNS/${LIDAR_RUN:-pointpillars}
F=$RUNS/${FUSION_RUN:-fusion}
P=(-p lidar_config:="$L/config.yaml" -p lidar_checkpoint:="$L/pointpillars.pth"
   -p fusion_checkpoint:="$F/fusion_head.pth")
[ -n "${CAMERA_WEIGHTS:-}" ] && P+=(-p camera_weights:="$CAMERA_WEIGHTS")
[ -n "${ENGINES:-}" ] && P+=(-p use_tensorrt:=true -p lidar_engine:="$ENGINES/${LIDAR_ENGINE:-pointpillars_fp16.trt}"
                             -p camera_engine:="$ENGINES/yolo_neck_fp16.trt")
# The player reads the bag's SQLite file in small random pieces; from /scratch that can starve
# it for minutes (scans then arrive in bursts, or not at all), so it plays a node-local copy.
LOCAL=${TMPDIR:-/tmp}/pn_ros2_$SLURM_JOB_ID
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL"
t0=$SECONDS
cp -r "$BAG" "$LOCAL/"
echo "bag copied to node-local disk in $((SECONDS - t0)) s"
LBAG=$LOCAL/$(basename "$BAG")
# ROS 2 traffic stays on this host, in a domain of this job's own, over shared memory
# (docker/fastdds_shm.xml: over the loopback network, at 2x the image stream fell seconds behind
# the scans); DDS_PROFILE= (empty) uses the loopback network instead
DDS_PROFILE=${DDS_PROFILE-docker/fastdds_shm.xml}
if [ -n "$DDS_PROFILE" ]; then DDS_ENV=(FASTRTPS_DEFAULT_PROFILES_FILE="$REPO/$DDS_PROFILE")
else DDS_ENV=(ROS_LOCALHOST_ONLY=1); fi
echo "DDS: ${DDS_ENV[*]}"
for rate in ${RATES:-1.0 2.0}; do
  apptainer exec --nv --bind /scratch --pwd "$REPO" "$SIF" \
      env "${DDS_ENV[@]}" ROS_DOMAIN_ID=$((SLURM_JOB_ID % 100)) OPENBLAS_NUM_THREADS=1 VIEWER="${VIEWER:-}" \
      bash docker/ros2_bag.sh replay "$LBAG" "$CALIB" "$rate" "${P[@]}" 2>&1 \
      | grep -E "perceptnet_node up|TensorRT|not found|unavailable|warm-up|scans processed|image paired|replayed|viewer:|Error|error" || true
  out=$(dirname "$BAG")/replays/$SLURM_JOB_ID          # this job's results, next to the original bag
  mkdir -p "$out"
  cp -r "${LBAG}_perception_${rate}x" "${LBAG}_perception_${rate}x.log" "$out/"
done
echo "results in ${out:-}"
