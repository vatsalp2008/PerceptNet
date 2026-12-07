#!/bin/bash
# Train the ROI fusion head on top of the trained LiDAR branch (frozen) and YOLO v8 (frozen).
#   cluster/explorer/launch.sh cluster/explorer/train_fusion.sbatch -A <account>
#   NO_CAMERA=1 cluster/explorer/launch.sh ... -J pn_fusion_nocam   # ablation: no image features
# (its own job name, so the two chains' singleton dependencies do not serialize them)
# Segments resubmit themselves through launch.sh until <RUN>/DONE exists.
# Env: LIDAR_RUN (default pointpillars), RUN, CAMERA_WEIGHTS, EXTRA.
#SBATCH --job-name=pn_fusion
#SBATCH --partition=courses-gpu   # default; launch.sh picks the partition/GPU per segment
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
LIDAR_RUN=${LIDAR_RUN:-pointpillars}
RUN=${RUN:-fusion${NO_CAMERA:+_no_camera}}
# a head trained on a LiDAR model that is still training would silently use unfinished weights
if [ -f "$RUNS/$LIDAR_RUN/last.pth" ] && [ ! -f "$RUNS/$LIDAR_RUN/DONE" ]; then
  echo "LiDAR run $LIDAR_RUN has not finished (no DONE file)" >&2
  exit 1
fi
python scripts/train_fusion.py --data-root "$DATA_ROOT" --lidar-checkpoint "$RUNS/$LIDAR_RUN/pointpillars.pth" \
    --checkpoint-dir "$RUNS/$RUN" --resume auto --workers $((SLURM_CPUS_PER_TASK - 1)) \
    --time-budget-min "${TIME_BUDGET_MIN:-460}" \
    ${NO_CAMERA:+--no-camera} ${CAMERA_WEIGHTS:+--camera-weights "$CAMERA_WEIGHTS"} ${EXTRA:-}
if [ ! -f "$RUNS/$RUN/DONE" ] && [ -z "${NO_RESUBMIT:-}" ]; then
  bash cluster/explorer/launch.sh cluster/explorer/train_fusion.sbatch -A "$SLURM_JOB_ACCOUNT" -J "$SLURM_JOB_NAME" --dependency=singleton
fi
