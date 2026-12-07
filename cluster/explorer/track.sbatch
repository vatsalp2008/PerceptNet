#!/bin/bash
# Module 5 on real detections: PerceptNet detector + AB3DMOT on AB3DMOT's 11 KITTI tracking
# validation sequences, scored with the KITTI 3D MOT protocol (perceptnet/evaluation/kitti_mot.py).
#   sbatch -A <account> cluster/explorer/track.sbatch
# Runs LiDAR-only detections, then fused ones when the fusion head exists, plus the
# no-ego-motion ablation for the LiDAR run. KITTI-format results go to
# $RUNS/tracking/<name>/data/ for AB3DMOT's own evaluate.py.
# Env: TRACK_ROOT (default /scratch/$USER/kitti_tracking), LIDAR_RUN, FUSION_RUN, CAMERA_WEIGHTS, EXTRA,
# and REASON: the val sequences are scored once per final model and logged (ADR-009).
#SBATCH --job-name=pn_track
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
TRACK_ROOT=${TRACK_ROOT:-/scratch/$USER/kitti_tracking}
LIDAR=$RUNS/${LIDAR_RUN:-pointpillars}/pointpillars.pth
FUSION=$RUNS/${FUSION_RUN:-fusion}/fusion_head.pth
COMMON=(--root "$TRACK_ROOT" --lidar-checkpoint "$LIDAR" --final --reason "${REASON:?set REASON (ADR-009)}")
# the LiDAR run's own config: its recipe's model settings
[ -f "$RUNS/${LIDAR_RUN:-pointpillars}/config.yaml" ] && COMMON+=(--lidar-config "$RUNS/${LIDAR_RUN:-pointpillars}/config.yaml")
python scripts/track.py "${COMMON[@]}" --out outputs/tracking/lidar.json \
    --save-dir "$RUNS/tracking/lidar/data" ${EXTRA:-}
python scripts/track.py "${COMMON[@]}" --no-ego-motion --out outputs/tracking/lidar_no_ego.json \
    --save-dir "$RUNS/tracking/lidar_no_ego/data" ${EXTRA:-}
if [ -f "$RUNS/${FUSION_RUN:-fusion}/DONE" ]; then          # finished head only
  python scripts/track.py "${COMMON[@]}" --fusion-checkpoint "$FUSION" \
      ${CAMERA_WEIGHTS:+--camera-weights "$CAMERA_WEIGHTS"} --out outputs/tracking/fusion.json \
      --save-dir "$RUNS/tracking/fusion/data" ${EXTRA:-}
fi
