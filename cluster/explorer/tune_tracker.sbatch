#!/bin/bash
# Tracker settings per class, chosen on the ten tuning sequences (plan A4, ADR-009), never on
# AB3DMOT's validation sequences. Two steps:
#   STEP=detect (GPU): fused detections of the tuning sequences into a cache, and the spec
#                      tracker's scores on them;
#   STEP=tune   (CPU): scripts/tune_tracker.py over the cached detections.
#   STEP=detect sbatch -A <account> -p sharing --gres=gpu:1 --time=00:58:00 cluster/explorer/tune_tracker.sbatch
#   STEP=tune   sbatch -A <account> -p courses --gres=none -c 2 --time=03:00:00 --dependency=afterok:<id> ...
# Env: TRACK_ROOT; LIDAR_RUN / FUSION_RUN (runs under $RUNS, scored with the LiDAR run's own
#      config.yaml) or LIDAR_CKPT / FUSION_CKPT (default: the released weights in checkpoints/);
#      CAMERA_WEIGHTS (the head's YOLO, when it is not found next to the head); NAME (cache name,
#      default fusion_v1).
#SBATCH --job-name=pn_tune_trk
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set -euo pipefail
TRACK_ROOT=${TRACK_ROOT:-/scratch/$USER/kitti_tracking}
NAME=${NAME:-fusion_v1}
CACHE=$RUNS/tracking/det_${NAME}_tune
case ${STEP:?set STEP=detect or STEP=tune} in
  detect)
    if [ -n "${LIDAR_RUN:-}" ]; then
      MODEL=(--lidar-config "$RUNS/$LIDAR_RUN/config.yaml" --lidar-checkpoint "$RUNS/$LIDAR_RUN/pointpillars.pth")
    else
      MODEL=(--lidar-checkpoint "${LIDAR_CKPT:-checkpoints/pointpillars/pointpillars.pth}")
    fi
    if [ -n "${FUSION_RUN:-}" ]; then MODEL+=(--fusion-checkpoint "$RUNS/$FUSION_RUN/fusion_head.pth")
    else MODEL+=(--fusion-checkpoint "${FUSION_CKPT:-checkpoints/fusion/fusion_head.pth}"); fi
    [ -n "${CAMERA_WEIGHTS:-}" ] && MODEL+=(--camera-weights "$CAMERA_WEIGHTS")
    python scripts/track.py --root "$TRACK_ROOT" --seqs tune --det-cache "$CACHE" --profile spec "${MODEL[@]}" \
        --out "outputs/tracking/tune_${NAME}_spec.json" ;;
  tune)
    python scripts/tune_tracker.py --root "$TRACK_ROOT" --det-cache "$CACHE" --out "outputs/tracking/tune_${NAME}.json" ;;
  *) echo "unknown STEP $STEP" >&2; exit 2 ;;
esac
