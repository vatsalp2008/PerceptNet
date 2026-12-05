#!/bin/bash
# Zero-shot test on nuScenes-mini: the KITTI-trained models, unchanged, on nuScenes frames
# (perceptnet/data/nuscenes_dataset.py, scripts/evaluate_nuscenes.py). CPU is enough for 404 frames.
#   sbatch -A <account> cluster/explorer/nuscenes.sbatch
# Env: NUSCENES_ROOT (default /scratch/$USER/nuscenes), LIDAR_RUN, FUSION_RUN, CAMERA_WEIGHTS.
#SBATCH --job-name=pn_nuscenes
#SBATCH --partition=courses
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
NUSC=${NUSCENES_ROOT:-/scratch/$USER/nuscenes}
LIDAR=$RUNS/${LIDAR_RUN:-pointpillars}/pointpillars.pth
FUSION=()
if [ -f "$RUNS/${FUSION_RUN:-fusion}/DONE" ]; then
  FUSION=(--fusion-checkpoint "$RUNS/${FUSION_RUN:-fusion}/fusion_head.pth")
  [ -n "${CAMERA_WEIGHTS:-}" ] && FUSION+=(--camera-weights "$CAMERA_WEIGHTS")
fi
run() { name=$1; shift
  python scripts/evaluate_nuscenes.py --root "$NUSC" --lidar-checkpoint "$LIDAR" "${FUSION[@]}" --workers 7 \
      --out "outputs/eval/nuscenes_$name.json" "$@"; }
run zero_shot                                                   # the models as they are
run adapted --align-height --sweeps 3                           # no-training adaptations: sensor height, 3 sweeps
run sizes --align-height --sweeps 3 --size-adapt                # + nuScenes' mean object sizes
run loose --iou-thresholds Car=0.5 Pedestrian=0.25 Cyclist=0.25 # found at all? (as is, loose matching)
