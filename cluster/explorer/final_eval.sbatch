#!/bin/bash
# The final models' one logged evaluation on KITTI val (ADR-009): detection AP per modality (with
# KITTI-format result files), the same at loose IoU, the robustness study, and the official C++
# devkit on the result files.
#   LIDAR_RUN=F1-pp-f3-train-s0 FUSION_RUN=F1-fh-h1-train-s0 CAMERA_WEIGHTS=<the head's YOLO> \
#     REASON="<which final models, and why>" sbatch -A <account> cluster/explorer/final_eval.sbatch
# Each model is scored with its run's own config.yaml (its recipe's model settings) and the
# fusion policy in configs/fusion.yaml. --split val is explicit: final runs validate on dev while
# they train, so their config's val_split is dev. Both runs must be finished (DONE).
# Tracking on AB3DMOT's val sequences is its own logged job (track.sbatch, with the tuned profile).
#SBATCH --job-name=pn_final_eval
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
L=$RUNS/${LIDAR_RUN:?LIDAR_RUN}
F=$RUNS/${FUSION_RUN:?FUSION_RUN}
for d in "$L" "$F"; do [ -f "$d/DONE" ] || { echo "$d has not finished" >&2; exit 1; }; done
OUT=${OUT:-outputs/eval}
RESULTS=$F/kitti_results_val
ARGS=(--data-root "$DATA_ROOT" --lidar-config "$L/config.yaml" --lidar-checkpoint "$L/pointpillars.pth"
      --fusion-checkpoint "$F/fusion_head.pth" --camera-weights "${CAMERA_WEIGHTS:?CAMERA_WEIGHTS}"
      --split val --final --reason "${REASON:?set REASON (ADR-009)}")
python scripts/evaluate.py "${ARGS[@]}" --save-dir "$RESULTS" --out "$OUT/val.json"
# loose matching (Car 0.5, Pedestrian / Cyclist 0.25): what the camera-only fallback localizes at all
python scripts/evaluate.py "${ARGS[@]}" --modalities lidar_only fusion camera_only \
    --iou-thresholds Car=0.5 Pedestrian=0.25 Cyclist=0.25 --out "$OUT/val_loose.json"
python scripts/robustness.py "${ARGS[@]}" --out val
bash cluster/explorer/kitti_devkit.sh lidar_only="$RESULTS/lidar_only" fusion="$RESULTS/fusion"
