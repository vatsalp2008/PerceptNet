#!/bin/bash
# Final numbers on the full val split: detection AP per modality, then the robustness
# study. Writes JSON/Markdown under outputs/ and KITTI-format result files for the devkit.
#   sbatch -A <account> cluster/explorer/evaluate.sbatch
#SBATCH --job-name=pn_eval
#SBATCH --partition=courses-gpu   # course GPUs only: the general gpu partition is left to other projects
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
LIDAR=$RUNS/${LIDAR_RUN:-pointpillars}/pointpillars.pth
FUSION=$RUNS/${FUSION_RUN:-fusion}/fusion_head.pth
# finished runs only: fusion_head.pth is rewritten every epoch while training
[ -f "$RUNS/${LIDAR_RUN:-pointpillars}/DONE" ] || echo "[warn] LiDAR run not finished: evaluating its latest epoch"
# val is scored once per final model and logged (ADR-009): REASON says which model and why
ARGS=(--data-root "$DATA_ROOT" --lidar-checkpoint "$LIDAR" --final --reason "${REASON:?set REASON (ADR-009)}")
if [ -f "$RUNS/${FUSION_RUN:-fusion}/DONE" ]; then ARGS+=(--fusion-checkpoint "$FUSION")
else echo "[warn] fusion run not finished: LiDAR-only evaluation"; fi
python scripts/evaluate.py "${ARGS[@]}" --save-dir "$RUNS/kitti_results" --out outputs/eval/val.json
# ablation: the same second stage trained without image features (separates "camera" from "refinement")
NOCAM=$RUNS/${FUSION_RUN:-fusion}_no_camera/fusion_head.pth
if [ -f "$RUNS/${FUSION_RUN:-fusion}_no_camera/DONE" ]; then
  python scripts/evaluate.py --data-root "$DATA_ROOT" --lidar-checkpoint "$LIDAR" --fusion-checkpoint "$NOCAM" \
      --final --reason "$REASON" \
      --modalities fusion_no_camera --out outputs/eval/val_no_camera_head.json
fi
# where the fusion gain comes from: the same head and refined boxes, scored by the head alone
# or by the LiDAR first stage alone (val.json has the default, their geometric mean)
if [ -f "$RUNS/${FUSION_RUN:-fusion}/DONE" ]; then
  for sf in head first_stage; do
    python scripts/evaluate.py "${ARGS[@]}" --modalities fusion --score-fusion $sf --out outputs/eval/val_score_$sf.json
  done
fi
# loose matching (Car 0.5, Pedestrian / Cyclist 0.25), as monocular 3D papers also report:
# what the camera-only fallback localizes at all
if [ -f "$RUNS/${FUSION_RUN:-fusion}/DONE" ]; then
  python scripts/evaluate.py "${ARGS[@]}" --modalities lidar_only fusion camera_only \
      --iou-thresholds Car=0.5 Pedestrian=0.25 Cyclist=0.25 --out outputs/eval/val_loose.json
fi
python scripts/robustness.py "${ARGS[@]}"
