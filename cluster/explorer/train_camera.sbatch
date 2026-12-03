#!/bin/bash
# Fine-tune YOLO v8m on KITTI 2D boxes (spec Module 2), then score val with the official
# 2D protocol. Needs only images + labels, so it can run while LiDAR data is still arriving.
#   sbatch -A <account> -p courses-gpu --gres=gpu:<type>:1 cluster/explorer/train_camera.sbatch
# Ultralytics resumes an interrupted run with RESUME=1 (from runs/camera/kitti_yolov8m/weights/last.pt).
#SBATCH --job-name=pn_camera
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=23:30:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
OUT=$RUNS/camera
[ -f "$DATA_ROOT/yolo_kitti/data.yaml" ] || python scripts/train_camera.py prepare --root "$DATA_ROOT"
if [ -n "${RESUME:-}" ]; then
  python -c "from ultralytics import YOLO; YOLO('$OUT/kitti_yolov8m/weights/last.pt').train(resume=True)"
else
  python scripts/train_camera.py train --root "$DATA_ROOT" --project "$OUT" --workers $((SLURM_CPUS_PER_TASK - 1)) \
      --epochs ${EPOCHS:-100} ${EXTRA:-}
fi
python scripts/train_camera.py evaluate --root "$DATA_ROOT" --weights "$OUT/kitti_yolov8m/weights/best.pt"
