#!/bin/bash
# Fine-tune YOLO v8m on KITTI 2D boxes (spec Module 2), then score its validation split with the
# official 2D protocol. Needs only images + labels, so it can run while LiDAR data is still arriving.
#   sbatch -A <account> -p courses-gpu --gres=gpu:<type>:1 cluster/explorer/train_camera.sbatch
# Env: TRAIN_SPLIT / VAL_SPLIT (default train / val; for model selection train_core / dev, ADR-009),
#      NAME (run name, default kitti_yolov8m), EPOCHS, EXTRA; RESUME=1 resumes an interrupted run
#      from its last.pt. The last epoch's last.pt is what fusion uses: Ultralytics' best.pt is
#      chosen by the validation score, i.e. on VAL_SPLIT.
#SBATCH --job-name=pn_camera
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=23:30:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
OUT=$RUNS/camera
TRAIN_SPLIT=${TRAIN_SPLIT:-train}
VAL_SPLIT=${VAL_SPLIT:-val}
NAME=${NAME:-kitti_yolov8m}
YOLO_DIR=$DATA_ROOT/yolo_kitti
[ "$TRAIN_SPLIT/$VAL_SPLIT" = train/val ] || YOLO_DIR=${YOLO_DIR}_${TRAIN_SPLIT}_${VAL_SPLIT}
[ -f "$YOLO_DIR/data.yaml" ] || python scripts/train_camera.py prepare --root "$DATA_ROOT" --out "$YOLO_DIR" \
    --train-split "$TRAIN_SPLIT" --val-split "$VAL_SPLIT"
if [ -n "${RESUME:-}" ]; then
  python -c "from ultralytics import YOLO; YOLO('$OUT/$NAME/weights/last.pt').train(resume=True)"
else
  python scripts/train_camera.py train --root "$DATA_ROOT" --data "$YOLO_DIR/data.yaml" --project "$OUT" \
      --name "$NAME" --workers $((SLURM_CPUS_PER_TASK - 1)) --epochs ${EPOCHS:-100} ${EXTRA:-}
fi
python scripts/train_camera.py evaluate --root "$DATA_ROOT" --split "$VAL_SPLIT" \
    --weights "$OUT/$NAME/weights/last.pt" --json "outputs/eval/camera_2d_${NAME}_${VAL_SPLIT}.json"
