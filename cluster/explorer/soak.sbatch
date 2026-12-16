#!/bin/bash
# Long stability run (scripts/soak.py): the node's per-scan code over the ten tuning sequences,
# back to back at 10 Hz for HOURS, then scripts/soak_report.py's verdict. Never the val sequences.
#   sbatch -A <account> --time=07:00:00 cluster/explorer/soak.sbatch               # 6 h, PyTorch
#   HOURS=0.9 ENGINES="<lidar.engine> <camera.engine>" sbatch -A <account> -p sharing \
#       --gres=gpu:a5000:1 --time=00:58:00 cluster/explorer/soak.sbatch             # TensorRT chunk
# The time limit must cover HOURS plus model loading (about 5 minutes).
# Env: HOURS (6), RATE (10), LIDAR_RUN, FUSION_RUN, CAMERA_WEIGHTS (v1.2's final models), ENGINES, NAME.
#SBATCH --job-name=pn_soak
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=07:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set -e
L=$RUNS/${LIDAR_RUN:-F1-pp-f3-train-s0}; F=$RUNS/${FUSION_RUN:-F1-fh-h1-train-s0}
CAM=${CAMERA_WEIGHTS:-$RUNS/camera/kitti_yolov8m/weights/last.pt}
NAME=${NAME:-soak_${SLURM_JOB_ID:-local}}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python scripts/soak.py --tracking-root /scratch/$USER/kitti_tracking --seqs tune --hours "${HOURS:-6}" \
    --rate "${RATE:-10}" --lidar-config "$L/config.yaml" --lidar-checkpoint "$L/pointpillars.pth" \
    --fusion-checkpoint "$F/fusion_head.pth" --camera-weights "$CAM" ${ENGINES:+--engines $ENGINES} \
    --out "outputs/soak/$NAME.csv"
python scripts/soak_report.py "outputs/soak/$NAME.csv" --json "outputs/soak/$NAME.verdict.json"
