#!/bin/bash
# Choose the per-class fusion policy on dev (plan A3): cache each head's outputs in the four
# robustness scenarios (scripts/cache_fusion_outputs.py), then apply the selection rule to the
# seeds' mean AP (scripts/select_fusion_policy.py).
#   PAIRS="A3-fh-h1p3-core-s0:B3-pp-p3-core-s0 A3-fh-h1p3-core-s1:B3-pp-p3-core-s1" \
#     sbatch -A <account> cluster/explorer/fusion_policy.sbatch
# PAIRS: <fusion run>:<its LiDAR run>, one per seed. CAMERA_WEIGHTS: the YOLO the heads were
# trained with (default: the train_core fine-tune). NAME: the cache folder (default: the first
# fusion run's arm). Every fusion run must be finished (its DONE file), or nothing runs.
#SBATCH --job-name=pn_policy
#SBATCH --partition=sharing
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
PAIRS=${PAIRS:?PAIRS="<fusion run>:<lidar run> ..."}
CAMERA_WEIGHTS=${CAMERA_WEIGHTS:-$RUNS/camera/kitti_yolov8m_core/weights/last.pt}
first=${PAIRS%%:*}
NAME=${NAME:-$(echo "$first" | sed -E 's/-s[0-9]+$//')}
OUT=$RUNS/fusion_policy/$NAME
for pair in $PAIRS; do
  [ -f "$RUNS/${pair%%:*}/DONE" ] || { echo "${pair%%:*} has not finished" >&2; exit 1; }
done
caches=()
for pair in $PAIRS; do
  fusion=${pair%%:*}; lidar=${pair#*:}
  echo "== caching $fusion (LiDAR $lidar)"
  python scripts/cache_fusion_outputs.py --lidar-config "$RUNS/$lidar/config.yaml" \
      --lidar-checkpoint "$RUNS/$lidar/pointpillars.pth" --fusion-checkpoint "$RUNS/$fusion/fusion_head.pth" \
      --camera-weights "$CAMERA_WEIGHTS" --data-root "$DATA_ROOT" --split dev --out "$OUT/$fusion"
  caches+=("$OUT/$fusion")
done
python scripts/select_fusion_policy.py --cache "${caches[@]}" --data-root "$DATA_ROOT" --out "$OUT/policy.json"
