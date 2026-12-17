#!/bin/bash
# Score fusion heads on dev with the plain re-scoring for every class (fusion.class_policy={}), keep the
# per-frame annotations (LiDAR-only and fusion of the same run) and apply an arm's rule (plan A9).
#   PAIRS="A9-fh-iou-core-s0:B3-pp-p3-core-s0 A9-fh-iou-core-s1:B3-pp-p3-core-s1" \
#   REF="A3-fh-h1p3-core-s0:B3-pp-p3-core-s0 A3-fh-h1p3-core-s1:B3-pp-p3-core-s1" ROBUST=1 \
#   MIN_GAIN="mAP=0 Pedestrian=1.5" COMPARE_ARGS="--max-drop Car=1.0 Pedestrian=1.0 Cyclist=1.0 --no-map-interval" \
#     sbatch -A <account> -p sharing --gres=gpu:1 -t 00:58:00 cluster/explorer/head_dev_eval.sbatch
# PAIRS: <fusion run>:<its LiDAR run>, one per seed; the rule compares LiDAR-only against fusion of these runs.
# REF: heads scored the same way and reported, not part of the rule: REF's fusion against PAIRS' fusion, and
# REF's own fusion against LiDAR-only. Heads scored before are skipped (<run>/dev_annos_plain.pkl).
# CAMERA_WEIGHTS: the YOLO the heads were trained with (default the train_core fine-tune). ROBUST=1 adds the
# robustness study's full and 50% point-dropout scenarios. MAPPING: the KITTI devkit mapping dir.
#SBATCH --job-name=pn_head_dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set -euo pipefail
PAIRS=${PAIRS:?PAIRS="<fusion run>:<lidar run> ..."}
CAMERA_WEIGHTS=${CAMERA_WEIGHTS:-$RUNS/camera/kitti_yolov8m_core/weights/last.pt}
MAPPING=${MAPPING:-/scratch/$USER/kitti_devkit/devkit/mapping}
for pair in $PAIRS ${REF:-}; do
  [ -f "$RUNS/${pair%%:*}/DONE" ] || { echo "${pair%%:*} has not finished" >&2; exit 1; }
done
score() {  # <fusion run>:<lidar run>
  local fusion=${1%%:*} lidar=${1#*:}
  local args=(--lidar-config "$RUNS/$lidar/config.yaml" --lidar-checkpoint "$RUNS/$lidar/pointpillars.pth"
              --fusion-checkpoint "$RUNS/$fusion/fusion_head.pth" --camera-weights "$CAMERA_WEIGHTS"
              --data-root "$DATA_ROOT" --split dev --set-fusion "fusion.class_policy={}")
  if [ -f "$RUNS/$fusion/dev_annos_plain.pkl" ]; then echo "$fusion: scored before"; else
    python scripts/evaluate.py "${args[@]}" --modalities lidar_only fusion \
        --save-annos "$RUNS/$fusion/dev_annos_plain.pkl" --out "outputs/eval/dev_${fusion}_plain.json" | tail -n 5
  fi
  if [ -n "${ROBUST:-}" ] && [ ! -f "outputs/robustness/dev_${fusion}_plain.json" ]; then
    python scripts/robustness.py "${args[@]}" --scenarios full lidar_drop_50 --out "dev_${fusion}_plain" | tail -n 8
  fi
}
annos() { local out=(); for pair in $1; do out+=("$RUNS/${pair%%:*}/dev_annos_plain.pkl"); done; echo "${out[@]}"; }
arm() { echo "${1%%:*}" | sed -E 's/-s[0-9]+$//'; }
for pair in $PAIRS ${REF:-}; do score "$pair"; done
name=$(arm "$PAIRS")
python scripts/compare_arms.py --a $(annos "$PAIRS") --b $(annos "$PAIRS") --modality-a lidar_only --modality-b fusion \
    --mapping "$MAPPING" ${MIN_GAIN:+--min-gain $MIN_GAIN} ${COMPARE_ARGS:-} --out "outputs/eval/compare_${name}.json"
if [ -n "${REF:-}" ]; then
  ref=$(arm "$REF")
  echo "== reported, not part of the rule: $ref's fusion against $name's"
  python scripts/compare_arms.py --a $(annos "$REF") --b $(annos "$PAIRS") --modality fusion --mapping "$MAPPING" \
      --out "outputs/eval/compare_${name}_vs_${ref}.json"
  echo "== reported, not part of the rule: $ref's fusion against LiDAR-only"
  python scripts/compare_arms.py --a $(annos "$REF") --b $(annos "$REF") --modality-a lidar_only --modality-b fusion \
      --mapping "$MAPPING" --out "outputs/eval/compare_${ref}_plain.json"
fi
