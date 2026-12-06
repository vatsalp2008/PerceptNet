#!/bin/bash
# Score finished experiment runs on dev, each with its own config.yaml, and keep the per-frame
# annotations for scripts/compare_arms.py (paired drive-level bootstrap, ADR-009). Then, given
# arms, compare them.
#   EVAL_RUNS="B1-pp-p0-core-s0 B1-pp-p0-core-s1 B1-pp-p1-core-s0 B1-pp-p1-core-s1" \
#   COMPARE="B1-pp-p0-core-s0,B1-pp-p0-core-s1 B1-pp-p1-core-s0,B1-pp-p1-core-s1" MIN_GAIN=mAP=1.0 \
#     sbatch -A <account> -p sharing --gres=gpu:1 -t 00:58:00 cluster/explorer/dev_eval.sbatch
# Runs evaluated before are skipped (<run>/dev_annos.pkl). Env: MAPPING (devkit mapping dir).
#SBATCH --job-name=pn_dev_eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set -euo pipefail
for run in ${EVAL_RUNS:?list the runs}; do
  d=$RUNS/$run
  if [ ! -f "$d/DONE" ]; then echo "$run: not finished, skipped"; continue; fi
  if [ -f "$d/dev_annos.pkl" ]; then echo "$run: evaluated before"; continue; fi
  python scripts/evaluate.py --lidar-config "$d/config.yaml" --lidar-checkpoint "$d/pointpillars.pth" \
      --data-root "$DATA_ROOT" --split dev --modalities lidar_only --save-annos "$d/dev_annos.pkl" \
      --out "outputs/eval/dev_$run.json" | tail -n 4
done
if [ -n "${COMPARE:-}" ]; then
  read -r A B <<< "$COMPARE"
  pkl() { local out=(); IFS=, read -ra runs <<< "$1"; for r in "${runs[@]}"; do out+=("$RUNS/$r/dev_annos.pkl"); done; echo "${out[@]}"; }
  name=$(echo "$B" | cut -d, -f1)
  python scripts/compare_arms.py --a $(pkl "$A") --b $(pkl "$B") \
      --mapping "${MAPPING:-/scratch/$USER/kitti_devkit/devkit/mapping}" ${MIN_GAIN:+--min-gain $MIN_GAIN} \
      --out "outputs/eval/compare_${name%-s*}.json"
fi
