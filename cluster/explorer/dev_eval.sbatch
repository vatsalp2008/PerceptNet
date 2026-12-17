#!/bin/bash
# Score finished experiment runs on dev, each with its own config.yaml, and keep the per-frame
# annotations for scripts/compare_arms.py (paired drive-level bootstrap, ADR-009). Then, given
# arms, compare them.
#   EVAL_RUNS="B1-pp-p0-core-s0 B1-pp-p0-core-s1 B1-pp-p1-core-s0 B1-pp-p1-core-s1" \
#   COMPARE="B1-pp-p0-core-s0,B1-pp-p0-core-s1 B1-pp-p1-core-s0,B1-pp-p1-core-s1" MIN_GAIN=mAP=1.0 \
#     sbatch -A <account> -p sharing --gres=gpu:1 -t 00:58:00 cluster/explorer/dev_eval.sbatch
# Runs evaluated before are skipped (<run>/dev_annos.pkl). Env: MAPPING (devkit mapping dir),
# COMPARE_ARGS (more compare_arms.py options, e.g. A8's --max-drop ... --no-map-interval).
# A painted run (box painting, plan A8) is also scored with the camera off (every paint column zero,
# <run>/dev_annos_nopaint.pkl). ROBUST=1 adds the robustness scenarios on dev (camera off, 50% of the
# points dropped, both), for A8's rule 4.
#SBATCH --job-name=pn_dev_eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set -euo pipefail
painted() { python -c "import sys, yaml; sys.exit(0 if (yaml.safe_load(open('$1')).get('painting') or {}).get('enabled') else 1)"; }
for run in ${EVAL_RUNS:?list the runs}; do
  d=$RUNS/$run
  if [ ! -f "$d/DONE" ]; then echo "$run: not finished, skipped"; continue; fi
  if [ -f "$d/dev_annos.pkl" ]; then echo "$run: evaluated before"; else
    python scripts/evaluate.py --lidar-config "$d/config.yaml" --lidar-checkpoint "$d/pointpillars.pth" \
        --data-root "$DATA_ROOT" --split dev --modalities lidar_only --save-annos "$d/dev_annos.pkl" \
        --out "outputs/eval/dev_$run.json" | tail -n 4
  fi
  if painted "$d/config.yaml" && [ ! -f "$d/dev_annos_nopaint.pkl" ]; then
    python scripts/evaluate.py --lidar-config "$d/config.yaml" --lidar-checkpoint "$d/pointpillars.pth" \
        --data-root "$DATA_ROOT" --split dev --modalities lidar_only --no-paint \
        --save-annos "$d/dev_annos_nopaint.pkl" --out "outputs/eval/dev_${run}_nopaint.json" | tail -n 4
  fi
  if [ -n "${ROBUST:-}" ] && [ ! -f "outputs/robustness/dev_$run.json" ]; then
    python scripts/robustness.py --lidar-config "$d/config.yaml" --lidar-checkpoint "$d/pointpillars.pth" \
        --data-root "$DATA_ROOT" --split dev --out "dev_$run" \
        --scenarios full camera_dropout lidar_drop_50 camera_dropout+lidar_drop_50 | tail -n 8
  fi
done
if [ -n "${COMPARE:-}" ]; then
  read -r A B <<< "$COMPARE"
  pkl() { local out=(); IFS=, read -ra runs <<< "$1"; for r in "${runs[@]}"; do out+=("$RUNS/$r/dev_annos.pkl"); done; echo "${out[@]}"; }
  name=$(echo "$B" | cut -d, -f1)
  python scripts/compare_arms.py --a $(pkl "$A") --b $(pkl "$B") \
      --mapping "${MAPPING:-/scratch/$USER/kitti_devkit/devkit/mapping}" ${MIN_GAIN:+--min-gain $MIN_GAIN} ${COMPARE_ARGS:-} \
      --out "outputs/eval/compare_${name%-s*}.json"
fi
