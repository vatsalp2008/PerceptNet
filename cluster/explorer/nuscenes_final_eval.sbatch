#!/bin/bash
# A nuScenes model's one logged evaluation on nuScenes val (ADR-009, ADR-013): our metric (AP per class,
# the five TP errors, NDS, night and rain), a global-frame submission, and the official devkit on it.
#   RUN=N1-pp-nus-train-s0 REASON="<which final model, and why>" sbatch -A <account> \
#     cluster/explorer/nuscenes_final_eval.sbatch
# Run it only after the model's gate passed on dev (plan N1). The run must be finished (DONE); it is
# scored with its own config.yaml. --split nuscenes_val is explicit: final runs validate on dev while
# they train. Env: NUSCENES_ROOT (default /scratch/$USER/nuscenes_trainval), DEVKIT_ENV (a venv with
# nuscenes-devkit; default /scratch/$USER/devkit_env), OUT (default outputs/eval).
#SBATCH --job-name=pn_nus_final
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
R=$RUNS/${RUN:?RUN}
[ -f "$R/DONE" ] || { echo "$R has not finished" >&2; exit 1; }
NUSC=${NUSCENES_ROOT:-/scratch/$USER/nuscenes_trainval}
OUT=${OUT:-outputs/eval}
SUB=$OUT/${RUN}_nuscenes_val_submission
python scripts/evaluate_nuscenes_native.py --config "$R/config.yaml" --checkpoint "$R/pointpillars.pth" \
    --split nuscenes_val --data-root "$NUSC" --workers 5 --out "$OUT/${RUN}_nuscenes_val.json" \
    --submission-dir "$SUB" --final --reason "${REASON:?set REASON (ADR-009)}"
# the official devkit on the same detections; exits non-zero if it disagrees with ours.json
"${DEVKIT_ENV:-/scratch/$USER/devkit_env}/bin/python" scripts/nuscenes_devkit_eval.py --root "$NUSC" --out-dir "$SUB"
