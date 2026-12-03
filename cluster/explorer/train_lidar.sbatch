#!/bin/bash
# Train PointPillars on KITTI (train split), validating on val every train.eval_every epochs.
# Submit through the placement script (it picks the fastest GPU that is free and not
# needed by other work):   cluster/explorer/launch.sh cluster/explorer/train_lidar.sbatch -A <account>
# Each segment trains until TIME_BUDGET_MIN, saves, and submits the next segment the same
# way until <RUN>/DONE exists. Resumes from $RUNS/<RUN>/last.pth.
# Env: RUN (default pointpillars), AMP=1 for mixed precision, EXTRA for more args.
#SBATCH --job-name=pn_lidar
#SBATCH --partition=courses-gpu   # default; launch.sh picks the partition/GPU per segment
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
RUN=${RUN:-pointpillars}
python scripts/train_lidar.py --data-root "$DATA_ROOT" --checkpoint-dir "$RUNS/$RUN" --resume auto \
    --workers $((SLURM_CPUS_PER_TASK - 1)) --time-budget-min "${TIME_BUDGET_MIN:-460}" ${AMP:+--amp} ${EXTRA:-}
if [ ! -f "$RUNS/$RUN/DONE" ] && [ -z "${NO_RESUBMIT:-}" ]; then
  bash cluster/explorer/launch.sh cluster/explorer/train_lidar.sbatch -A "$SLURM_JOB_ACCOUNT" -J "$SLURM_JOB_NAME" --dependency=singleton
fi
