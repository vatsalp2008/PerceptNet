#!/bin/bash
# Submit a PerceptNet job on the fastest GPU that is free *and* not needed by other work.
#
#   cluster/explorer/launch.sh <job.sbatch> -A <account> [more sbatch args]
#   DRY_RUN=1 cluster/explorer/launch.sh ...     # print the decision only
#
# Policy (the general `gpu` partitions belong to higher-priority projects first):
#   1. H200, then A100 on `gpu` -- only if none of this user's other jobs are pending on
#      gpu/gpu-short (they keep priority) and a per-user slot is free. Such segments are
#      short (3 h) and --nice'd, so any job submitted later waits at most one segment.
#   2. otherwise the fastest free GPU on `sharing` faster than a V100 (H200, H100, A100, L40S,
#      L40, A6000), in 1 h segments; training may hold at most SHARING_TRAIN_SLOTS of the
#      partition's two per-user slots, so profiling jobs on its A5000s are never locked out
#      (a pending profiling job also counts against the two, so it gets the next free slot).
#   3. otherwise V100, then P100 on `courses-gpu` (8 h segments), if a per-user slot is free
#      there (`sbatch --test-only` ignores per-user limits, so without a slot a typed request
#      would only wait in the queue and then start on the slower type it named).
#   4. nothing free: queue on `courses-gpu`, any GPU.
# "Free" means Slurm itself expects the job to start within START_SLACK_MIN minutes
# (`sbatch --test-only`): an idle GPU is not enough, since a nice'd job on a busy
# partition can sit behind a long queue of higher-priority jobs.
# Training jobs stop cleanly at an epoch boundary within TIME_BUDGET_MIN and call this
# script again for their next segment, so placement is re-decided every few hours.
set -euo pipefail
JOB=$1; shift
cd "$(dirname "$0")/../.."
GPU_SLOTS=${GPU_SLOTS:-4}            # per-user running-job limit on `gpu` (QOS)
SHARING_TRAIN_SLOTS=${SHARING_TRAIN_SLOTS:-1}   # of `sharing`'s 2 per-user slots (QOS), for training
COURSES_SLOTS=${COURSES_SLOTS:-2}    # per-user running-job limit on `courses-gpu` (QOS)
# `sharing` GPU types tried, fastest first; a run whose epochs take most of an hour on the slower ones
# leaves them out, since 1 h segments must fit a whole epoch (nuScenes: SHARING_TYPES="h200 h100 a100 l40s")
SHARING_TYPES=${SHARING_TYPES:-h200 h100 a100 l40s l40 a6000}
START_SLACK_MIN=${START_SLACK_MIN:-20}
TEST_ARGS=()                         # the caller's sbatch args minus any dependency
for a in "$@"; do [[ $a == --dependency* ]] || TEST_ARGS+=("$a"); done

free_gpus() {  # <partition> <gpu type>: idle GPUs of that type on usable nodes
  sinfo -p "$1" -h -N -O "NodeHost:24,Gres:48,GresUsed:72,StateCompact:16" | awk -v t="$2" '
    $4 ~ /(drain|down|resv|maint|fail|comp)/ { next }
    { if (!match($2, "gpu:" t ":[0-9]+")) next
      split(substr($2, RSTART, RLENGTH), a, ":"); total = a[3]; used = 0
      if (match($3, "gpu:" t ":[0-9]+")) { split(substr($3, RSTART, RLENGTH), b, ":"); used = b[3] }
      if (total > used) free += total - used }
    END { print free + 0 }'
}

unclaimed_gpus() {  # <partition> <gpu type>: free_gpus minus the jobs, anyone's, queued for that
  # type there and waiting only for priority or resources. `sbatch --test-only` does not weigh that
  # queue: it promised an idle H200 that three queued jobs were waiting for, and back-to-back
  # submissions of ours would otherwise all count the same idle GPU.
  local queued
  queued=$(squeue -h -t PD -p "$1" -o "%b|%r" | awk -F'|' -v t="gpu:$2:" \
           'index($1, t) && ($2 == "Priority" || $2 == "Resources")' | wc -l)
  echo $(( $(free_gpus "$1" "$2") - queued ))
}

starts_soon() {  # <placement args...>: does Slurm expect this job to start within the slack?
  local est
  est=$(sbatch --test-only "$@" ${TEST_ARGS[@]+"${TEST_ARGS[@]}"} "$JOB" 2>&1 \
        | sed -n 's/.* to start at \([0-9T:-]*\).*/\1/p' | head -n 1 || true)
  [ -n "$est" ] || return 1
  echo "  $* -> Slurm estimate $est" >&2
  [ $(( $(date -d "$est" +%s) - $(date +%s) )) -le $(( START_SLACK_MIN * 60 )) ]
}

others_waiting=$(squeue -u "$USER" -h -t PD -o "%P %j" | awk '$1 ~ /^gpu(-short)?$/ && $2 !~ /^pn_/' | wc -l)
gpu_running=$(squeue -u "$USER" -h -t R -p gpu -o "%i" | wc -l)
# this user's training segments on `sharing` (running or queued), and all of its jobs there; a
# segment submitting its successor does not count itself (its slot is free once it ends)
self_job=${SLURM_JOB_ID:-none}
sharing_jobs=$(squeue -u "$USER" -h -p sharing -o "%i %j" | awk -v me="$self_job" '$1 != me')
sharing_train=$(printf '%s\n' "$sharing_jobs" | grep -c -E ' pn_(lidar|fus|[pbcf][0-9])' || true)
sharing_all=$(printf '%s\n' "$sharing_jobs" | grep -c . || true)
courses_running=$(squeue -u "$USER" -h -t R -p courses-gpu -o "%i" | awk -v me="$self_job" '$1 != me' | wc -l)

choice=()
if [ "$others_waiting" -eq 0 ] && [ "$gpu_running" -lt "$GPU_SLOTS" ]; then
  for t in h200 a100; do
    try=(-p gpu --gres=gpu:$t:1 --time=03:10:00 --nice=1000 --export=ALL,TIME_BUDGET_MIN=180)
    if [ "$(unclaimed_gpus gpu $t)" -gt 0 ] && starts_soon "${try[@]}"; then
      choice=("${try[@]}")
      break
    fi
  done
fi
if [ ${#choice[@]} -eq 0 ] && [ "$sharing_train" -lt "$SHARING_TRAIN_SLOTS" ] && [ "$sharing_all" -lt 2 ]; then
  for t in $SHARING_TYPES; do
    try=(-p sharing --gres=gpu:$t:1 --time=00:59:00 --export=ALL,TIME_BUDGET_MIN=52)
    if [ "$(unclaimed_gpus sharing $t)" -gt 0 ] && starts_soon "${try[@]}"; then
      choice=("${try[@]}")
      break
    fi
  done
fi
if [ ${#choice[@]} -eq 0 ] && [ "$courses_running" -lt "$COURSES_SLOTS" ]; then
  for t in v100-sxm2 p100; do
    try=(-p courses-gpu --gres=gpu:$t:1 --time=08:00:00 --export=ALL,TIME_BUDGET_MIN=460)
    if [ "$(unclaimed_gpus courses-gpu $t)" -gt 0 ] && starts_soon "${try[@]}"; then
      choice=("${try[@]}")
      break
    fi
  done
fi
[ ${#choice[@]} -eq 0 ] && choice=(-p courses-gpu --gres=gpu:1 --time=08:00:00 --export=ALL,TIME_BUDGET_MIN=460)

echo "placement: others_waiting=$others_waiting gpu_running=$gpu_running sharing_train=$sharing_train courses_running=$courses_running -> ${choice[*]}"
if [ -n "${DRY_RUN:-}" ]; then
  echo sbatch "${choice[@]}" "$@" "$JOB"
else
  sbatch "${choice[@]}" "$@" "$JOB"
fi
