#!/bin/bash
# The experiment arms of ADR-009 (experiments/hypotheses.md), each submitted as a named training run
# through launch.sh, so one file says exactly what every arm changed.
#
#   cluster/explorer/experiments.sh <arm> <seed> -A <account> [more sbatch args, e.g. --dependency=...]
#   cluster/explorer/experiments.sh prep -A <account>     # data the arms need (CPU job, run first)
#   cluster/explorer/experiments.sh rings -A <account>    # laser rings in the v2 databases (for p4)
#
# Arms (PointPillars, the spec's geometry unless noted; *_core arms train on train_core and
# validate on dev):
#   p0  current recipe, point dropout off (the baseline)
#   p1  p0 + the recipe-parity bundle (ADR-002): GT sampling always draws its candidates and drops
#       colliding pairs, pasted objects on the frame's road plane, GT database v2 (full scans, +1 px
#       difficulty), PFN BatchNorm over the batch, per-frame loss normalization, shuffled points
#   b2  p1's recipe with OpenPCDet's geometry, full train split, validated on val (a logged
#       diagnostic: does the code reach the reference model's accuracy?)
#   p3  p1 + point dropout (half the scenes, up to 60% of points) with over-thinned objects
#       turned into ignore regions ("PD-safe")
#   p4  p3 + beam simulation on a quarter of the scenes (32 / 21 of 64 rings; plan A5)
# Runs land in $RUNS/<run> with run = <phase>-pp-<arm>-<split>-s<seed> (phase B1, or B3 for p3 / p4).
set -euo pipefail
cd "$(dirname "$0")/../.."
ARM=${1:?arm: prep, rings, p0, p1, p3, p4 or b2}; shift

if [ "$ARM" = prep ]; then
  # GT databases (train_core v1 for p0; train_core v2 and full-train v2 for p1 / b2 / final models)
  # and the road-plane cache, built in parallel on one CPU node.
  sbatch -p courses -c 4 --mem=24G -t 03:00:00 -J pn_prep -o logs/pn_prep_%j.out "$@" --wrap '
    source cluster/explorer/common.sh
    python scripts/create_gt_database.py --data-root "$DATA_ROOT" --split train_core > logs/prep_db_core.log 2>&1 &
    python scripts/create_gt_database.py --data-root "$DATA_ROOT" --split train_core --v2 > logs/prep_db_core_v2.log 2>&1 &
    python scripts/create_gt_database.py --data-root "$DATA_ROOT" --split train --v2 > logs/prep_db_train_v2.log 2>&1 &
    python scripts/estimate_road_planes.py --data-root "$DATA_ROOT" > logs/prep_planes.log 2>&1 &
    wait
    tail -n 4 logs/prep_db_core.log logs/prep_db_core_v2.log logs/prep_db_train_v2.log logs/prep_planes.log'
  exit 0
fi
if [ "$ARM" = rings ]; then
  # laser rings of every database object, from the scans' order (perceptnet/data/lidar_rings.py)
  sbatch -p courses -c 2 --mem=12G -t 03:00:00 -J pn_rings -o logs/pn_rings_%j.out "$@" --wrap '
    source cluster/explorer/common.sh
    python scripts/create_gt_database.py --data-root "$DATA_ROOT" --split train_core --v2 --add-rings > logs/rings_core_v2.log 2>&1 &
    python scripts/create_gt_database.py --data-root "$DATA_ROOT" --split train --v2 --add-rings > logs/rings_train_v2.log 2>&1 &
    wait
    tail -n 2 logs/rings_core_v2.log logs/rings_train_v2.log'
  exit 0
fi

SEED=${1:?seed}; shift
CORE=(dataset.train_split=train_core dataset.val_split=dev)
P0=(augmentation.point_dropout_prob=0)
BUNDLE=(augmentation.gt_sampling.limit_whole_scene=false augmentation.gt_sampling.collision=drop_both
        augmentation.gt_sampling.use_road_plane=true augmentation.shuffle_points=true
        model.pfn_batch_norm=batch loss.normalize=frame)
PDSAFE=(augmentation.point_dropout_prob=0.5 augmentation.point_dropout_max=0.6 augmentation.point_dropout_safe=true)
BEAMS=(augmentation.beam_sim.prob=0.25)
CONFIG=configs/kitti_pointpillars.yaml
case $ARM in
  p0) SPLIT=core; SETS=("${CORE[@]}" "${P0[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core.pkl) ;;
  p1) SPLIT=core; SETS=("${CORE[@]}" "${P0[@]}" "${BUNDLE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl) ;;
  p3) SPLIT=core; SETS=("${CORE[@]}" "${BUNDLE[@]}" "${PDSAFE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl) ;;
  p4) SPLIT=core; SETS=("${CORE[@]}" "${BUNDLE[@]}" "${PDSAFE[@]}" "${BEAMS[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl) ;;
  b2) SPLIT=train; CONFIG=configs/diagnostics/openpcdet_geometry.yaml
      SETS=("${BUNDLE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_v2.pkl) ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
PHASE=B1; case $ARM in p3|p4) PHASE=B3 ;; esac     # b2 kept the B1 prefix of its first submission
RUN=$PHASE-pp-$ARM-$SPLIT-s$SEED
export RUN EXTRA="--seed $SEED --config $CONFIG --set ${SETS[*]}"
echo "$RUN: $EXTRA"
bash cluster/explorer/launch.sh cluster/explorer/train_lidar.sbatch -J "pn_${ARM}s${SEED}" "$@"
