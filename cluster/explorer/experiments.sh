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
#   c1  CenterPillar (configs/kitti_centerpillar.yaml, plan A2) with p1's data recipe, the arm it is
#       compared with (gate C3: two seeds, 80 epochs)
#   c1s c1 for 20 epochs, one seed (gate C2: does it train at all)
#   c3  CenterPillar with p3's data recipe (PD-safe point dropout; thinned objects become ignore
#       regions of its heatmaps), for when p3 is the chosen PointPillars recipe
#   h0  fusion head, current recipe, on LIDAR_RUN (default the P1 train_core model) and the YOLO
#       fine-tuned on train_core (plan A3)
#   h1  h0 + point dropout in the head's training scans, jitter only from boxes with >= 5 points
#   h1p3 h1 on p3's train_core model of the same seed (the recipe chosen in B3)
#   f3  the final PointPillars: p3's recipe on the full train split, seed 0. Its in-training
#       validation runs on dev, which it trained on (a progress signal only): val is scored once,
#       by scripts/evaluate.py --final, and logged
#   fh  the final fusion head: h1's recipe on f3's model of the same seed and the YOLO v8m
#       fine-tuned on the full train split, its last epoch (its best.pt was picked on val)
#   cam_f <core|train>  A6: a YOLO v8m fine-tuned on each fold of train_core (or train), as the
#       others (100 epochs, last epoch, Ultralytics watching dev); scripts/make_folds.py makes the folds
#   x1  A6: h1p3 with cross-fitted camera features (each training frame from the other fold's camera),
#       the train_core YOLO for validation and test; run A6-fh-x1p3-core-s<seed>
#   fx  A6's final head: x1's recipe on f3's model, train's fold cameras, the full-train YOLO at test;
#       run F2-fh-x1-train-s<seed>
#   x7  A7: x1's recipe with a fresh head seed on the P3 model of seed <seed> % 2 (only seeds 0 and 1
#       exist); run A7-fh-x1p3-core-s<seed>
#   paint <core|train|val>  A8: 2D detection caches for box painting ($DATA_ROOT/detections_2d/), one GPU
#       job: core = train_core cross-fitted with A6's fold cameras + dev by the train_core camera; train =
#       train cross-fitted with the train-fold cameras; val = val by v1.2.0's camera (only once A8 is
#       adopted on dev)
#   a8  A8: p3 with box painting (the camera's per-class 2D box scores on the points, 20% paint dropout);
#       run A8-pp-paint-core-s<seed>
#   f8  A8's final model: f3 with box painting, train cross-fitted, val by v1.2.0's camera;
#       run F2-pp-paint-train-s<seed>
#   a10 A10: p3 with box painting, the pedestrian channel only and 50% paint dropout (fresh seeds 2 and 3);
#       run A10-pp-paintped-core-s<seed>
#   n1 / n1f  N1 (ADR-013): the nuScenes PointPillars (configs/nuscenes_pointpillars.yaml) on train_core,
#       validated on dev (n1), or on the full train split (n1f, the final model; dev for progress only);
#       runs N1-pp-nus-core-s<seed> / N1-pp-nus-train-s<seed>, data from /scratch/$USER/nuscenes_trainval
#   a9  A9: h1p3 with the IoU score target (the head's score predicts the box's overlap with the object);
#       run A9-fh-iou-core-s<seed>; scored on dev by head_dev_eval.sbatch
# Runs land in $RUNS/<run> with run = <phase>-<model>-<arm>-<split>-s<seed>: phase B1, B3 for p3 / p4,
# A2 for the CenterPillar arms (model cp; pp otherwise), A3 for the fusion heads (model fh), F1 for
# the final models (fh's run is F1-fh-h1-train-s<seed>: the h1 recipe).
set -euo pipefail
cd "$(dirname "$0")/../.."
ARM=${1:?arm: prep, rings, cam_f, paint, p0, p1, p3, p4, b2, c1, c1s, c3, h0, h1, h1p3, x1, x7, a8, a9, a10, n1, n1f, f3, f8, fh or fx}; shift

if [ "$ARM" = cam_f ]; then
  WHICH=${1:?cam_f needs core or train}; shift
  SPLIT=$([ "$WHICH" = core ] && echo train_core || echo train)
  TAG=$([ "$WHICH" = core ] && echo _core || echo "")
  for k in 0 1; do
    # a V100 (32 GB): YOLO v8m at 1248 px, batch 16 runs out of memory on the 12 GB P100s
    TRAIN_SPLIT=${SPLIT}_fold$k VAL_SPLIT=dev NAME=kitti_yolov8m${TAG}_f$k \
        sbatch -J "pn_cam${TAG}_f$k" --gres=gpu:v100-sxm2:1 "$@" cluster/explorer/train_camera.sbatch
  done
  exit 0
fi

if [ "$ARM" = paint ]; then
  WHICH=${1:?paint needs core, train or val}; shift
  R=${RUNS:-/scratch/$USER/perceptnet_runs}
  C=$R/camera
  case $WHICH in
    core) CMDS="python scripts/cache_detections_2d.py --data-root \$DATA_ROOT --split train_core \
            --camera-folds $C/kitti_yolov8m_core_f0/weights/last.pt $C/kitti_yolov8m_core_f1/weights/last.pt \
            --fold-splits train_core_fold0 train_core_fold1 --out \$DATA_ROOT/detections_2d/train_core_xfit.npz
          python scripts/cache_detections_2d.py --data-root \$DATA_ROOT --split dev \
            --camera $C/kitti_yolov8m_core/weights/last.pt --camera-split train_core \
            --out \$DATA_ROOT/detections_2d/dev_core.npz" ;;
    train) CMDS="python scripts/cache_detections_2d.py --data-root \$DATA_ROOT --split train \
            --camera-folds $C/kitti_yolov8m_f0/weights/last.pt $C/kitti_yolov8m_f1/weights/last.pt \
            --fold-splits train_fold0 train_fold1 --out \$DATA_ROOT/detections_2d/train_xfit.npz" ;;
    val) CMDS="python scripts/cache_detections_2d.py --data-root \$DATA_ROOT --split val \
            --camera $C/kitti_yolov8m/weights/last.pt --camera-split train \
            --out \$DATA_ROOT/detections_2d/val_v12.npz" ;;
    *) echo "paint: core, train or val" >&2; exit 2 ;;
  esac
  sbatch -p courses-gpu --gres=gpu:1 -c 6 --mem=24G -t 01:30:00 -J "pn_paint_$WHICH" -o "logs/pn_paint_${WHICH}_%j.out" "$@" \
    --wrap "source cluster/explorer/common.sh
          $CMDS"
  exit 0
fi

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
  sbatch -p courses -c 2 --mem=32G -t 03:00:00 -J pn_rings -o logs/pn_rings_%j.out "$@" --wrap '
    source cluster/explorer/common.sh
    python scripts/create_gt_database.py --data-root "$DATA_ROOT" --split train_core --v2 --add-rings > logs/rings_core_v2.log 2>&1 &
    python scripts/create_gt_database.py --data-root "$DATA_ROOT" --split train --v2 --add-rings > logs/rings_train_v2.log 2>&1 &
    wait
    tail -n 2 logs/rings_core_v2.log logs/rings_train_v2.log'
  exit 0
fi

SEED=${1:?seed}; shift
if [ "$ARM" = h0 ] || [ "$ARM" = h1 ] || [ "$ARM" = h1p3 ] || [ "$ARM" = fh ] || [ "$ARM" = x1 ] || [ "$ARM" = x7 ] || [ "$ARM" = fx ] \
    || [ "$ARM" = a9 ]; then
  R=${RUNS:-/scratch/$USER/perceptnet_runs}
  RUN=A3-fh-$ARM-core-s$SEED
  FOLDS=""
  [ "$ARM" = h1p3 ] && LIDAR_RUN=B3-pp-p3-core-s$SEED
  if [ "$ARM" = a9 ]; then LIDAR_RUN=B3-pp-p3-core-s$SEED; RUN=A9-fh-iou-core-s$SEED; fi
  if [ "$ARM" = x1 ] || [ "$ARM" = x7 ]; then
    LIDAR_RUN=B3-pp-p3-core-s$SEED
    RUN=A6-fh-x1p3-core-s$SEED
    if [ "$ARM" = x7 ]; then LIDAR_RUN=B3-pp-p3-core-s$((SEED % 2)); RUN=A7-fh-x1p3-core-s$SEED; fi
    FOLDS="--camera-folds $R/camera/kitti_yolov8m_core_f0/weights/last.pt $R/camera/kitti_yolov8m_core_f1/weights/last.pt"
    FOLDS+=" --fold-splits train_core_fold0 train_core_fold1"
  fi
  if [ "$ARM" = fx ]; then
    LIDAR_RUN=F1-pp-f3-train-s$SEED
    CAMERA_WEIGHTS=${CAMERA_WEIGHTS:-$R/camera/kitti_yolov8m/weights/last.pt}
    RUN=F2-fh-x1-train-s$SEED
    FOLDS="--camera-folds $R/camera/kitti_yolov8m_f0/weights/last.pt $R/camera/kitti_yolov8m_f1/weights/last.pt"
    FOLDS+=" --fold-splits train_fold0 train_fold1"
  fi
  if [ "$ARM" = fh ]; then
    LIDAR_RUN=F1-pp-f3-train-s$SEED
    CAMERA_WEIGHTS=${CAMERA_WEIGHTS:-$R/camera/kitti_yolov8m/weights/last.pt}
    RUN=F1-fh-h1-train-s$SEED
  fi
  export RUN LIDAR_RUN=${LIDAR_RUN:-B1-pp-p1-core-s0}
  export CAMERA_WEIGHTS=${CAMERA_WEIGHTS:-$R/camera/kitti_yolov8m_core/weights/last.pt}
  export EXTRA="--lidar-config $R/$LIDAR_RUN/config.yaml --seed $SEED"
  # configs/fusion.yaml is H1's recipe (v1.2's head); H0 is v1.0.0's
  [ "$ARM" = h0 ] && EXTRA+=" --set train.point_dropout_prob=0 targets.jitter_min_points=0"
  [ "$ARM" = a9 ] && EXTRA+=" --set targets.score_target=iou"
  [ -n "$FOLDS" ] && EXTRA+=" $FOLDS"
  echo "$RUN: $EXTRA (LiDAR $LIDAR_RUN, camera $CAMERA_WEIGHTS)"
  exec bash cluster/explorer/launch.sh cluster/explorer/train_fusion.sbatch -J "pn_fus_${ARM}s${SEED}" "$@"
fi
CORE=(dataset.train_split=train_core dataset.val_split=dev)
P0=(augmentation.point_dropout_prob=0)
BUNDLE=(augmentation.gt_sampling.limit_whole_scene=false augmentation.gt_sampling.collision=drop_both
        augmentation.gt_sampling.use_road_plane=true augmentation.shuffle_points=true
        model.pfn_batch_norm=batch loss.normalize=frame)
PDSAFE=(augmentation.point_dropout_prob=0.5 augmentation.point_dropout_max=0.6 augmentation.point_dropout_safe=true)
BEAMS=(augmentation.beam_sim.prob=0.25)
# box painting (A8): + adds the section to v1.0.0's recipe, which predates it
paint() { echo "+painting.enabled=true +painting.train_cache=detections_2d/$1.npz +painting.eval_cache=detections_2d/$2.npz
                +painting.min_score=0.1 +painting.dropout=0.2 model.num_point_features=7"; }
# A10: the pedestrian channel only, half the training frames unpainted
paint_ped() { echo "+painting.enabled=true +painting.train_cache=detections_2d/$1.npz +painting.eval_cache=detections_2d/$2.npz
                    +painting.min_score=0.1 +painting.dropout=0.5 +painting.channels=Pedestrian model.num_point_features=5"; }
CONFIG=configs/archive/kitti_pointpillars_v1.yaml   # the arms' overrides apply to v1.0.0's recipe
case $ARM in
  p0) SPLIT=core; SETS=("${CORE[@]}" "${P0[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core.pkl) ;;
  p1) SPLIT=core; SETS=("${CORE[@]}" "${P0[@]}" "${BUNDLE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl) ;;
  p3) SPLIT=core; SETS=("${CORE[@]}" "${BUNDLE[@]}" "${PDSAFE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl) ;;
  p4) SPLIT=core; SETS=("${CORE[@]}" "${BUNDLE[@]}" "${PDSAFE[@]}" "${BEAMS[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl) ;;
  c1|c1s) SPLIT=core; CONFIG=configs/kitti_centerpillar.yaml
      # p1's data recipe (its loss and PFN settings belong to the anchor model or are in the config)
      SETS=("${CORE[@]}" "${P0[@]}" "${BUNDLE[@]:0:4}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl)
      [ "$ARM" = c1s ] && SETS+=(train.epochs=20) ;;
  a8) SPLIT=core; SETS=("${CORE[@]}" "${BUNDLE[@]}" "${PDSAFE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl
                         $(paint train_core_xfit dev_core)) ;;
  a10) SPLIT=core; SETS=("${CORE[@]}" "${BUNDLE[@]}" "${PDSAFE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl
                          $(paint_ped train_core_xfit dev_core)) ;;
  n1|n1f) CONFIG=configs/nuscenes_pointpillars.yaml
      export DATA_ROOT=/scratch/$USER/nuscenes_trainval SHARING_TYPES=${SHARING_TYPES:-h200 h100 a100 l40s}
      if [ "$ARM" = n1 ]; then SPLIT=core; SETS=(dataset.train_split=nuscenes_train_core dataset.val_split=nuscenes_dev)
      else SPLIT=train; SETS=(dataset.train_split=nuscenes_train dataset.val_split=nuscenes_dev); fi ;;
  f3) SPLIT=train; SETS=(dataset.train_split=train dataset.val_split=dev "${BUNDLE[@]}" "${PDSAFE[@]}"
                         augmentation.gt_sampling.db_info=kitti_dbinfos_train_v2.pkl) ;;
  # in-training validation on dev, which it trains on (progress only), painted cross-fitted like the rest of train
  f8) SPLIT=train; SETS=(dataset.train_split=train dataset.val_split=dev "${BUNDLE[@]}" "${PDSAFE[@]}"
                         augmentation.gt_sampling.db_info=kitti_dbinfos_train_v2.pkl $(paint train_xfit train_xfit)) ;;
  c3) SPLIT=core; CONFIG=configs/kitti_centerpillar.yaml
      SETS=("${CORE[@]}" "${BUNDLE[@]:0:4}" "${PDSAFE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_core_v2.pkl) ;;
  b2) SPLIT=train; CONFIG=configs/diagnostics/openpcdet_geometry.yaml
      SETS=("${BUNDLE[@]}" augmentation.gt_sampling.db_info=kitti_dbinfos_train_v2.pkl) ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
PHASE=B1; MODEL=pp; RECIPE=$ARM
case $ARM in p3|p4) PHASE=B3 ;; c1|c1s|c3) PHASE=A2; MODEL=cp ;; f3) PHASE=F1 ;;
             a8) PHASE=A8; RECIPE=paint ;; a10) PHASE=A10; RECIPE=paintped ;; n1|n1f) PHASE=N1; RECIPE=nus ;; f8) PHASE=F2; RECIPE=paint ;; esac   # b2 kept the B1 prefix of its first submission
RUN=$PHASE-$MODEL-$RECIPE-$SPLIT-s$SEED
export RUN EXTRA="--seed $SEED --config $CONFIG --set ${SETS[*]}"
echo "$RUN: $EXTRA"
bash cluster/explorer/launch.sh cluster/explorer/train_lidar.sbatch -J "pn_${ARM}s${SEED}" "$@"
