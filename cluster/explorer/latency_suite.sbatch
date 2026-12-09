#!/bin/bash
# The latency suite on one GPU (README's pipeline and node tables, plan P4): the end-to-end engine's
# parity checks (bitwise reproducible, padded, masked loads, no host synchronization), the full
# pipeline with fusion AP on val (a parity check: deployed path against PyTorch, selecting nothing,
# ADR-009), and the ROS node's per-scan work offline on drive 0015, plain and profiled.
#   TAG=p4 sbatch -A <account> -p sharing --gres=gpu:a5000:1 cluster/explorer/latency_suite.sbatch
# Env: TAG (names the outputs), LIDAR_CKPT / FUSION_CKPT (default: the released weights in
# checkpoints/), LIDAR_CONFIG (default: the repository's), CAMERA_WEIGHTS (default: the head's own),
# TRACK_ROOT, ENGINE_DIR (default outputs/trt). The engines are built (or reused, by their sidecars)
# in ENGINE_DIR.
#SBATCH --job-name=pn_latency
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:58:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set +e
TR=${TRACK_ROOT:-/scratch/$USER/kitti_tracking}
L=${LIDAR_CKPT:-checkpoints/pointpillars/pointpillars.pth}
F=${FUSION_CKPT:-checkpoints/fusion/fusion_head.pth}
T=${TAG:?set TAG: it names the outputs}
E=${ENGINE_DIR:-outputs/trt}
LC=(--lidar-config "${LIDAR_CONFIG:-configs/kitti_pointpillars.yaml}")
CAM=(); [ -n "${CAMERA_WEIGHTS:-}" ] && CAM=(--camera-weights "$CAMERA_WEIGHTS")
status=0
echo "== engines"
python scripts/build_engines.py "${LC[@]}" --lidar-checkpoint "$L" --fusion-checkpoint "$F" "${CAM[@]}" \
    --engine-dir "$E" || status=1
echo "== parity: end-to-end engine"
python scripts/plugin_parity.py e2e --checkpoint "$L" --tracking-root "$TR" --engine-dir "$E" || status=1
echo "== pipeline"
python scripts/benchmark.py "${LC[@]}" --lidar-checkpoint "$L" --fusion-checkpoint "$F" "${CAM[@]}" \
    --data-root "$DATA_ROOT" --engine-dir "$E" --backends trt-e2e-fp16 --pipeline \
    --out "outputs/benchmark/benchmark_pipeline_$T.json" || status=1
for prof in "" --profile; do
  echo "== node ${prof:-(plain)}"
  python scripts/benchmark.py --node "${LC[@]}" --tracking-root "$TR" --seq 0015 --lidar-checkpoint "$L" \
      --fusion-checkpoint "$F" "${CAM[@]}" --lidar-engine "$E/pointpillars_e2e_fp16.trt" \
      --camera-engine "$E/yolo_neck_fp16.trt" --no-debug-image $prof \
      --out "outputs/benchmark/node_0015_fusion_$T${prof:+_profile}.json" || status=1
done
exit $status
