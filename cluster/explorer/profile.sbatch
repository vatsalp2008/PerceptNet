#!/bin/bash
# Where the ROS node's time goes, measured without ROS (scripts/benchmark.py --node): a KITTI
# tracking drive through the node's per-scan code with the TensorRT FP16 engines, as the
# A5000 replay in the README ran it. Three runs:
#   1. stage times as deployed (debug image on), three passes over the drive;
#   2. the same without the debug image;
#   3. with profiling on: the model's own stages, host and GPU time.
# Then an Nsight Systems timeline with NVTX ranges per stage, if the module loads.
#   sbatch -A <account> cluster/explorer/profile.sbatch
# Env: SEQ (default 0015), TRACK_ROOT, LIDAR_CKPT / FUSION_CKPT (default: the released weights in
#      checkpoints/, `make weights`), ENGINES (default $RUNS/trt_<GPU>; built if missing), PASSES,
#      TAG (suffix of the result files, e.g. for a run with other thread settings), NSYS=0 to skip Nsight.
#SBATCH --job-name=pn_profile
#SBATCH --partition=sharing
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:58:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set -euo pipefail
SEQ=${SEQ:-0015}
TRACK_ROOT=${TRACK_ROOT:-/scratch/$USER/kitti_tracking}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
ENGINES=${ENGINES:-$RUNS/trt_$GPU}
LIDAR=${LIDAR_CKPT:-checkpoints/pointpillars/pointpillars.pth}
FUSION=${FUSION_CKPT:-checkpoints/fusion/fusion_head.pth}
OUT=outputs/benchmark/node_${SEQ}_${GPU}${TAG:+_$TAG}
mkdir -p outputs/benchmark
# engines are reused only if they were built from these weights
python scripts/build_engines.py --lidar-checkpoint "$LIDAR" --fusion-checkpoint "$FUSION" --engine-dir "$ENGINES"
ARGS=(--node --tracking-root "$TRACK_ROOT" --seq "$SEQ" --lidar-checkpoint "$LIDAR" --fusion-checkpoint "$FUSION"
      --lidar-engine "$ENGINES/pointpillars_fp16.trt" --camera-engine "$ENGINES/yolo_neck_fp16.trt")
python scripts/benchmark.py "${ARGS[@]}" --passes "${PASSES:-3}" --out "${OUT}.json"
python scripts/benchmark.py "${ARGS[@]}" --passes 1 --no-debug-image --out "${OUT}_no_debug.json"
python scripts/benchmark.py "${ARGS[@]}" --passes 1 --profile --out "${OUT}_profile.json"
if [ "${NSYS:-1}" = 1 ] && module load Nsight/2024.7.1 >/dev/null 2>&1 && command -v nsys >/dev/null; then
  nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true -o "${OUT}" \
      python scripts/benchmark.py "${ARGS[@]}" --passes 1 --max-frames 150 --profile --out "${OUT}_nsys.json" >/dev/null
  nsys stats --report nvtx_sum --report cuda_gpu_kern_sum --report cuda_api_sum --format csv \
      --output "${OUT}_nsys" "${OUT}.nsys-rep" >/dev/null || true
  ls -la "${OUT}"*
else
  echo "Nsight Systems not available: the NVTX timeline is skipped"
fi
