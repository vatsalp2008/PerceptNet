#!/bin/bash
# Module 6: PyTorch CPU/GPU vs TensorRT FP32/FP16/INT8 latency + val AP (spec table).
#   sbatch -A <account> -p courses-gpu --gres=gpu:<type>:1 cluster/explorer/benchmark.sbatch
# Env: LIDAR_RUN (default pointpillars), EVAL_FRAMES (0 = full val), EXTRA.
#SBATCH --job-name=pn_bench
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
# the full-pipeline stage timing needs a finished fusion head
PIPE=()
[ -f "$RUNS/${FUSION_RUN:-fusion}/DONE" ] && PIPE=(--pipeline --fusion-checkpoint "$RUNS/${FUSION_RUN:-fusion}/fusion_head.pth")
python scripts/benchmark.py --data-root "$DATA_ROOT" \
    --lidar-checkpoint "$RUNS/${LIDAR_RUN:-pointpillars}/pointpillars.pth" \
    --eval-frames "${EVAL_FRAMES:-0}" --engine-dir "$RUNS/trt_$GPU" \
    --out "outputs/benchmark/benchmark_$GPU.json" "${PIPE[@]}" ${EXTRA:-}
