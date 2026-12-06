#!/bin/bash
# TensorRT plugin feasibility spike (plan P3.0): build the plugin library, then run
# scripts/trt_plugin_spike.py in the cluster venv and in the ROS 2 image.
#   STEP=build sbatch -A <account> -p courses -c 4 --mem=8G -t 00:30:00 cluster/explorer/plugin_spike.sbatch
#   STEP=test  sbatch -A <account> -p sharing --gres=gpu:a5000:1 -t 00:30:00 cluster/explorer/plugin_spike.sbatch
#   STEP=parity [PLUGIN="pillarize pfn_scatter postprocess"] [KITTI_SPLIT=val] sbatch ... (GPU): rebuild,
#     then scripts/plugin_parity.py for each plugin (KITTI_SPLIT: also every frame of that split)
# TensorRT 11 needs compute capability 7.5+ (not the V100s). Env: SIF (the ROS image), CUDA_MODULE.
#SBATCH --job-name=pn_plugin
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
source cluster/explorer/common.sh
set -euo pipefail
case ${STEP:?set STEP=build, test or parity} in
  build)
    source /etc/profile.d/modules.sh
    module load "${CUDA_MODULE:-cuda/12.3.0}"
    bash csrc/trt_plugins/build.sh
    nm -D --defined-only build/trt_plugins/libperceptnet_trt_plugins.so | grep -E " (getCreators|setLoggerFinder)$"
    ldd build/trt_plugins/libperceptnet_trt_plugins.so ;;
  parity)
    source /etc/profile.d/modules.sh
    module load "${CUDA_MODULE:-cuda/12.3.0}"
    bash csrc/trt_plugins/build.sh
    status=0
    for plugin in ${PLUGIN:-pillarize pfn_scatter postprocess}; do
      echo "== $plugin"
      python scripts/plugin_parity.py "$plugin" --tracking-root "${TRACK_ROOT:-/scratch/$USER/kitti_tracking}" \
          ${KITTI_SPLIT:+--kitti-root "$DATA_ROOT" --split "$KITTI_SPLIT"} || status=1
    done
    exit $status ;;
  test)
    echo "== cluster venv"
    python scripts/trt_plugin_spike.py
    SIF=${SIF:-/scratch/$USER/containers/perceptnet_ros2_cuda.sif}
    echo "== ROS 2 image ($(basename "$SIF"))"
    apptainer exec --nv --bind /scratch --pwd "$REPO" "$SIF" python3 scripts/trt_plugin_spike.py ;;
  *) echo "unknown STEP $STEP" >&2; exit 2 ;;
esac
