#!/bin/bash
# Build the PerceptNet Python environment on a cluster compute node.
#
#   srun -p <cpu-partition> -A <account> --time=01:00:00 --mem=16G -c 4 \
#        bash cluster/explorer/setup_env.sh
#
# Login nodes kill heavy work such as pip installs, hence a short compute job.
# Explorer only ships a Python 3.13 module, while our pinned stack (numpy<2,
# scipy<1.13) has no 3.13 wheels, so uv provides a standalone Python 3.11.
# PyTorch comes from the CUDA 12.6 index: the newest build that still includes
# the P100 (sm_60) kernels as well as the V100/A100 ones.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
export PATH="$HOME/.local/bin:$PATH"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}   # the CUDA torch wheel is ~1 GB; 30 s default times out

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

uv venv --clear --python 3.11 --seed "$REPO/.venv-cluster"
source "$REPO/.venv-cluster/bin/activate"

uv pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
# Runtime deps minus open3d (desktop visualization only), with headless OpenCV and the GPU
# build of ONNX Runtime (never install onnxruntime and onnxruntime-gpu together: same module).
# Note: current onnxruntime-gpu wheels (1.32) target CUDA 13, so with this CUDA 12 stack its
# CUDA provider does not load and ONNX Runtime runs on the CPU. That only slows ModelOpt's
# INT8 calibration (a few minutes); TensorRT engines and PyTorch do not use ONNX Runtime.
uv pip install "numpy>=1.24,<2.0" "scipy>=1.11,<1.13" "opencv-python-headless>=4.8,<4.11" \
    "ultralytics>=8.1,<8.3" "onnx>=1.15" "onnxruntime-gpu>=1.17" "pyyaml>=6.0" "tqdm>=4.65" \
    "matplotlib>=3.7" "mlflow>=2.10,<3.0" pillow pytest
# TensorRT for the Module 6 benchmark (pip wheels bundle the libraries; CUDA 12 build).
# INT8 for strongly typed TensorRT (>= 11) goes through NVIDIA ModelOpt (explicit Q/DQ).
uv pip install "tensorrt-cu12==11.5.0.63" "nvidia-modelopt[onnx]==0.48.0" || \
    echo "[warn] TensorRT / ModelOpt install failed - benchmark falls back to PyTorch only"
uv pip install --no-deps -e "$REPO"

python - <<'PY'
import torch, numpy, perceptnet
print("torch", torch.__version__, "cuda build", torch.version.cuda, "arch list", torch.cuda.get_arch_list())
print("numpy", numpy.__version__, "perceptnet", perceptnet.__version__)
PY
echo "environment ready: source $REPO/.venv-cluster/bin/activate"
