#!/bin/bash
# Build build/trt_plugins/libperceptnet_trt_plugins.so, PerceptNet's TensorRT plugins (plan P3).
#
#   csrc/trt_plugins/build.sh                 # nvcc on PATH (cluster: module load cuda/12.3.0)
#   TRT_INCLUDE=/opt/tensorrt/include csrc/trt_plugins/build.sh
#
# Needs nvcc and TensorRT's C++ headers for the installed TensorRT version. The pip wheels ship
# no headers, so unless TRT_INCLUDE is given they are fetched once from NVIDIA's open-source
# TensorRT repository at the tag of the installed version (Apache-2.0; cached in the output
# directory). The library uses only the headers and the CUDA runtime (linked statically), not
# libnvinfer itself: TensorRT calls into it through getCreators(). Compiled for every GPU
# generation TensorRT 11 runs on (sm_75 Turing to sm_90 Hopper) plus PTX for newer ones.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-build/trt_plugins}
PY=${PYTHON:-python}
TRT_TAG=v$($PY -c "import tensorrt; print('.'.join(tensorrt.__version__.split('.')[:2]))")
INC=${TRT_INCLUDE:-$OUT/include-$TRT_TAG}
HEADERS="NvInfer.h NvInferImpl.h NvInferLegacyDims.h NvInferPluginBase.h NvInferRuntime.h NvInferRuntimeBase.h
         NvInferRuntimeCommon.h NvInferRuntimePlugin.h NvInferVersion.h"
mkdir -p "$OUT"
if [ ! -f "$INC/NvInferRuntime.h" ]; then
  mkdir -p "$INC"
  for h in $HEADERS; do
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/NVIDIA/TensorRT/$TRT_TAG/include/$h" -o "$INC/$h"
  done
  echo "TensorRT headers $TRT_TAG -> $INC"
fi
GENCODE=""
for sm in 75 80 86 89 90; do GENCODE+=" -gencode arch=compute_$sm,code=sm_$sm"; done
GENCODE+=" -gencode arch=compute_90,code=compute_90"
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC,-fvisibility=hidden,-Wno-deprecated-declarations -cudart static $GENCODE -I"$INC" \
    -o "$OUT/libperceptnet_trt_plugins.so" csrc/trt_plugins/perceptnet_plugins.cu
echo "built $OUT/libperceptnet_trt_plugins.so ($(nvcc --version | grep -o 'release [0-9.]*'), TensorRT $TRT_TAG headers)"
