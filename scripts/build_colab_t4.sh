#!/bin/bash
# build_colab_t4.sh - Tensor-core CUDA build for a single-GPU Linux host
# (Google Colab T4, Kaggle GPU, or any Linux box with nvcc + an NVIDIA GPU).
#
# Builds the vendored tensor-core CUDA backend into quant_arch_models and
# verifies the executor numerically on the CPU backend before any GPU run:
#   cmake: QUANT_TENSOR_CUDA=ON (implies QUANT_TENSOR_CORE=ON)
#
# Usage:
#   bash scripts/build_colab_t4.sh
#   CUDA_ARCH=75-real FA=ON bash scripts/build_colab_t4.sh
#
# Env knobs:
#   CUDA_ARCH   CMAKE_CUDA_ARCHITECTURES value (default 75-real = T4/Turing;
#               set to "native" to detect the attached GPU, or e.g.
#               86-real for Ampere). Pinning one arch avoids compiling the
#               default 50..90 multi-arch fatbin list.
#   FA          QUANT_TENSOR_CUDA_FA ON/OFF (default OFF: FlashAttention
#               kernels are the heaviest compile; enable for FA benches).
#   BUILD_DIR   build directory (default build-colab)
#
# Honest bounds:
#   - Requires nvcc and a CUDA-capable Linux host; configure fails loudly
#     without them (this is not a Windows/CPU-host script).
#   - A green build proves compilation only. GPU correctness/bench still
#     requires running with FUSION_EXECUTOR_BACKEND=cuda (see below) and
#     comparing logits/tok-s against the CPU backend on the same host.
#
# Run the server on CUDA:
#   FUSION_EXECUTOR_BACKEND=cuda ./build-colab/fusion-model-server ...
# Unset or =cpu keeps the CPU backend; unknown values fail loudly by name
# in model_shim_runtime.cpp, and cuda on a non-CUDA build fails loudly in
# arch_executor.cpp (never a silent CPU fallback).

set -euo pipefail

cd "$(dirname "$0")/.."

CUDA_ARCH="${CUDA_ARCH:-75-real}"
FA="${FA:-OFF}"
BUILD_DIR="${BUILD_DIR:-build-colab}"

command -v nvcc >/dev/null 2>&1 || {
    echo "FAIL: nvcc not found - this script needs a CUDA toolkit (Colab/Kaggle GPU runtime)." >&2
    exit 1
}
command -v cmake >/dev/null 2>&1 || { echo "FAIL: cmake not found." >&2; exit 1; }

echo "=== Transformers-Fusion tensor-core CUDA build ==="
echo "nvcc:        $(nvcc --version | grep release)"
echo "CUDA_ARCH:   ${CUDA_ARCH}"
echo "FA kernels:  QUANT_TENSOR_CUDA_FA=${FA}"
echo "build dir:   ${BUILD_DIR}"

cmake -S . -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DQUANT_TENSOR_CORE=ON \
    -DQUANT_TENSOR_CUDA=ON \
    -DQUANT_TENSOR_CUDA_FA="${FA}" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DQUANT_BUILD_TESTS=ON \
    -DQUANT_BUILD_TOOLS=ON \
    -DQUANT_BUILD_BENCHMARKS=OFF

# Smoke targets first: the CUDA backend library itself, then the executor
# consumers. Full-tree builds come later once these are green.
cmake --build "${BUILD_DIR}" --parallel "$(nproc)" --target \
    quant-tensor-cuda quant_arch_models fusion-model-server test_arch_executor

echo "=== Executor CPU numerics check (same binary, CPU backend) ==="
ctest --test-dir "${BUILD_DIR}" -R test_arch_executor --output-on-failure

echo "=== Build SUCCESS ==="
echo "Run on CUDA: FUSION_EXECUTOR_BACKEND=cuda ./${BUILD_DIR}/fusion-model-server ..."
