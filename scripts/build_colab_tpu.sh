#!/bin/bash
# build_colab_tpu.sh - Tensor-core TPU (PJRT/libtpu) build for a Linux
# TPU host (Google Colab TPU runtime, GCP TPU VM, Kaggle TPU).
#
# Builds the vendored tensor-core TPU backend into quant_arch_models.
# libtpu is dlopen'ed at runtime (never linked), so building needs only
# the vendored PJRT header; running needs libtpu.so + a TPU device.
#
# Usage (select a TPU runtime first, e.g. Colab: Runtime > Change
# runtime type > TPU):
#   bash scripts/build_colab_tpu.sh
#
# Env knobs:
#   BUILD_DIR            build directory (default build-tpu)
#   QUANT_TENSOR_TPU_LIB path to libtpu.so (runtime override; default
#                        search: libtpu.so, /usr/lib/libtpu.so, ...)
#
# Honest bounds: the TPU backend is UNVERIFIED on hardware. A green
# build proves compilation only; the first device run may surface
# MHLO/driver issues - every failure reports the PJRT message or the
# unsupported op by name (see third_party/tensor-core/src/tpu-backend/README.md).

set -euo pipefail

cd "$(dirname "$0")/.."

BUILD_DIR="${BUILD_DIR:-build-tpu}"

[ "$(uname -s)" = "Linux" ] || { echo "FAIL: TPU backend runtime is Linux-only (libtpu/PJRT)." >&2; exit 1; }
command -v cmake >/dev/null 2>&1 || { echo "FAIL: cmake not found." >&2; exit 1; }
command -v ninja >/dev/null 2>&1 || { echo "FAIL: ninja not found." >&2; exit 1; }

echo "=== Transformers-Fusion tensor-core TPU build ==="
echo "build dir: ${BUILD_DIR}"
if [ -n "${QUANT_TENSOR_TPU_LIB:-}" ]; then
    echo "libtpu override: ${QUANT_TENSOR_TPU_LIB}"
    [ -f "${QUANT_TENSOR_TPU_LIB}" ] || { echo "FAIL: QUANT_TENSOR_TPU_LIB does not exist: ${QUANT_TENSOR_TPU_LIB}" >&2; exit 1; }
else
    echo "libtpu: searched at runtime (libtpu.so, /usr/lib/libtpu.so, libtpu.so.0)"
fi

cmake -S . -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DQUANT_TENSOR_CORE=ON \
    -DQUANT_TENSOR_TPU=ON \
    -DQUANT_BUILD_TESTS=ON \
    -DQUANT_BUILD_TOOLS=ON \
    -DQUANT_BUILD_BENCHMARKS=OFF

# Smoke targets first: the backend library itself, then executor consumers.
cmake --build "${BUILD_DIR}" --parallel "$(nproc)" --target \
    quant-tensor-tpu quant_arch_models fusion-model-server test_arch_executor

echo "=== Executor CPU numerics check (same binary, CPU backend) ==="
ctest --test-dir "${BUILD_DIR}" -R test_arch_executor --output-on-failure

echo "=== Build SUCCESS ==="
echo "Run on TPU: FUSION_EXECUTOR_BACKEND=tpu ./${BUILD_DIR}/fusion-model-server ..."
echo "First-run TPUs are expected to surface MHLO/driver errors loudly;"
echo "compare logits against FUSION_EXECUTOR_BACKEND=cpu before benching."
