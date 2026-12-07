# Fusion-native backend (new this wave): Graphcore IPU registration stub.
# HONESTY: STUB-UNVERIFIED. IPUs are programmed through Graphcore's
# proprietary Poplar toolchain with a graph-execution model; no public
# tensor-op SDK surface is assumed here and no Poplar execution path is
# implemented in ipu-backend.cpp. This file only probes for the SDK
# detection points below; when they are absent the configure fails
# cleanly (never a crash, never a fake-success). Even when the detection
# points are found, this wave builds only the registration stub, whose
# operations loud-fail by operation name.
# Detection points (provisional search locations, not a verified SDK
# contract): QUANT_TENSOR_IPU_ROOT cache variable, or IPU_SDK_ROOT /
# POPLAR_SDK_DIR environment variables, containing the Poplar header
# and library.

if (NOT DEFINED QUANT_TENSOR_IPU_ROOT OR QUANT_TENSOR_IPU_ROOT STREQUAL "")
    if (DEFINED ENV{IPU_SDK_ROOT})
        set(QUANT_TENSOR_IPU_ROOT "$ENV{IPU_SDK_ROOT}")
    elseif (DEFINED ENV{POPLAR_SDK_DIR})
        set(QUANT_TENSOR_IPU_ROOT "$ENV{POPLAR_SDK_DIR}")
    endif()
endif()

find_path(QUANT_TENSOR_IPU_INCLUDE_DIR
    NAMES poplar/Poplar.hpp ipu_runtime.h
    HINTS ${QUANT_TENSOR_IPU_ROOT}/include ${QUANT_TENSOR_IPU_ROOT}
    )
find_library(QUANT_TENSOR_IPU_LIBRARY
    NAMES poplar ipu
    HINTS ${QUANT_TENSOR_IPU_ROOT}/lib ${QUANT_TENSOR_IPU_ROOT}
    )

if (NOT QUANT_TENSOR_IPU_INCLUDE_DIR OR NOT QUANT_TENSOR_IPU_LIBRARY)
    message(FATAL_ERROR
        "Graphcore IPU backend stub/unverified: Poplar toolchain not found under QUANT_TENSOR_IPU_ROOT='${QUANT_TENSOR_IPU_ROOT}' "
        "(no Poplar header / library). Set QUANT_TENSOR_IPU_ROOT or IPU_SDK_ROOT to a Poplar installation. "
        "Even then this backend builds only a registration stub whose ops loud-fail by name; no IPU compute is claimed.")
endif()

message(WARNING
    "Graphcore IPU backend: Poplar detection points found (include=${QUANT_TENSOR_IPU_INCLUDE_DIR}, library=${QUANT_TENSOR_IPU_LIBRARY}), "
    "but this wave ships a registration stub only; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-ipu
                         ipu-backend.cpp
                        )
# Intentionally not linked: the stub translation unit calls no Poplar
# symbols. Linking the SDK would imply an execution path that does not exist.
