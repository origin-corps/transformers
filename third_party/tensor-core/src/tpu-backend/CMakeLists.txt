# Fusion-native backend (new this wave): TPU registration stub.
# HONESTY: STUB-UNVERIFIED. No libtpu/PJRT execution path is implemented in
# tpu-backend.cpp. This file only probes for the SDK detection points below;
# when they are absent the configure fails cleanly (never a crash, never a
# fake-success). Even when the detection points are found, this wave builds
# only the registration stub, whose operations loud-fail by operation name.
# Detection points (provisional search locations, not a verified SDK
# contract): QUANT_TENSOR_TPU_ROOT cache variable, or LIBTPU_PATH / TPU_ROOT
# environment variables, containing the PJRT C API header (pjrt_c_api.h)
# and the libtpu library.

if (NOT DEFINED QUANT_TENSOR_TPU_ROOT OR QUANT_TENSOR_TPU_ROOT STREQUAL "")
    if (DEFINED ENV{LIBTPU_PATH})
        set(QUANT_TENSOR_TPU_ROOT "$ENV{LIBTPU_PATH}")
    elseif (DEFINED ENV{TPU_ROOT})
        set(QUANT_TENSOR_TPU_ROOT "$ENV{TPU_ROOT}")
    endif()
endif()

find_path(QUANT_TENSOR_TPU_INCLUDE_DIR
    NAMES pjrt_c_api.h
    HINTS ${QUANT_TENSOR_TPU_ROOT}/include ${QUANT_TENSOR_TPU_ROOT}
    )
find_library(QUANT_TENSOR_TPU_LIBRARY
    NAMES tpu pjrt
    HINTS ${QUANT_TENSOR_TPU_ROOT}/lib ${QUANT_TENSOR_TPU_ROOT}
    )

if (NOT QUANT_TENSOR_TPU_INCLUDE_DIR OR NOT QUANT_TENSOR_TPU_LIBRARY)
    message(FATAL_ERROR
        "TPU backend stub/unverified: libtpu/PJRT not found under QUANT_TENSOR_TPU_ROOT='${QUANT_TENSOR_TPU_ROOT}' "
        "(no pjrt_c_api.h / libtpu library). Set QUANT_TENSOR_TPU_ROOT or LIBTPU_PATH to a libtpu installation. "
        "Even then this backend builds only a registration stub whose ops loud-fail by name; no TPU compute is claimed.")
endif()

message(WARNING
    "TPU backend: libtpu/PJRT detection points found (include=${QUANT_TENSOR_TPU_INCLUDE_DIR}, library=${QUANT_TENSOR_TPU_LIBRARY}), "
    "but this wave ships a registration stub only; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-tpu
                         tpu-backend.cpp
                        )
# Intentionally not linked: the stub translation unit calls no PJRT/libtpu
# symbols. Linking the SDK would imply an execution path that does not exist.
