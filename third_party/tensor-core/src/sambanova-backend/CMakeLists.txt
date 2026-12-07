# Fusion-native backend (new this wave): SambaNova registration stub.
# HONESTY: STUB-UNVERIFIED. SambaNova RDUs run through the proprietary
# SambaFlow dataflow stack; no SambaFlow execution path is implemented
# in sambanova-backend.cpp. This file only probes for the SDK detection
# points below; when they are absent the configure fails cleanly
# (never a crash, never a fake-success). Even when the detection points
# are found, this wave builds only the registration stub, whose
# operations loud-fail by operation name.
# Detection points (provisional search locations, not a verified SDK
# contract): QUANT_TENSOR_SAMBANOVA_ROOT cache variable, or
# SAMBANOVA_SDK_ROOT / SAMBAFLOW_ROOT environment variables, containing
# a SambaNova runtime header and library.

if (NOT DEFINED QUANT_TENSOR_SAMBANOVA_ROOT OR QUANT_TENSOR_SAMBANOVA_ROOT STREQUAL "")
    if (DEFINED ENV{SAMBANOVA_SDK_ROOT})
        set(QUANT_TENSOR_SAMBANOVA_ROOT "$ENV{SAMBANOVA_SDK_ROOT}")
    elseif (DEFINED ENV{SAMBAFLOW_ROOT})
        set(QUANT_TENSOR_SAMBANOVA_ROOT "$ENV{SAMBAFLOW_ROOT}")
    endif()
endif()

find_path(QUANT_TENSOR_SAMBANOVA_INCLUDE_DIR
    NAMES sambanova_runtime.h sambaflow.h
    HINTS ${QUANT_TENSOR_SAMBANOVA_ROOT}/include ${QUANT_TENSOR_SAMBANOVA_ROOT}
    )
find_library(QUANT_TENSOR_SAMBANOVA_LIBRARY
    NAMES sambanova sambaflow
    HINTS ${QUANT_TENSOR_SAMBANOVA_ROOT}/lib ${QUANT_TENSOR_SAMBANOVA_ROOT}
    )

if (NOT QUANT_TENSOR_SAMBANOVA_INCLUDE_DIR OR NOT QUANT_TENSOR_SAMBANOVA_LIBRARY)
    message(FATAL_ERROR
        "SambaNova backend stub/unverified: SambaFlow stack not found under QUANT_TENSOR_SAMBANOVA_ROOT='${QUANT_TENSOR_SAMBANOVA_ROOT}' "
        "(no SambaNova runtime header / library). Set QUANT_TENSOR_SAMBANOVA_ROOT or SAMBANOVA_SDK_ROOT to a SambaNova installation. "
        "Even then this backend builds only a registration stub whose ops loud-fail by name; no SambaNova compute is claimed.")
endif()

message(WARNING
    "SambaNova backend: SambaFlow detection points found (include=${QUANT_TENSOR_SAMBANOVA_INCLUDE_DIR}, library=${QUANT_TENSOR_SAMBANOVA_LIBRARY}), "
    "but this wave ships a registration stub only; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-sambanova
                         sambanova-backend.cpp
                        )
# Intentionally not linked: the stub translation unit calls no SambaFlow
# symbols. Linking the SDK would imply an execution path that does not exist.
