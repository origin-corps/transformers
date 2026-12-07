# Fusion-native backend (new this wave): Cerebras registration stub.
# HONESTY: STUB-UNVERIFIED. Cerebras systems are whole-wafer appliances
# programmed through a proprietary compile-to-fabric flow, not a
# host-attached tensor backend in the usual sense; no Cerebras
# execution path is implemented in cerebras-backend.cpp. This file only
# probes for the SDK detection points below; when they are absent the
# configure fails cleanly (never a crash, never a fake-success). Even
# when the detection points are found, this wave builds only the
# registration stub, whose operations loud-fail by operation name.
# Detection points (provisional search locations, not a verified SDK
# contract): QUANT_TENSOR_CEREBRAS_ROOT cache variable, or
# CEREBRAS_SDK_ROOT environment variable, containing a Cerebras runtime
# header and library.

if (NOT DEFINED QUANT_TENSOR_CEREBRAS_ROOT OR QUANT_TENSOR_CEREBRAS_ROOT STREQUAL "")
    if (DEFINED ENV{CEREBRAS_SDK_ROOT})
        set(QUANT_TENSOR_CEREBRAS_ROOT "$ENV{CEREBRAS_SDK_ROOT}")
    endif()
endif()

find_path(QUANT_TENSOR_CEREBRAS_INCLUDE_DIR
    NAMES cerebras_runtime.h cerebras.h
    HINTS ${QUANT_TENSOR_CEREBRAS_ROOT}/include ${QUANT_TENSOR_CEREBRAS_ROOT}
    )
find_library(QUANT_TENSOR_CEREBRAS_LIBRARY
    NAMES cerebras
    HINTS ${QUANT_TENSOR_CEREBRAS_ROOT}/lib ${QUANT_TENSOR_CEREBRAS_ROOT}
    )

if (NOT QUANT_TENSOR_CEREBRAS_INCLUDE_DIR OR NOT QUANT_TENSOR_CEREBRAS_LIBRARY)
    message(FATAL_ERROR
        "Cerebras backend stub/unverified: Cerebras SDK not found under QUANT_TENSOR_CEREBRAS_ROOT='${QUANT_TENSOR_CEREBRAS_ROOT}' "
        "(no Cerebras runtime header / library). Set QUANT_TENSOR_CEREBRAS_ROOT or CEREBRAS_SDK_ROOT to a Cerebras installation. "
        "Even then this backend builds only a registration stub whose ops loud-fail by name; no Cerebras compute is claimed.")
endif()

message(WARNING
    "Cerebras backend: SDK detection points found (include=${QUANT_TENSOR_CEREBRAS_INCLUDE_DIR}, library=${QUANT_TENSOR_CEREBRAS_LIBRARY}), "
    "but this wave ships a registration stub only; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-cerebras
                         cerebras-backend.cpp
                        )
# Intentionally not linked: the stub translation unit calls no Cerebras
# symbols. Linking the SDK would imply an execution path that does not exist.
