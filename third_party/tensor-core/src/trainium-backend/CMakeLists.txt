# Fusion-native backend (new this wave): Trainium registration stub.
# HONESTY: STUB-UNVERIFIED. No AWS Neuron SDK execution path is implemented
# in trainium-backend.cpp. This file only probes for the SDK detection
# points below; when they are absent the configure fails cleanly (never a
# crash, never a fake-success). Even when the detection points are found,
# this wave builds only the registration stub, whose operations loud-fail
# by operation name. Trainium generations 1, 2 and 3 are named here for
# coverage only; no generation is detected, distinguished or claimed.
# Detection points (provisional search locations, not a verified SDK
# contract): QUANT_TENSOR_TRAINIUM_ROOT cache variable, or
# NEURON_SDK_ROOT / NEURON_HOME environment variables, containing a Neuron
# runtime header and library.

if (NOT DEFINED QUANT_TENSOR_TRAINIUM_ROOT OR QUANT_TENSOR_TRAINIUM_ROOT STREQUAL "")
    if (DEFINED ENV{NEURON_SDK_ROOT})
        set(QUANT_TENSOR_TRAINIUM_ROOT "$ENV{NEURON_SDK_ROOT}")
    elseif (DEFINED ENV{NEURON_HOME})
        set(QUANT_TENSOR_TRAINIUM_ROOT "$ENV{NEURON_HOME}")
    endif()
endif()

find_path(QUANT_TENSOR_TRAINIUM_INCLUDE_DIR
    NAMES neuron/runtime.h neuron.h
    HINTS ${QUANT_TENSOR_TRAINIUM_ROOT}/include ${QUANT_TENSOR_TRAINIUM_ROOT}
    )
find_library(QUANT_TENSOR_TRAINIUM_LIBRARY
    NAMES nrt neuron
    HINTS ${QUANT_TENSOR_TRAINIUM_ROOT}/lib ${QUANT_TENSOR_TRAINIUM_ROOT}
    )

if (NOT QUANT_TENSOR_TRAINIUM_INCLUDE_DIR OR NOT QUANT_TENSOR_TRAINIUM_LIBRARY)
    message(FATAL_ERROR
        "Trainium backend stub/unverified: AWS Neuron SDK not found under QUANT_TENSOR_TRAINIUM_ROOT='${QUANT_TENSOR_TRAINIUM_ROOT}' "
        "(no Neuron runtime header / library). Set QUANT_TENSOR_TRAINIUM_ROOT or NEURON_SDK_ROOT to a Neuron SDK installation. "
        "Even then this backend builds only a registration stub whose ops loud-fail by name; no Trainium compute (any generation) is claimed.")
endif()

message(WARNING
    "Trainium backend: Neuron SDK detection points found (include=${QUANT_TENSOR_TRAINIUM_INCLUDE_DIR}, library=${QUANT_TENSOR_TRAINIUM_LIBRARY}), "
    "but this wave ships a registration stub only; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-trainium
                         trainium-backend.cpp
                        )
# Intentionally not linked: the stub translation unit calls no Neuron SDK
# symbols. Linking the SDK would imply an execution path that does not exist.
