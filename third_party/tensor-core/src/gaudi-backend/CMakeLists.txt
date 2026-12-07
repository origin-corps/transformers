# Fusion-native backend (new this wave): Intel Gaudi / Habana registration stub.
# HONESTY: STUB-UNVERIFIED. Gaudi accelerators compile through Intel's
# proprietary SynapseAI stack (graph-level compilation to the device),
# which fits the tensor-op backend pattern poorly; no SynapseAI
# execution path is implemented in gaudi-backend.cpp. This file only
# probes for the SDK detection points below; when they are absent the
# configure fails cleanly (never a crash, never a fake-success). Even
# when the detection points are found, this wave builds only the
# registration stub, whose operations loud-fail by operation name.
# Detection points (provisional search locations, not a verified SDK
# contract): QUANT_TENSOR_GAUDI_ROOT cache variable, or GAUDI_SDK_ROOT /
# HABANA_SDK_ROOT environment variables, containing a SynapseAI runtime
# header and library.

if (NOT DEFINED QUANT_TENSOR_GAUDI_ROOT OR QUANT_TENSOR_GAUDI_ROOT STREQUAL "")
    if (DEFINED ENV{GAUDI_SDK_ROOT})
        set(QUANT_TENSOR_GAUDI_ROOT "$ENV{GAUDI_SDK_ROOT}")
    elseif (DEFINED ENV{HABANA_SDK_ROOT})
        set(QUANT_TENSOR_GAUDI_ROOT "$ENV{HABANA_SDK_ROOT}")
    endif()
endif()

find_path(QUANT_TENSOR_GAUDI_INCLUDE_DIR
    NAMES synapse_api.h habana_runtime.h gaudi_runtime.h
    HINTS ${QUANT_TENSOR_GAUDI_ROOT}/include ${QUANT_TENSOR_GAUDI_ROOT}
    )
find_library(QUANT_TENSOR_GAUDI_LIBRARY
    NAMES synapseapi habana gaudi
    HINTS ${QUANT_TENSOR_GAUDI_ROOT}/lib ${QUANT_TENSOR_GAUDI_ROOT}
    )

if (NOT QUANT_TENSOR_GAUDI_INCLUDE_DIR OR NOT QUANT_TENSOR_GAUDI_LIBRARY)
    message(FATAL_ERROR
        "Gaudi backend stub/unverified: SynapseAI stack not found under QUANT_TENSOR_GAUDI_ROOT='${QUANT_TENSOR_GAUDI_ROOT}' "
        "(no SynapseAI runtime header / library). Set QUANT_TENSOR_GAUDI_ROOT or GAUDI_SDK_ROOT to a SynapseAI installation. "
        "Even then this backend builds only a registration stub whose ops loud-fail by name; no Gaudi compute is claimed.")
endif()

message(WARNING
    "Gaudi backend: SynapseAI detection points found (include=${QUANT_TENSOR_GAUDI_INCLUDE_DIR}, library=${QUANT_TENSOR_GAUDI_LIBRARY}), "
    "but this wave ships a registration stub only; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-gaudi
                         gaudi-backend.cpp
                        )
# Intentionally not linked: the stub translation unit calls no SynapseAI
# symbols. Linking the SDK would imply an execution path that does not exist.
