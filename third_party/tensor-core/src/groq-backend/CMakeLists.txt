# Fusion-native backend (new this wave): Groq LPU registration stub.
# HONESTY: STUB-UNVERIFIED. Groq's GroqCard/groqflow-class compiler stack
# is a proprietary toolchain for LPU hardware, not a public SDK in the
# style of the CUDA or Neuron SDKs this tree already probes for; no public
# header/library contract is assumed here. No Groq execution path is
# implemented in groq-backend.cpp. This file only probes for the detection
# points below; when they are absent the configure fails cleanly (never a
# crash, never a fake-success). Even when the detection points are found,
# this wave builds only the registration stub, whose operations loud-fail
# by operation name.
# Detection points (provisional search names only, not a verified SDK
# contract): QUANT_TENSOR_GROQ_ROOT cache variable, or GROQ_SDK_ROOT
# environment variable, containing a Groq runtime header and library.
# Training: the LPU architecture is inference-oriented (operator-stated;
# see docs/backend-verification-matrix.md). This backend declares training
# unsupported loudly and implements no train path.

if (NOT DEFINED QUANT_TENSOR_GROQ_ROOT OR QUANT_TENSOR_GROQ_ROOT STREQUAL "")
    if (DEFINED ENV{GROQ_SDK_ROOT})
        set(QUANT_TENSOR_GROQ_ROOT "$ENV{GROQ_SDK_ROOT}")
    endif()
endif()

find_path(QUANT_TENSOR_GROQ_INCLUDE_DIR
    NAMES groq_runtime.h groqflow.h groq.h
    HINTS ${QUANT_TENSOR_GROQ_ROOT}/include ${QUANT_TENSOR_GROQ_ROOT}
    )
find_library(QUANT_TENSOR_GROQ_LIBRARY
    NAMES groqcard groqflow groq
    HINTS ${QUANT_TENSOR_GROQ_ROOT}/lib ${QUANT_TENSOR_GROQ_ROOT}
    )

if (NOT QUANT_TENSOR_GROQ_INCLUDE_DIR OR NOT QUANT_TENSOR_GROQ_LIBRARY)
    message(FATAL_ERROR
        "Groq LPU backend stub/unverified: proprietary Groq toolchain/hardware stack not found under QUANT_TENSOR_GROQ_ROOT='${QUANT_TENSOR_GROQ_ROOT}' "
        "(no Groq runtime header / library; the GroqCard/groqflow-class compiler stack is not a public CUDA/Neuron-style SDK). "
        "Even on a Groq host this backend builds only a registration stub whose ops loud-fail by name; no LPU compute and no training path is claimed.")
endif()

message(WARNING
    "Groq LPU backend: Groq toolchain detection points found (include=${QUANT_TENSOR_GROQ_INCLUDE_DIR}, library=${QUANT_TENSOR_GROQ_LIBRARY}), "
    "but this wave ships a registration stub only; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-groq
                         groq-backend.cpp
                        )
# Intentionally not linked: the stub translation unit calls no Groq
# toolchain symbols. Linking them would imply an execution path that
# does not exist.
