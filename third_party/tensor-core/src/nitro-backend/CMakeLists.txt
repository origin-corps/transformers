# Fusion-native backend (new this wave): Nitro registration stub.
# HONESTY: STUB-UNVERIFIED, AND NOT A COMPUTE BACKEND AT ALL. AWS Nitro is
# virtualization/offload hardware (the system that carves up and runs EC2
# instances and their offloaded I/O functions); it is not a tensor compute
# device and there is no Nitro tensor SDK to probe for. This directory
# exists only so that "Nitro" is a listed, registered name whose every
# operation loud-fails stating exactly that, instead of being silently
# absent or, worse, silently claimed as compute.
# Configure contract: without an explicit acknowledgement root the
# configure fails cleanly with that explanation. Setting
# QUANT_TENSOR_NITRO_ROOT (or the QUANT_TENSOR_NITRO_ROOT environment
# variable) to an existing directory is an acknowledgement of the above,
# not an SDK discovery, and builds only the registration stub.

set(QUANT_TENSOR_NITRO_ROOT "" CACHE PATH "quant-tensor: acknowledgement root for the Nitro registration stub (not a tensor SDK)")
if (QUANT_TENSOR_NITRO_ROOT STREQUAL "" AND DEFINED ENV{QUANT_TENSOR_NITRO_ROOT})
    set(QUANT_TENSOR_NITRO_ROOT "$ENV{QUANT_TENSOR_NITRO_ROOT}")
endif()

if (NOT QUANT_TENSOR_NITRO_ROOT OR NOT IS_DIRECTORY "${QUANT_TENSOR_NITRO_ROOT}")
    message(FATAL_ERROR
        "Nitro backend stub/unverified: AWS Nitro is virtualization/offload hardware, NOT a tensor compute device, "
        "and no Nitro tensor SDK exists to find. This backend is included only as a registration stub whose ops loud-fail "
        "stating exactly that; to build the stub, acknowledge this by setting QUANT_TENSOR_NITRO_ROOT to an existing directory. "
        "No training or inference compute on Nitro is claimed or possible through this backend.")
endif()

message(WARNING
    "Nitro backend: acknowledgement root '${QUANT_TENSOR_NITRO_ROOT}' set; building registration stub only. "
    "AWS Nitro is not a tensor compute device; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-nitro
                         nitro-backend.cpp
                        )
