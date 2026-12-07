#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

// Fusion-native backend header (new this wave).
// HONESTY: STUB-UNVERIFIED and NOT A COMPUTE DEVICE: AWS Nitro is virtualization/offload hardware, not a tensor processor.
// No compute path is claimed by this header beyond what the backend
// translation unit actually implements; unsupported operations in the
// backend fail loudly by operation name.

#ifdef __cplusplus
extern "C" {
#endif

QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_nitro_init(void);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_nitro(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_nitro_reg(void);

#ifdef __cplusplus
}
#endif
