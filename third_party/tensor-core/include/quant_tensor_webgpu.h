#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define QUANT_TENSOR_WEBGPU_NAME "WebGPU"

// Needed for examples in quant_tensor
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_webgpu_init(void);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_webgpu_reg(void);

#ifdef  __cplusplus
}
#endif
