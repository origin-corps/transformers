#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_virtgpu_reg();

#ifdef  __cplusplus
}
#endif
