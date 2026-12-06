#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_hexagon_init(void);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_hexagon(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_hexagon_reg(void);

#ifdef  __cplusplus
}
#endif
