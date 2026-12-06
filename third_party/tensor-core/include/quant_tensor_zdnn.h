#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// device buffer
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_zdnn_buffer_type(void);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_zdnn(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_zdnn_reg(void);

#ifdef __cplusplus
}
#endif
