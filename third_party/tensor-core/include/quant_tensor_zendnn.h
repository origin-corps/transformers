#pragma once

#include "quant_tensor_backend.h"
#include "quant_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_zendnn_init(void);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_zendnn(quant_tensor_backend_t backend);

// number of threads used for zendnn operations
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_zendnn_set_n_threads(quant_tensor_backend_t backend_zendnn, int n_threads);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_zendnn_reg(void);

#ifdef __cplusplus
}
#endif
