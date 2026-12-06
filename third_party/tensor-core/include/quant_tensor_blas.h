#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"


#ifdef  __cplusplus
extern "C" {
#endif

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_blas_init(void);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_blas(quant_tensor_backend_t backend);

// number of threads used for conversion to float
// for openblas and blis, this will also set the number of threads used for blas operations
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_blas_set_n_threads(quant_tensor_backend_t backend_blas, int n_threads);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_blas_reg(void);


#ifdef  __cplusplus
}
#endif
