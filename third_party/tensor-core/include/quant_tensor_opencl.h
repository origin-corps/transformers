#ifndef QUANT_TENSOR_OPENCL_H
#define QUANT_TENSOR_OPENCL_H

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

//
// backend API
//
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_opencl_init(void);
QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_opencl(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_opencl_buffer_type(void);
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_opencl_host_buffer_type(void);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_opencl_reg(void);

#ifdef  __cplusplus
}
#endif

#endif // QUANT_TENSOR_OPENCL_H
