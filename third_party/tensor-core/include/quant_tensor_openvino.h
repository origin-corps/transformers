#pragma once

#include "quant_tensor_backend.h"

#include <cstring>

#ifdef __cplusplus
extern "C" {
#endif

#define QUANT_TENSOR_OPENVINO_NAME "OPENVINO"

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_openvino_init(int device);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_openvino(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_buffer_is_openvino(quant_tensor_backend_buffer_t buffer);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_buft_is_openvino(quant_tensor_backend_buffer_type_t buft);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_buft_is_openvino_host(quant_tensor_backend_buffer_type_t buft);

QUANT_TENSOR_BACKEND_API size_t quant_tensor_backend_openvino_buffer_get_ctx_id(quant_tensor_backend_buffer_t buffer);

// device buffer
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_openvino_buffer_type(int device);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_openvino_host_buffer_type(int device);

QUANT_TENSOR_BACKEND_API int quant_tensor_backend_openvino_get_device_count(void);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_openvino_reg(void);

#ifdef __cplusplus
}
#endif
