#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QUANT_TENSOR_ET_NAME "ET"

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_guid_t     quant_tensor_backend_et_guid(void);
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_et_init(size_t devidx);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_et(quant_tensor_backend_t backend);
QUANT_TENSOR_BACKEND_API int  quant_tensor_backend_et_get_device_count(void);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_et_get_device_description(int devidx, char * description, size_t description_size);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_et_get_device_memory(int devidx, size_t * free, size_t * total);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_et_buffer_type(size_t dev_num);
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_et_host_buffer_type(void);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_et_reg(void);

#ifdef  __cplusplus
}
#endif
