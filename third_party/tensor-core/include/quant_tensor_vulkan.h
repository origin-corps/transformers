#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define QUANT_TENSOR_VK_NAME "Vulkan"
#define QUANT_TENSOR_VK_MAX_DEVICES 16

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_vk_init(size_t dev_num);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_vk(quant_tensor_backend_t backend);
QUANT_TENSOR_BACKEND_API int  quant_tensor_backend_vk_get_device_count(void);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_vk_get_device_description(int device, char * description, size_t description_size);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_vk_get_device_memory(int device, size_t * free, size_t * total);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_vk_buffer_type(size_t dev_num);
// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_vk_host_buffer_type(void);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_vk_reg(void);

#ifdef  __cplusplus
}
#endif
