#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef QUANT_TENSOR_USE_HIP
#define QUANT_TENSOR_CUDA_NAME "ROCm"
#define QUANT_TENSOR_CUBLAS_NAME "hipBLAS"
#elif defined(QUANT_TENSOR_USE_MUSA)
#define QUANT_TENSOR_CUDA_NAME "MUSA"
#define QUANT_TENSOR_CUBLAS_NAME "muBLAS"
#else
#define QUANT_TENSOR_CUDA_NAME "CUDA"
#define QUANT_TENSOR_CUBLAS_NAME "cuBLAS"
#endif
#define QUANT_TENSOR_CUDA_MAX_DEVICES       16

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_cuda_init(int device);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_cuda(quant_tensor_backend_t backend);

// device buffer
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_cuda_allreduce_tensor(quant_tensor_backend_t * backends, struct quant_tensor_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_cuda_host_buffer_type(void);

QUANT_TENSOR_BACKEND_API int  quant_tensor_backend_cuda_get_device_count(void);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_cuda_get_device_description(int device, char * description, size_t description_size);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_cuda_register_host_buffer(void * buffer, size_t size);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_cuda_unregister_host_buffer(void * buffer);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
