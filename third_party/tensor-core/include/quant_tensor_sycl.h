//
//  MIT license
//  Copyright (C) 2024 Intel Corporation
//  SPDX-License-Identifier: MIT
//

#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#define QUANT_TENSOR_SYCL_NAME "SYCL"
#define QUANT_TENSOR_SYCL_MAX_DEVICES 48

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_sycl_init(int device);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_sycl(quant_tensor_backend_t backend);

// devide buffer
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_sycl_buffer_type(int device);

// split tensor buffer that splits matrices by rows across multiple devices
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_sycl_split_buffer_type(int main_device, const float * tensor_split);

// Tensor parallelism (--split-mode tensor): comm_init/free/allreduce_tensor
// trio queried by the meta-backend via quant_tensor_backend_reg_get_proc_address.
// See typedefs in quant_tensor/include/quant_tensor_backend.h. Mirrors the CUDA backend's
// pattern (quant_tensor_backend_cuda_comm_*).
QUANT_TENSOR_BACKEND_API void * quant_tensor_backend_sycl_comm_init(quant_tensor_backend_t * backends, size_t n_backends);
QUANT_TENSOR_BACKEND_API void   quant_tensor_backend_sycl_comm_free(void * comm_ctx);
QUANT_TENSOR_BACKEND_API bool   quant_tensor_backend_sycl_comm_allreduce_tensor(void * comm_ctx, struct quant_tensor_tensor ** tensors);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
// pins on device 0 - a copy between another device and this memory can fail,
// use quant_tensor_backend_dev_host_buffer_type to pin on the device that does the copy
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_sycl_host_buffer_type(void);

QUANT_TENSOR_BACKEND_API void quant_tensor_backend_sycl_print_sycl_devices(void);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_sycl_get_gpu_list(int *id_list, int max_len);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_sycl_get_device_description(int device,
                                                       char *description,
                                                       size_t description_size);
QUANT_TENSOR_BACKEND_API int  quant_tensor_backend_sycl_get_device_count(void);
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_sycl_get_device_memory(int device, size_t *free, size_t *total);

// SYCL doesn't support registering host memory, keep here for reference
// QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_sycl_register_host_buffer(void * buffer, size_t size);
// QUANT_TENSOR_BACKEND_API void quant_tensor_backend_sycl_unregister_host_buffer(void * buffer);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_sycl_reg(void);

#ifdef  __cplusplus
}
#endif
