#pragma once

#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    11
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    0

#ifdef  __cplusplus
static_assert(QUANT_TENSOR_OP_COUNT == 101, "QUANT_TENSOR_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define QUANT_TENSOR_RPC_MAX_SERVERS       16

// backend API
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_rpc_init(const char * endpoint, uint32_t device);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_rpc(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

QUANT_TENSOR_BACKEND_API void quant_tensor_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

QUANT_TENSOR_BACKEND_API void quant_tensor_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        quant_tensor_backend_dev_t * devices);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_rpc_reg(void);
QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
