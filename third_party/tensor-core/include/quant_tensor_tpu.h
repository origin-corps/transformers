#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

// TPU backend via PJRT (libtpu dlopen'ed at runtime; see
// src/tpu-backend/README.md). STATUS: implemented, UNVERIFIED on
// hardware - this backend has never run on a TPU. It executes a
// supported subset of ops by translating the graph to MHLO, compiling
// via PJRT_Client_Compile, and running segmented across all addressable
// devices (one segment per device, in graph order);
// every unsupported op/type fails loudly by name before execution.
// quant_tensor_backend_tpu_init returns NULL when no PJRT runtime /
// TPU device is available (non-Linux hosts included), so callers must
// treat NULL as "no TPU device", never as success.

#ifdef __cplusplus
extern "C" {
#endif

QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_tpu_init(void);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_tpu(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_tpu_reg(void);

#ifdef __cplusplus
}
#endif
