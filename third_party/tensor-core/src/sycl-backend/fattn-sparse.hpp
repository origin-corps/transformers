#ifndef QUANT_TENSOR_SYCL_FATTN_SPARSE_HPP
#define QUANT_TENSOR_SYCL_FATTN_SPARSE_HPP

#include "common.hpp"

// Gather the K/V rows selected by a sparse mask and re-dispatch the dense
// kernels onto them. Returns false if the caller should use the dense path.
bool quant_tensor_sycl_flash_attn_ext_sparse(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif // QUANT_TENSOR_SYCL_FATTN_SPARSE_HPP
