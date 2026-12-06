#ifndef QUANT_TENSOR_SYCL_WKV_HPP
#define QUANT_TENSOR_SYCL_WKV_HPP

#include "common.hpp"

void quant_tensor_sycl_op_rwkv_wkv6(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_op_rwkv_wkv7(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif // QUANT_TENSOR_SYCL_WKV_HPP
