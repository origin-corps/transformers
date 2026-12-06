#ifndef QUANT_TENSOR_SYCL_GLA_HPP
#define QUANT_TENSOR_SYCL_GLA_HPP

#include "common.hpp"

void quant_tensor_sycl_op_gated_linear_attn(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif  // QUANT_TENSOR_SYCL_GLA_HPP
