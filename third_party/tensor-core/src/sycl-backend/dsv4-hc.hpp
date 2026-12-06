#ifndef QUANT_TENSOR_SYCL_DSV4_HC_HPP
#define QUANT_TENSOR_SYCL_DSV4_HC_HPP

#include "common.hpp"

void quant_tensor_sycl_op_dsv4_hc_pre(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_op_dsv4_hc_comb(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_op_dsv4_hc_post(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif // QUANT_TENSOR_SYCL_DSV4_HC_HPP
