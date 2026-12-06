#ifndef QUANT_TENSOR_SYCL_PAD_REFLECT_1D_HPP
#define QUANT_TENSOR_SYCL_PAD_REFLECT_1D_HPP

#include "common.hpp"

#define SYCL_PAD_REFLECT_1D_BLOCK_SIZE 256

void quant_tensor_sycl_op_pad_reflect_1d(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst);

#endif // QUANT_TENSOR_SYCL_PAD_REFLECT_1D_HPP
