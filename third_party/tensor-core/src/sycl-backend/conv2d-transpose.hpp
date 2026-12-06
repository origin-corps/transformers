#ifndef QUANT_TENSOR_SYCL_CONV2D_TRANSPOSE_HPP
#define QUANT_TENSOR_SYCL_CONV2D_TRANSPOSE_HPP

#include "common.hpp"

#define SYCL_CONV2D_TRANSPOSE_BLOCK_SIZE 256

void quant_tensor_sycl_op_conv2d_transpose(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif // QUANT_TENSOR_SYCL_CONV2D_TRANSPOSE_HPP
