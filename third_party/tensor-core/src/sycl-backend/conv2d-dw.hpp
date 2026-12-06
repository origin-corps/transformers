#ifndef QUANT_TENSOR_SYCL_CONV2D_DW_HPP
#define QUANT_TENSOR_SYCL_CONV2D_DW_HPP

#include "common.hpp"

#define SYCL_CONV2D_DW_BLOCK_SIZE 256

void quant_tensor_sycl_op_conv2d_dw(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif // QUANT_TENSOR_SYCL_CONV2D_DW_HPP
