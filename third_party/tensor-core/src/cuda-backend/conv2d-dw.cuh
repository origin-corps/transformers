#pragma once
#include "common.cuh"

#define CUDA_CONV2D_DW_BLOCK_SIZE 256
void quant_tensor_cuda_op_conv2d_dw(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
