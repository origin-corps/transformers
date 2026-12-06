#include "common.cuh"

#define CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE 256

void quant_tensor_cuda_op_conv_transpose_1d(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
