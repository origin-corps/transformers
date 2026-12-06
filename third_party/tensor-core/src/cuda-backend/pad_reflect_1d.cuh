#include "common.cuh"

#define CUDA_PAD_REFLECT_1D_BLOCK_SIZE 256

void quant_tensor_cuda_op_pad_reflect_1d(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
