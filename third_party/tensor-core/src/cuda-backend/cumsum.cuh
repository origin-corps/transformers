#include "common.cuh"

#define CUDA_CUMSUM_BLOCK_SIZE 256

void quant_tensor_cuda_op_cumsum(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
