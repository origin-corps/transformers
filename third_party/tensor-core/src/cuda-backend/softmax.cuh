#include "common.cuh"

#define CUDA_SOFT_MAX_BLOCK_SIZE 1024

void quant_tensor_cuda_op_soft_max(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_soft_max_back(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
