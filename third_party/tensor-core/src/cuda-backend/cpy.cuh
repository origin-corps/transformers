#include "common.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

void quant_tensor_cuda_cpy(quant_tensor_backend_cuda_context & ctx, const quant_tensor_tensor * src0, quant_tensor_tensor * src1);

void quant_tensor_cuda_dup(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
