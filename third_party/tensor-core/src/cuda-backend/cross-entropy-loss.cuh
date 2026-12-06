#include "common.cuh"

#define CUDA_CROSS_ENTROPY_LOSS_BLOCK_SIZE 256

void quant_tensor_cuda_cross_entropy_loss(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_cross_entropy_loss_back(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
