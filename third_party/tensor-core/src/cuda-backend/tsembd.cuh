#include "common.cuh"

#define CUDA_TIMESTEP_EMBEDDING_BLOCK_SIZE 256

void quant_tensor_cuda_op_timestep_embedding(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
