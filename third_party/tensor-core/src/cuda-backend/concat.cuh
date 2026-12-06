#include "common.cuh"

#define CUDA_CONCAT_BLOCK_SIZE 256

void quant_tensor_cuda_op_concat(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
