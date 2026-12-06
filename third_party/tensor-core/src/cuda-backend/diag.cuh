#include "common.cuh"

#define CUDA_DIAG_BLOCK_SIZE 256

void quant_tensor_cuda_op_diag(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
