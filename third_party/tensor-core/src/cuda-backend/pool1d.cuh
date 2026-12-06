#include "common.cuh"

#define CUDA_POOL1D_BLOCK_SIZE 256
#define CUDA_POOL1D_ROW_MIN_IW 256

void quant_tensor_cuda_op_pool1d(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
