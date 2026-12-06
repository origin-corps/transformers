#include "common.cuh"

#define CUDA_POOL2D_BLOCK_SIZE 256
#define CUDA_POOL2D_WARP_KERNEL_MIN_WINDOW 32

void quant_tensor_cuda_op_pool2d(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
