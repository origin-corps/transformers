#include "common.cuh"

#define CUDA_IM2COL_BLOCK_SIZE 256

void quant_tensor_cuda_op_im2col(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_cuda_op_im2col_3d(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
