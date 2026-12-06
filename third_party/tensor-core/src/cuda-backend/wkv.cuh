#include "common.cuh"

#define CUDA_WKV_BLOCK_SIZE 64

void quant_tensor_cuda_op_rwkv_wkv6(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_rwkv_wkv7(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
