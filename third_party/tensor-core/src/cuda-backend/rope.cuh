#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void quant_tensor_cuda_op_rope(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_rope_back(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_rope_fused(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst, quant_tensor_tensor * set_rows);

void quant_tensor_cuda_op_rms_norm_mul_rope_fused(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * rms_norm, quant_tensor_tensor * mul, quant_tensor_tensor * rope, quant_tensor_tensor * set_rows);
