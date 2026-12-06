#include "common.cuh"

void quant_tensor_cuda_op_repeat(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_cuda_op_add(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_cuda_op_sub(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_cuda_op_mul(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_cuda_op_div(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_repeat_back(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_fused_add(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst, int n_fuse);
void quant_tensor_cuda_op_fused_mul(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst, int n_fuse);
