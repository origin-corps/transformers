#include "common.cuh"

// Fusion entry point. Caller supplies x/a/inv_b explicitly.
void quant_tensor_cuda_op_snake_fused(quant_tensor_backend_cuda_context & ctx,
                              const quant_tensor_tensor * x,
                              const quant_tensor_tensor * a,
                              const quant_tensor_tensor * inv_b,
                              quant_tensor_tensor *       dst);
