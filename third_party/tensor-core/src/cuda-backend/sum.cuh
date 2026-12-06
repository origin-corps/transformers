#include "common.cuh"

void sum_f32_cuda(quant_tensor_cuda_pool & pool, const float * x, float * dst, const int64_t ne, cudaStream_t stream);

void quant_tensor_cuda_op_sum(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
