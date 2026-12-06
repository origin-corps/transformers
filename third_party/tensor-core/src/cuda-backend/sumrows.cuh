#include "common.cuh"

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream);
void quant_tensor_cuda_op_sum_rows(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
