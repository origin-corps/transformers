#include "common.cuh"

#define CUDA_ARGSORT_BLOCK_SIZE 1024

void quant_tensor_cuda_op_argsort(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

int quant_tensor_cuda_chunk_nrows(const size_t row_bytes, const int64_t nrows);

#ifdef QUANT_TENSOR_CUDA_USE_CUB
void argsort_f32_i32_cuda_cub(quant_tensor_cuda_pool & pool,
                              const float *    x,
                              int *            dst,
                              const int        ncols,
                              const int        nrows,
                              quant_tensor_sort_order  order,
                              cudaStream_t     stream);
#endif  // QUANT_TENSOR_CUDA_USE_CUB
void argsort_f32_i32_cuda_bitonic(const float *   x,
                                  int *           dst,
                                  const int       ncols,
                                  const int       nrows,
                                  quant_tensor_sort_order order,
                                  cudaStream_t    stream);
