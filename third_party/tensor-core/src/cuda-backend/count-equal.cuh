#include "common.cuh"

#define CUDA_COUNT_EQUAL_CHUNK_SIZE 128

void quant_tensor_cuda_count_equal(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
