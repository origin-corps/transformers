#pragma once

#include "common.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void quant_tensor_cuda_op_set_rows(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
