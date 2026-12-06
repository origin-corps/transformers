#pragma once

#include "cuda-backend/common.cuh"
#include "quant_tensor.h"

// Asynchronously copies data from src tensor to dst tensor using the provided context.
// Returns a musaError_t indicating success or failure.
musaError_t mudnnMemcpyAsync(
    quant_tensor_backend_cuda_context &ctx,
    const quant_tensor_tensor *dst,
    const quant_tensor_tensor *src
);
