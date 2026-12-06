#pragma once

#include "common.cuh"

bool quant_tensor_cuda_mul_mat_fp8(
        quant_tensor_backend_cuda_context & ctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst,
        const quant_tensor_tensor * weight_scale = nullptr);
