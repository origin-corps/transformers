#pragma once

#include "common.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool quant_tensor_cuda_should_use_mmq_few(const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, const quant_tensor_tensor * ids, const quant_tensor_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void quant_tensor_cuda_mul_mat_q_few(quant_tensor_backend_cuda_context & ctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, const quant_tensor_tensor * ids, quant_tensor_tensor * dst,
        const quant_tensor_cuda_mm_fusion_args_host * fusion = nullptr);
