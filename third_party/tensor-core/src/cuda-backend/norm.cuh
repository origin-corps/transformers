#include "common.cuh"

void quant_tensor_cuda_op_norm(quant_tensor_backend_cuda_context & ctx,
                       quant_tensor_tensor *               dst,
                       quant_tensor_tensor *               mul = nullptr,
                       quant_tensor_tensor *               add = nullptr);

void quant_tensor_cuda_op_group_norm(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_rms_norm(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_rms_norm_fused(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst, quant_tensor_tensor * mul_tensor);

void quant_tensor_cuda_op_rms_norm_scale_fused(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst, quant_tensor_tensor * scale_tensor);

void quant_tensor_cuda_op_rms_norm_fused_add(quant_tensor_backend_cuda_context & ctx,
                                     quant_tensor_tensor *               dst,
                                     quant_tensor_tensor *               mul_tensor,
                                     quant_tensor_tensor *               add_tensor);

void quant_tensor_cuda_op_rms_norm_back(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_l2_norm(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void quant_tensor_cuda_op_l2_clip(quant_tensor_backend_cuda_context & ctx, const quant_tensor_tensor * x, const quant_tensor_tensor * w, const quant_tensor_tensor * l2_norm,
        const quant_tensor_tensor * scale, const quant_tensor_tensor * f, quant_tensor_tensor * dst);
