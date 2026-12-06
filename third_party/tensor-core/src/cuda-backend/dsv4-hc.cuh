#include "common.cuh"
#include "quant_tensor.h"

void quant_tensor_cuda_op_dsv4_hc_comb(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_cuda_op_dsv4_hc_pre(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void quant_tensor_cuda_op_dsv4_hc_post(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst,
        const quant_tensor_tensor * gate_scale_in = nullptr, const quant_tensor_tensor * gate_scale_out = nullptr);
