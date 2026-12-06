#include "common.cuh"

void quant_tensor_cuda_op_ssm_conv(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst, quant_tensor_tensor * bias_add_node = nullptr, quant_tensor_tensor * silu_dst = nullptr);
