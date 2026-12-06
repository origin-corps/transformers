#include "common.cuh"

void quant_tensor_cuda_op_moe_weighted_reduction(quant_tensor_backend_cuda_context & ctx,
                                         const quant_tensor_tensor *         experts,
                                         const quant_tensor_tensor *         expert_scale,
                                         const quant_tensor_tensor *         weights,
                                         quant_tensor_tensor *               dst);
