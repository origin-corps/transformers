#include "common.cuh"

#define CUDA_OPT_STEP_ADAMW_BLOCK_SIZE 256

void quant_tensor_cuda_opt_step_adamw(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
