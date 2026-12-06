#include "common.cuh"

void quant_tensor_cuda_flash_attn_ext(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

bool quant_tensor_cuda_flash_attn_ext_supported(int device, const quant_tensor_tensor * dst);

size_t quant_tensor_cuda_flash_attn_ext_get_alloc_size(int device, const quant_tensor_tensor * dst);
