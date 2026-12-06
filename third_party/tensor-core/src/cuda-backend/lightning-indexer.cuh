#include "common.cuh"

void quant_tensor_cuda_lightning_indexer(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
bool quant_tensor_cuda_lightning_indexer_supported(int device, const quant_tensor_tensor * dst);
