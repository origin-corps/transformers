#include "common.cuh"

// internal ops (custom ops without a function, see quant_tensor_custom_4d)

bool quant_tensor_cuda_internal_op_supported(const quant_tensor_tensor * op);

// false if the node is not an internal op of this backend
bool quant_tensor_cuda_op_internal(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
