#include "common.cuh"

bool quant_tensor_cuda_op_mul_mat_use_fwht(const struct quant_tensor_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool quant_tensor_cuda_op_fwht(quant_tensor_backend_cuda_context & ctx, const quant_tensor_tensor * src, quant_tensor_tensor * dst);
