#ifndef QUANT_TENSOR_CUDA_CONV3D_CUH
#define QUANT_TENSOR_CUDA_CONV3D_CUH

#include "common.cuh"

void quant_tensor_cuda_op_conv3d(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

#endif
