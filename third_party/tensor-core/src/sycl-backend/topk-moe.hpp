#ifndef QUANT_TENSOR_SYCL_TOPK_MOE_HPP
#define QUANT_TENSOR_SYCL_TOPK_MOE_HPP

#include "common.hpp"

// Detect a fusable op subgraph starting at cgraph node `i` and, if found, dispatch the fused
// kernel. Returns the number of *following* nodes consumed (0 = no fusion applies at i).
int quant_tensor_sycl_fuse(quant_tensor_backend_sycl_context & ctx, quant_tensor_cgraph * cgraph, int i);

int quant_tensor_sycl_fuse_topk_moe(quant_tensor_backend_sycl_context & ctx, quant_tensor_cgraph * cgraph, int i);

#endif  // QUANT_TENSOR_SYCL_TOPK_MOE_HPP
