#pragma once

#include "common.cuh"
#include "quant_tensor_backend_impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool quant_tensor_cuda_should_fuse_mul_mat_vec_q(const quant_tensor_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int quant_tensor_cuda_try_fuse(quant_tensor_backend_cuda_context * cuda_ctx, quant_tensor_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void quant_tensor_cuda_fusion_add_alloc_deps(quant_tensor_backend_cuda_context * cuda_ctx, quant_tensor_cgraph * cgraph, quant_tensor_backend_graph_optimize_params * params);
