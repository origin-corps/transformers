// Fusion change notice: adapted from the pinned upstream SYCL top-k-mask header
// (ggml/src/ggml-sycl/top-k-mask.hpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843, landed fix fd214da4).
#pragma once

#include "common.hpp"

void quant_tensor_sycl_op_top_k_mask(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
