#pragma once

#include "common.hpp"

void quant_tensor_sycl_ssm_conv(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_ssm_conv_fused(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst, quant_tensor_tensor * add, quant_tensor_tensor * silu_dst);

#define QUANT_TENSOR_SYCL_CONV_WINDOW_MAX_SLOTS 8

// Match the recurrent window, rollback cache copies, convolution and SiLU.
struct quant_tensor_sycl_conv_window_match {
    const quant_tensor_tensor * concat   = nullptr;
    quant_tensor_tensor *       conv     = nullptr;
    quant_tensor_tensor *       add      = nullptr;
    quant_tensor_tensor *       silu     = nullptr;
    int                 conv_idx = -1;
    int                 last_idx = -1;  // the silu node: the last node the kernel writes
    int                 n_slots  = 0;
    const quant_tensor_tensor * cont[QUANT_TENSOR_SYCL_CONV_WINDOW_MAX_SLOTS] = {};
    const quant_tensor_tensor * cpy[QUANT_TENSOR_SYCL_CONV_WINDOW_MAX_SLOTS]  = {};
};

// Purely structural, so graph_optimize and the compute loop see the same answer.
bool quant_tensor_sycl_match_conv_window(const quant_tensor_cgraph * cgraph, int node_idx, quant_tensor_sycl_conv_window_match & m);
void quant_tensor_sycl_ssm_conv_window(quant_tensor_backend_sycl_context & ctx, const quant_tensor_sycl_conv_window_match & m);
