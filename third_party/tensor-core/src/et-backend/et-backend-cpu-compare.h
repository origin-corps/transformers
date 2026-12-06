#pragma once

#include "quant_tensor_cpu.h"
#include "et-backend-common.h"
#include "quant_tensor_impl.h"

// Configuration for CPU comparison
struct quant_tensor_et_cpu_compare_config {
    bool   enabled;           // Whether to enable CPU comparison
    bool   use_cpu_result;    // Whether to replace ET result with CPU result
    bool   log_differences;   // Whether to log detailed element differences
    float  tolerance;         // Relative tolerance for comparison (default: 1e-5f)
    size_t max_log_elements;  // Maximum number of elements to log (default: 10)
};

// Default configuration
static const quant_tensor_et_cpu_compare_config quant_tensor_et_cpu_compare_default_config = {
    /* .enabled = */ false,
    /* .use_cpu_result = */ false,
    /* .log_differences = */ true,
    /* .tolerance = */ 1e-5f,
    /* .max_log_elements = */ 10
};

// CPU comparison context for a single operation
struct quant_tensor_et_cpu_compare_ctx {
    quant_tensor_backend_t cpu_backend;
    quant_tensor_context * quant_tensor_ctx;
    quant_tensor_tensor *  cpu_src0;
    quant_tensor_tensor *  cpu_src1;
    quant_tensor_tensor *  cpu_src2;
    quant_tensor_tensor *  cpu_dst;
    quant_tensor_cgraph *  cpu_graph;
    void *         cpu_src0_data;
    void *         cpu_src1_data;
    void *         cpu_src2_data;
    void *         cpu_dst_data;
    void *         et_dst_data;
    size_t         src0_size;
    size_t         src1_size;
    size_t         src2_size;
    size_t         dst_size;
};

// Phase 1: Initialize CPU comparison context and copy source buffers (call before ET kernel)
bool quant_tensor_et_cpu_compare_init_pre(quant_tensor_et_cpu_compare_ctx * ctx, const quant_tensor_tensor * node, quant_tensor_op op);

// Phase 2: Execute CPU computation and compare with ET result (call after ET kernel)
bool quant_tensor_et_cpu_compare_compute_and_check(quant_tensor_et_cpu_compare_ctx *          ctx,
                                           const quant_tensor_tensor *                node,
                                           const quant_tensor_et_cpu_compare_config * config);

// Free CPU comparison context resources
void quant_tensor_et_cpu_compare_free(quant_tensor_et_cpu_compare_ctx * ctx);
