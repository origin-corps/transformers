#include "et-backend-cpu-compare.h"

#include "cpu-backend/cpu-backend-impl.h"
#include "cpu-backend/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

bool quant_tensor_et_cpu_compare_init_pre(quant_tensor_et_cpu_compare_ctx * ctx, const quant_tensor_tensor * node, quant_tensor_op op) {
    if (!ctx || !node) {
        QUANT_TENSOR_LOG_ERROR("ET: Invalid parameters for CPU compare init\n");
        return false;
    }

    // Clear context
    memset(ctx, 0, sizeof(*ctx));

    // Calculate actual buffer sizes - use backend buffer size for accurate copy
    auto get_tensor_buffer_size = [](const quant_tensor_tensor * tensor) -> size_t {
        if (!tensor) {
            return 0;
        }

        if (tensor->buffer) {
            // Get actual backend buffer size
            size_t buffer_size = quant_tensor_backend_buffer_get_size(tensor->buffer);

            // Use the full buffer size to avoid any truncation issues
            return buffer_size;
        } else {
            // Fallback to logical size if no buffer
            return quant_tensor_nbytes(tensor);
        }
    };

    ctx->src0_size = get_tensor_buffer_size(node->src[0]);
    ctx->src1_size = get_tensor_buffer_size(node->src[1]);
    ctx->src2_size = get_tensor_buffer_size(node->src[2]);
    ctx->dst_size  = get_tensor_buffer_size(node);

    // Allocate CPU buffers for all tensors
    if (ctx->src0_size > 0) {
        ctx->cpu_src0_data = malloc(ctx->src0_size);
        if (!ctx->cpu_src0_data) {
            QUANT_TENSOR_LOG_ERROR("ET: Failed to allocate CPU src0 buffer\n");
            goto cleanup;
        }
    }

    if (ctx->src1_size > 0) {
        ctx->cpu_src1_data = malloc(ctx->src1_size);
        if (!ctx->cpu_src1_data) {
            QUANT_TENSOR_LOG_ERROR("ET: Failed to allocate CPU src1 buffer\n");
            goto cleanup;
        }
    }

    if (ctx->src2_size > 0) {
        ctx->cpu_src2_data = malloc(ctx->src2_size);
        if (!ctx->cpu_src2_data) {
            QUANT_TENSOR_LOG_ERROR("ET: Failed to allocate CPU src2 buffer\n");
            goto cleanup;
        }
    }

    ctx->cpu_dst_data = malloc(ctx->dst_size);
    if (!ctx->cpu_dst_data) {
        QUANT_TENSOR_LOG_ERROR("ET: Failed to allocate CPU dst buffer\n");
        goto cleanup;
    }

    ctx->et_dst_data = malloc(ctx->dst_size);
    if (!ctx->et_dst_data) {
        QUANT_TENSOR_LOG_ERROR("ET: Failed to allocate ET dst buffer\n");
        goto cleanup;
    }

    // Copy data from ET device buffers to CPU host buffers
    if (ctx->src0_size > 0) {
        // Copy logical tensor size - quant_tensor_backend_tensor_get handles stride layout internally
        size_t logical_size = quant_tensor_nbytes(node->src[0]);
        quant_tensor_backend_tensor_get(node->src[0], ctx->cpu_src0_data, 0, logical_size);
    }
    if (ctx->src1_size > 0) {
        size_t logical_size = quant_tensor_nbytes(node->src[1]);
        quant_tensor_backend_tensor_get(node->src[1], ctx->cpu_src1_data, 0, logical_size);
    }
    if (ctx->src2_size > 0) {
        size_t logical_size = quant_tensor_nbytes(node->src[2]);
        quant_tensor_backend_tensor_get(node->src[2], ctx->cpu_src2_data, 0, logical_size);
    }

    // Copy destination data from device (for operations like SET_ROWS that modify existing data)
    // Most ops create new tensors so this is unused, but SET_ROWS requires existing dst data
    {
        size_t logical_size = quant_tensor_nbytes(node);
        quant_tensor_backend_tensor_get(node, ctx->cpu_dst_data, 0, logical_size);
    }

    // Create CPU backend for reference computation
    QUANT_TENSOR_LOG_DEBUG("ET: Creating CPU backend for reference computation\n");
    ctx->cpu_backend = quant_tensor_backend_cpu_init();
    if (!ctx->cpu_backend) {
        QUANT_TENSOR_LOG_ERROR("ET: Failed to create CPU backend\n");
        goto cleanup;
    }

    // Create QUANT_TENSOR context for CPU tensors
    QUANT_TENSOR_LOG_DEBUG("ET: Creating QUANT_TENSOR context for CPU computation\n");
    quant_tensor_init_params ctx_params;
    ctx_params.mem_size   = quant_tensor_tensor_overhead() * 4 + quant_tensor_graph_overhead();  // up to 4 tensors + graph
    ctx_params.mem_buffer = nullptr;
    ctx_params.no_alloc   = true;                                                // We'll manage data ourselves
    ctx->quant_tensor_ctx         = quant_tensor_init(ctx_params);
    if (!ctx->quant_tensor_ctx) {
        QUANT_TENSOR_LOG_ERROR("ET: Failed to create QUANT_TENSOR context\n");
        goto cleanup;
    }

    // Create CPU tensors with proper context
    if (node->src[0]) {
        ctx->cpu_src0 = quant_tensor_new_tensor(ctx->quant_tensor_ctx, node->src[0]->type, QUANT_TENSOR_MAX_DIMS, node->src[0]->ne);
        if (!ctx->cpu_src0) {
            QUANT_TENSOR_LOG_ERROR("ET: Failed to create CPU src0 tensor\n");
            goto cleanup;
        }
        ctx->cpu_src0->data = ctx->cpu_src0_data;
        // Copy stride array (nb) for correct memory layout
        memcpy(ctx->cpu_src0->nb, node->src[0]->nb, sizeof(node->src[0]->nb));
        // Copy op_params if present
        memcpy(ctx->cpu_src0->op_params, node->src[0]->op_params, sizeof(node->src[0]->op_params));
    }

    if (node->src[1]) {
        ctx->cpu_src1 = quant_tensor_new_tensor(ctx->quant_tensor_ctx, node->src[1]->type, QUANT_TENSOR_MAX_DIMS, node->src[1]->ne);
        if (!ctx->cpu_src1) {
            QUANT_TENSOR_LOG_ERROR("ET: Failed to create CPU src1 tensor\n");
            goto cleanup;
        }
        ctx->cpu_src1->data = ctx->cpu_src1_data;
        // Copy stride array (nb) for correct memory layout
        memcpy(ctx->cpu_src1->nb, node->src[1]->nb, sizeof(node->src[1]->nb));
        // Copy op_params if present
        memcpy(ctx->cpu_src1->op_params, node->src[1]->op_params, sizeof(node->src[1]->op_params));
    }

    if (node->src[2]) {
        ctx->cpu_src2 = quant_tensor_new_tensor(ctx->quant_tensor_ctx, node->src[2]->type, QUANT_TENSOR_MAX_DIMS, node->src[2]->ne);
        if (!ctx->cpu_src2) {
            QUANT_TENSOR_LOG_ERROR("ET: Failed to create CPU src2 tensor\n");
            goto cleanup;
        }
        ctx->cpu_src2->data = ctx->cpu_src2_data;
        // Copy stride array (nb) for correct memory layout
        memcpy(ctx->cpu_src2->nb, node->src[2]->nb, sizeof(node->src[2]->nb));
        // Copy op_params if present
        memcpy(ctx->cpu_src2->op_params, node->src[2]->op_params, sizeof(node->src[2]->op_params));
    }

    return true;

cleanup:
    quant_tensor_et_cpu_compare_free(ctx);
    return false;
}

bool quant_tensor_et_cpu_compare_compute_and_check(quant_tensor_et_cpu_compare_ctx *          ctx,
                                           const quant_tensor_tensor *                node,
                                           const quant_tensor_et_cpu_compare_config * config) {
    if (!ctx || !ctx->cpu_backend || !ctx->quant_tensor_ctx || !node || !config) {
        QUANT_TENSOR_LOG_ERROR("ET: Invalid parameters for CPU compute and check\n");
        return false;
    }

    // Create operation-specific CPU destination tensor based on the node's operation
    quant_tensor_op op = node->op;
    switch (op) {
        case QUANT_TENSOR_OP_MUL:
            ctx->cpu_dst = quant_tensor_mul(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1);
            break;
        case QUANT_TENSOR_OP_ADD:
            ctx->cpu_dst = quant_tensor_add(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1);
            break;
        case QUANT_TENSOR_OP_MUL_MAT:
            ctx->cpu_dst = quant_tensor_mul_mat(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1);
            break;
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            // MUL_MAT_ID: Mixture of Experts matrix multiplication
            // src0 (as): expert weight matrices [K, M, n_expert]
            // src1 (b):  activations [K, n_expert_used, batch]
            // src2 (ids): expert selection indices [n_expert_used, batch]
            ctx->cpu_dst = quant_tensor_mul_mat_id(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1, ctx->cpu_src2);
            break;
        case QUANT_TENSOR_OP_ROPE:
            {
                const int32_t * op_params  = (const int32_t *) node->op_params;
                const int32_t   n_dims     = op_params[1];
                const int32_t   mode       = op_params[2];
                const int32_t   n_ctx_orig = op_params[4];
                const float     freq_base  = *((const float *) (op_params + 5));
                const float     freq_scale = *((const float *) (op_params + 6));
                const float     ext_factor = *((const float *) (op_params + 7));
                const float     attn_factor = *((const float *) (op_params + 8));
                const float     beta_fast  = *((const float *) (op_params + 9));
                const float     beta_slow  = *((const float *) (op_params + 10));

                if (mode & QUANT_TENSOR_ROPE_TYPE_MROPE) {
                    int sections[QUANT_TENSOR_MROPE_SECTIONS];
                    memcpy(sections, op_params + 11, sizeof(sections));
                    ctx->cpu_dst = quant_tensor_rope_multi(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1, ctx->cpu_src2,
                                                   n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale,
                                                   ext_factor, attn_factor, beta_fast, beta_slow);
                } else {
                    ctx->cpu_dst = quant_tensor_rope_ext(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1, ctx->cpu_src2,
                                                 n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor,
                                                 attn_factor, beta_fast, beta_slow);
                }
            }
            break;
        case QUANT_TENSOR_OP_RMS_NORM:
            // Extract epsilon parameter from op_params (stored as float)
            {
                float eps;
                memcpy(&eps, node->op_params, sizeof(float));
                ctx->cpu_dst = quant_tensor_rms_norm(ctx->quant_tensor_ctx, ctx->cpu_src0, eps);
            }
            break;
        case QUANT_TENSOR_OP_SQR:
            ctx->cpu_dst = quant_tensor_sqr(ctx->quant_tensor_ctx, ctx->cpu_src0);
            break;
        case QUANT_TENSOR_OP_UNARY:
            {
                quant_tensor_unary_op uop = (quant_tensor_unary_op) quant_tensor_get_op_params_i32(node, 0);
                ctx->cpu_dst      = quant_tensor_unary(ctx->quant_tensor_ctx, ctx->cpu_src0, uop);
            }
            break;
        case QUANT_TENSOR_OP_SUM_ROWS:
            ctx->cpu_dst = quant_tensor_sum_rows(ctx->quant_tensor_ctx, ctx->cpu_src0);
            break;
        case QUANT_TENSOR_OP_MEAN:
            ctx->cpu_dst = quant_tensor_mean(ctx->quant_tensor_ctx, ctx->cpu_src0);
            break;
        case QUANT_TENSOR_OP_CLAMP:
            {
                float clamp_min, clamp_max;
                memcpy(&clamp_min, (const float *) node->op_params + 0, sizeof(float));
                memcpy(&clamp_max, (const float *) node->op_params + 1, sizeof(float));
                ctx->cpu_dst = quant_tensor_clamp(ctx->quant_tensor_ctx, ctx->cpu_src0, clamp_min, clamp_max);
            }
            break;
        case QUANT_TENSOR_OP_GLU:
            // Extract GLU parameters from op_params (split mode only)
            {
                int32_t     glu_op_type = quant_tensor_get_op_params_i32(node, 0);  // GLU variant
                quant_tensor_glu_op glu_op      = (quant_tensor_glu_op) glu_op_type;

                // Only support split tensor mode
                if (!ctx->cpu_src1) {
                    QUANT_TENSOR_LOG_ERROR("ET: GLU CPU comparison requires split tensor mode\n");
                    return false;
                }
                if (glu_op == QUANT_TENSOR_GLU_OP_SWIGLU_CLAMP) {
                    const float limit = quant_tensor_get_op_params_f32(node, 3);
                    ctx->cpu_dst      = quant_tensor_swiglu_clamp(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1, limit);
                } else {
                    ctx->cpu_dst = quant_tensor_glu_split(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1, glu_op);
                }
            }
            break;
        case QUANT_TENSOR_OP_SOFT_MAX:
            {
                // Extract scale and max_bias from op_params
                float scale    = 1.0f;
                float max_bias = 0.0f;
                memcpy(&scale, (const float *) node->op_params + 0, sizeof(float));
                memcpy(&max_bias, (const float *) node->op_params + 1, sizeof(float));

                if (ctx->cpu_src1 || scale != 1.0f || max_bias != 0.0f) {
                    // Use extended softmax when mask or non-default parameters are present
                    ctx->cpu_dst = quant_tensor_soft_max_ext(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1, scale, max_bias);
                } else {
                    // Use simple softmax when no mask and default parameters
                    ctx->cpu_dst = quant_tensor_soft_max(ctx->quant_tensor_ctx, ctx->cpu_src0);
                }

                // Add sinks if present
                if (ctx->cpu_src2) {
                    quant_tensor_soft_max_add_sinks(ctx->cpu_dst, ctx->cpu_src2);
                }
            }
            break;
        case QUANT_TENSOR_OP_GET_ROWS:
            ctx->cpu_dst = quant_tensor_get_rows(ctx->quant_tensor_ctx, ctx->cpu_src0, ctx->cpu_src1);
            break;
        case QUANT_TENSOR_OP_CONT:
            ctx->cpu_dst = quant_tensor_cont(ctx->quant_tensor_ctx, ctx->cpu_src0);
            break;
        case QUANT_TENSOR_OP_SET_ROWS:
            {
                // SET_ROWS operation scatters src0 rows to dst[src1] positions
                // Create destination tensor (this is the "view" that SET_ROWS returns)
                quant_tensor_tensor * cpu_dst_base = quant_tensor_new_tensor(ctx->quant_tensor_ctx, node->type, QUANT_TENSOR_MAX_DIMS, node->ne);
                if (!cpu_dst_base) {
                    QUANT_TENSOR_LOG_ERROR("ET: Failed to create CPU destination base tensor for SET_ROWS\n");
                    return false;
                }
                cpu_dst_base->data = ctx->cpu_dst_data;
                memcpy(cpu_dst_base->nb, node->nb, sizeof(node->nb));

                // Note: cpu_dst_data already contains the pre-existing destination data from device
                // SET_ROWS will update specific rows, leaving others unchanged

                // Perform SET_ROWS operation: returns a view that scatters src0 rows to dst[src1] positions
                ctx->cpu_dst = quant_tensor_set_rows(ctx->quant_tensor_ctx, cpu_dst_base, ctx->cpu_src0, ctx->cpu_src1);
            }
            break;
        default:
            QUANT_TENSOR_LOG_ERROR("ET: Unsupported operation %s for CPU comparison\n", quant_tensor_op_name(op));
            return false;
    }

    if (!ctx->cpu_dst) {
        QUANT_TENSOR_LOG_ERROR("ET: Failed to create CPU destination tensor for operation %s\n", quant_tensor_op_name(op));
        return false;
    }

    ctx->cpu_dst->data = ctx->cpu_dst_data;
    // Copy stride array (nb) for correct memory layout - except for CONT which should keep contiguous strides
    if (op != QUANT_TENSOR_OP_CONT) {
        memcpy(ctx->cpu_dst->nb, node->nb, sizeof(node->nb));
    }
    // For CONT operations, keep the contiguous strides created by quant_tensor_cont()

    // Create minimal computation graph
    ctx->cpu_graph = quant_tensor_new_graph_custom(ctx->quant_tensor_ctx, 1, false);
    if (!ctx->cpu_graph) {
        QUANT_TENSOR_LOG_ERROR("ET: Failed to create CPU computation graph\n");
        return false;
    }
    ctx->cpu_graph->nodes[0] = ctx->cpu_dst;
    ctx->cpu_graph->n_nodes  = 1;

    // Log input data for debugging if enabled
    if (config && config->log_differences) {
        if (ctx->cpu_src0_data && ctx->src0_size >= 4) {
            QUANT_TENSOR_LOG_DEBUG("ET: CPU src0 first few bytes: %02x %02x %02x %02x\n", ((uint8_t *) ctx->cpu_src0_data)[0],
                           ((uint8_t *) ctx->cpu_src0_data)[1], ((uint8_t *) ctx->cpu_src0_data)[2],
                           ((uint8_t *) ctx->cpu_src0_data)[3]);
        }
        if (ctx->cpu_src1_data && ctx->src1_size >= 16) {
            QUANT_TENSOR_LOG_DEBUG("ET: CPU src1 first few floats: %.6f %.6f %.6f %.6f\n", ((float *) ctx->cpu_src1_data)[0],
                           ((float *) ctx->cpu_src1_data)[1], ((float *) ctx->cpu_src1_data)[2],
                           ((float *) ctx->cpu_src1_data)[3]);
        }
    }

    // Compute using CPU backend
    quant_tensor_status cpu_result = quant_tensor_backend_graph_compute(ctx->cpu_backend, ctx->cpu_graph);

    if (cpu_result != QUANT_TENSOR_STATUS_SUCCESS) {
        QUANT_TENSOR_LOG_ERROR("ET: CPU reference computation failed with status %d\n", cpu_result);
        return false;
    }

    // Log output data for debugging if enabled
    if (config && config->log_differences && ctx->dst_size >= 16) {
        QUANT_TENSOR_LOG_DEBUG("ET: CPU dst first few floats after computation: %.6f %.6f %.6f %.6f\n",
                       ((float *) ctx->cpu_dst_data)[0], ((float *) ctx->cpu_dst_data)[1],
                       ((float *) ctx->cpu_dst_data)[2], ((float *) ctx->cpu_dst_data)[3]);
    }

    // Now copy ET device destination to host for comparison
    size_t dst_logical_size = quant_tensor_nbytes(node);
    quant_tensor_backend_tensor_get(node, ctx->et_dst_data, 0, dst_logical_size);

    if (config->log_differences) {
        size_t num_elements = quant_tensor_nelements(node);
        size_t max_log      = std::min(num_elements, config->max_log_elements);

        // Check if this is an elementwise operation that can show src inputs
        bool    is_elementwise = (op == QUANT_TENSOR_OP_MUL || op == QUANT_TENSOR_OP_ADD || op == QUANT_TENSOR_OP_GLU);
        float * cpu_src0_float = is_elementwise ? (float *) ctx->cpu_src0_data : nullptr;
        float * cpu_src1_float = is_elementwise ? (float *) ctx->cpu_src1_data : nullptr;

        // Helper to get float value from tensor data (handles f16 and f32)
        auto get_float = [](const void * data, size_t idx, quant_tensor_type type) -> float {
            if (type == QUANT_TENSOR_TYPE_F16) {
                const quant_tensor_fp16_t * fp16_data = (const quant_tensor_fp16_t *) data;
                return quant_tensor_fp16_to_fp32(fp16_data[idx]);
            }

            const float * float_data = (const float *) data;
            return float_data[idx];
        };

        // Compare all elements but log only the first max_log_elements
        bool   matches          = true;
        size_t total_mismatches = 0;

        // First pass: check all elements for mismatches
        for (size_t i = 0; i < num_elements; i++) {
            float cpu_val  = get_float(ctx->cpu_dst_data, i, node->type);
            float et_val   = get_float(ctx->et_dst_data, i, node->type);
            float diff     = fabsf(cpu_val - et_val);
            float rel_diff = diff / (fabsf(cpu_val) + 1e-8f);

            if (rel_diff > config->tolerance) {
                matches = false;
                total_mismatches++;
            }
        }

        // Second pass: log detailed info for first max_log elements only
        for (size_t i = 0; i < max_log; i++) {
            float cpu_val = get_float(ctx->cpu_dst_data, i, node->type);
            float et_val  = get_float(ctx->et_dst_data, i, node->type);
            float diff    = fabsf(cpu_val - et_val);

            if (is_elementwise && cpu_src0_float && cpu_src1_float) {
                QUANT_TENSOR_LOG_DEBUG("ET: [%zu] src0=%.6f, src1=%.6f -> CPU=%.6f, ET=%.6f, diff=%.6f\n", i, cpu_src0_float[i],
                               cpu_src1_float[i], cpu_val, et_val, diff);
            } else if (is_elementwise && cpu_src0_float) {
                QUANT_TENSOR_LOG_DEBUG("ET: [%zu] src0=%.6f -> CPU=%.6f, ET=%.6f, diff=%.6f\n", i, cpu_src0_float[i], cpu_val,
                               et_val, diff);
            } else {
                QUANT_TENSOR_LOG_DEBUG("ET: [%zu] CPU=%.6f, ET=%.6f, diff=%.6f\n", i, cpu_val, et_val, diff);
            }
        }

        // Check some elements from the middle and end for full coverage
        if (num_elements > max_log) {
            size_t mid     = num_elements / 2;
            size_t end     = num_elements - 1;
            float  cpu_mid = get_float(ctx->cpu_dst_data, mid, node->type);
            float  et_mid  = get_float(ctx->et_dst_data, mid, node->type);
            float  cpu_end = get_float(ctx->cpu_dst_data, end, node->type);
            float  et_end  = get_float(ctx->et_dst_data, end, node->type);

            QUANT_TENSOR_LOG_DEBUG("ET: Middle element [%zu]: CPU=%.6f, ET=%.6f\n", mid, cpu_mid, et_mid);
            QUANT_TENSOR_LOG_DEBUG("ET: Last element [%zu]: CPU=%.6f, ET=%.6f\n", end, cpu_end, et_end);
        }

        QUANT_TENSOR_LOG_DEBUG("ET: Results %s (%zu/%zu elements match within tolerance %.6f)\n", matches ? "MATCH" : "DIFFER",
                       num_elements - total_mismatches, num_elements, config->tolerance);
    }

    // Copy CPU result to device if flag is set
    if (config->use_cpu_result) {
        QUANT_TENSOR_LOG_DEBUG("ET: Overwriting ET device result with CPU result for correct inference\n");
        size_t dst_logical_size = quant_tensor_nbytes(node);
        quant_tensor_backend_tensor_set(const_cast<quant_tensor_tensor *>(node), ctx->cpu_dst_data, 0, dst_logical_size);
        QUANT_TENSOR_LOG_DEBUG("ET: CPU result copied to ET device buffer\n");
    }

    return true;
}

void quant_tensor_et_cpu_compare_free(quant_tensor_et_cpu_compare_ctx * ctx) {
    if (!ctx) {
        return;
    }

    if (ctx->cpu_src0_data) {
        free(ctx->cpu_src0_data);
        ctx->cpu_src0_data = nullptr;
    }
    if (ctx->cpu_src1_data) {
        free(ctx->cpu_src1_data);
        ctx->cpu_src1_data = nullptr;
    }
    if (ctx->cpu_src2_data) {
        free(ctx->cpu_src2_data);
        ctx->cpu_src2_data = nullptr;
    }
    if (ctx->cpu_dst_data) {
        free(ctx->cpu_dst_data);
        ctx->cpu_dst_data = nullptr;
    }
    if (ctx->et_dst_data) {
        free(ctx->et_dst_data);
        ctx->et_dst_data = nullptr;
    }

    if (ctx->quant_tensor_ctx) {
        quant_tensor_free(ctx->quant_tensor_ctx);
        ctx->quant_tensor_ctx = nullptr;
    }

    if (ctx->cpu_backend) {
        quant_tensor_backend_free(ctx->cpu_backend);
        ctx->cpu_backend = nullptr;
    }

    // Clear pointers
    ctx->cpu_src0  = nullptr;
    ctx->cpu_src1  = nullptr;
    ctx->cpu_src2  = nullptr;
    ctx->cpu_dst   = nullptr;
    ctx->cpu_graph = nullptr;
}
