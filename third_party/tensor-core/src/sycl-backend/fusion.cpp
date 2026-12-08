#include "fusion.hpp"
#include "binbcast.hpp"

#include <algorithm>

// mul_mat(gate) + mul_mat(up) + GLU: graph shape and tensor properties only. Backend state
// (weight layout, split buffers, DMMV) is checked by quant_tensor_sycl_op_mul_mat_glu_fused().
static bool quant_tensor_sycl_should_fuse_mul_mat_glu(const quant_tensor_tensor * gate, const quant_tensor_tensor * up,
                                              const quant_tensor_tensor * glu) {
    // the fused epilogue implements these two; the rest fall back to the standalone GLU kernels
    const quant_tensor_glu_op glu_op = quant_tensor_get_glu_op(glu);
    if (glu_op != QUANT_TENSOR_GLU_OP_SWIGLU && glu_op != QUANT_TENSOR_GLU_OP_GEGLU) {
        return false;
    }

    // the kernel always treats src[0] as the activated operand and src[1] as the multiplier
    if (quant_tensor_get_op_params_i32(glu, 1) /* swapped */) {
        return false;
    }

    if (quant_tensor_get_src_scale(gate, 0) != nullptr || quant_tensor_get_src_scale(up, 0) != nullptr) {
        return false;
    }

    const quant_tensor_tensor * wu  = up->src[0];
    const quant_tensor_tensor * wg  = gate->src[0];
    const quant_tensor_tensor * act = up->src[1];

    // one activation and one output indexing must serve both weights; the block types
    // may differ, since the plain-layout fused kernel runs each operand's own vec_dot
    // (different types then imply different byte strides, so only the shape must agree)
    if (!quant_tensor_are_same_shape(wu, wg)) {
        return false;
    }
    if (act != gate->src[1]) {
        return false;
    }

    // fused K-quant GEMVs walk whole QK_K super-blocks: the reorder kernel covers same-type
    // q4_K, the plain-layout kernel covers q5_K / iq4_xs pairs incl. mixed gate/up types
    const bool reorder_pair = wu->type == QUANT_TENSOR_TYPE_Q4_K && wg->type == QUANT_TENSOR_TYPE_Q4_K;
    const bool plain_pair   = (wu->type == QUANT_TENSOR_TYPE_Q5_K || wu->type == QUANT_TENSOR_TYPE_IQ4_XS) &&
                            (wg->type == QUANT_TENSOR_TYPE_Q5_K || wg->type == QUANT_TENSOR_TYPE_IQ4_XS);
#ifdef QUANT_TENSOR_SYCL_MMVQ_HAS_XMX
    // same-type pairs of the types of the XMX kernels, which also take a few more columns
    // (the XMX kernels walk whole QK_K super-blocks, so they need rows of a multiple of QK_K)
    const bool xmx_pair = wu->type == wg->type && quant_tensor_sycl_xmx_supports_type(wu->type) && wu->ne[0] % QK_K == 0;
#else
    const bool xmx_pair = false;
#endif // QUANT_TENSOR_SYCL_MMVQ_HAS_XMX
    // the ESIMD kernel covers same-type q2_K..q6_K and q8_0, single column only (as unfused DMMV)
#ifdef QUANT_TENSOR_SYCL_DMMV_HAS_ESIMD
    const bool esimd_pair   = g_quant_tensor_sycl_enable_esimd && wu->type == wg->type && act->ne[1] == 1 &&
                            (wu->type == QUANT_TENSOR_TYPE_Q2_K || wu->type == QUANT_TENSOR_TYPE_Q3_K || wu->type == QUANT_TENSOR_TYPE_Q4_K ||
                             wu->type == QUANT_TENSOR_TYPE_Q5_K || wu->type == QUANT_TENSOR_TYPE_Q6_K || wu->type == QUANT_TENSOR_TYPE_Q8_0);
#else
    const bool esimd_pair   = false;
#endif
    // q8_0 rows are walked in 32-wide blocks, so they only need to be a multiple of QK8_0
    const int64_t row_align = esimd_pair && wu->type == QUANT_TENSOR_TYPE_Q8_0 ? QK8_0 : QK_K;
    if ((!reorder_pair && !plain_pair && !xmx_pair && !esimd_pair) || wu->ne[0] % row_align != 0) {
        return false;
    }

    // one 2D reorder-layout matrix in, a plain column stride out: no broadcast or padding
    if (!quant_tensor_is_contiguous(wu) || !quant_tensor_is_contiguous(wg) || !quant_tensor_is_contiguous(act) ||
        !quant_tensor_is_contiguous(glu)) {
        return false;
    }
    if (act->type != QUANT_TENSOR_TYPE_F32 || glu->type != QUANT_TENSOR_TYPE_F32) {
        return false;
    }
    if (act->ne[2] != 1 || act->ne[3] != 1 || wu->ne[2] != 1 || wu->ne[3] != 1) {
        return false;
    }
    // the kernel writes rows [0, wu->ne[1]) of each glu column, strided by glu->ne[0]
    if (glu->ne[0] != wu->ne[1] || glu->ne[1] != act->ne[1]) {
        return false;
    }
    // mat-vec only: one column per decoded token, up to the batch the reorder kernels cover
    const int max_cols = xmx_pair ? std::max(MMVQ_MAX_BATCH_SIZE, g_quant_tensor_sycl_xmx_glu_max_cols) : MMVQ_MAX_BATCH_SIZE;
    if (act->ne[1] > max_cols) {
        return false;
    }

    return true;
}

// the unary ops the fused unary chains in element_wise.cpp have a functor for
static bool quant_tensor_sycl_fused_unary_has_kernel(quant_tensor_unary_op unary_op) {
    return unary_op == QUANT_TENSOR_UNARY_OP_SILU || unary_op == QUANT_TENSOR_UNARY_OP_SIGMOID ||
           unary_op == QUANT_TENSOR_UNARY_OP_SOFTPLUS;
}

bool quant_tensor_sycl_can_fuse(const quant_tensor_cgraph * cgraph, int node_idx, std::initializer_list<enum quant_tensor_op> ops,
                        std::initializer_list<enum quant_tensor_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), QUANT_TENSOR_OP_UNARY);
    QUANT_TENSOR_ASSERT(unary_ops.size() == num_unary);
#endif

    if (!g_quant_tensor_sycl_enable_fusion) {
        return false;
    }

    // gate and up are siblings, not a chain, so quant_tensor_can_fuse cannot express this: use the
    // subgraph form with the GLU as the only materialised output.
    if (ops.size() == 3 && ops.begin()[0] == QUANT_TENSOR_OP_MUL_MAT && ops.begin()[1] == QUANT_TENSOR_OP_MUL_MAT &&
        ops.begin()[2] == QUANT_TENSOR_OP_GLU) {
        if (!quant_tensor_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
            return false;
        }

        const quant_tensor_tensor * glu  = cgraph->nodes[node_idx + 2];
        const quant_tensor_tensor * gate = glu->src[0];
        const quant_tensor_tensor * up   = glu->src[1];

        // don't assume which of the two mat-muls is the gate; infer it from the GLU's operands
        const bool ok = (gate == cgraph->nodes[node_idx] && up == cgraph->nodes[node_idx + 1]) ||
                        (gate == cgraph->nodes[node_idx + 1] && up == cgraph->nodes[node_idx]);
        if (!ok) {
            return false;
        }

        return quant_tensor_sycl_should_fuse_mul_mat_glu(gate, up, glu);
    }

    // the residual sum stays materialised (a later residual add reads it), so quant_tensor_can_fuse cannot
    // express this either: the add and the mul are the subgraph's outputs
    if (ops.size() == 3 && ops.begin()[0] == QUANT_TENSOR_OP_ADD && ops.begin()[1] == QUANT_TENSOR_OP_RMS_NORM &&
        ops.begin()[2] == QUANT_TENSOR_OP_MUL) {
        if (!quant_tensor_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx, node_idx + 2 })) {
            return false;
        }

        const quant_tensor_tensor * add = cgraph->nodes[node_idx];
        if (cgraph->nodes[node_idx + 1]->src[0] != add) {
            return false;
        }

        // the fused kernel does not broadcast the add
        if (add->src[0]->type != QUANT_TENSOR_TYPE_F32 || add->src[1]->type != QUANT_TENSOR_TYPE_F32 || add->type != QUANT_TENSOR_TYPE_F32 ||
            !quant_tensor_are_same_shape(add->src[0], add) || !quant_tensor_are_same_shape(add->src[1], add)) {
            return false;
        }

        return quant_tensor_sycl_can_fuse(cgraph, node_idx + 1, { QUANT_TENSOR_OP_RMS_NORM, QUANT_TENSOR_OP_MUL }, {});
    }

    if (!quant_tensor_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == QUANT_TENSOR_OP_RMS_NORM && ops.begin()[1] == QUANT_TENSOR_OP_MUL) {
        if (ops.size() == 3 && ops.begin()[2] != QUANT_TENSOR_OP_ADD) {
            return false;
        }

        const quant_tensor_tensor * rms_norm = cgraph->nodes[node_idx];
        const quant_tensor_tensor * mul      = cgraph->nodes[node_idx + 1];
        const quant_tensor_tensor * add      = ops.size() == 3 ? cgraph->nodes[node_idx + 2] : nullptr;

        QUANT_TENSOR_ASSERT(rms_norm->src[0]->type == QUANT_TENSOR_TYPE_F32);
        QUANT_TENSOR_ASSERT(rms_norm->type == QUANT_TENSOR_TYPE_F32);

        if (mul->src[0]->type != QUANT_TENSOR_TYPE_F32 ||
            mul->src[1]->type != QUANT_TENSOR_TYPE_F32 ||
            mul->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }

        // if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !quant_tensor_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        const quant_tensor_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        // the fused kernel indexes the weight as mul[col], so it must span ncols contiguously
        if (mul_w->ne[0] != rms_norm->ne[0] || mul_w->nb[0] != quant_tensor_type_size(mul_w->type)) {
            return false;
        }

        if (!quant_tensor_is_contiguous_rows(mul->src[0]) || !quant_tensor_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add != nullptr) {
            if (add->src[0]->type != QUANT_TENSOR_TYPE_F32 ||
                add->src[1]->type != QUANT_TENSOR_TYPE_F32 ||
                add->type != QUANT_TENSOR_TYPE_F32) {
                return false;
            }

            // the fused kernel indexes the residual as add[col] and does not broadcast it
            const quant_tensor_tensor * add_w = (add->src[0] == mul) ? add->src[1] : add->src[0];
            if (!quant_tensor_are_same_shape(add_w, add)) {
                return false;
            }

            if (!quant_tensor_is_contiguous(add->src[0]) || !quant_tensor_is_contiguous_rows(add->src[1])) {
                return false;
            }
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == QUANT_TENSOR_OP_ADD && ops.begin()[1] == QUANT_TENSOR_OP_ADD) {
        const quant_tensor_tensor * add0 = cgraph->nodes[node_idx];
        const quant_tensor_tensor * add1 = cgraph->nodes[node_idx + 1];
        // quant_tensor_can_fuse already guarantees add1 consumes add0 and that add0 has a single use.
        // Keep the CUDA association: the running sum is src0 of the next ADD so the fused
        // float fold matches two sequential add() launches.
        if (add1->src[0] != add0) {
            return false;
        }

        const quant_tensor_tensor * c = add1->src[1];
        if (!quant_tensor_sycl_add_kernel_supports(add0->src[0]->type, add0->src[1]->type, add0->type) ||
            !quant_tensor_sycl_add_kernel_supports(add0->type, c->type, add1->type)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == QUANT_TENSOR_OP_UNARY && ops.begin()[1] == QUANT_TENSOR_OP_MUL &&
        unary_ops.size() == 1) {
        const quant_tensor_tensor * unary = cgraph->nodes[node_idx];
        const quant_tensor_tensor * mul   = cgraph->nodes[node_idx + 1];

        const quant_tensor_unary_op unary_op = quant_tensor_get_unary_op(unary);
        if (unary_op != unary_ops.begin()[0]) {
            return false;
        }

        if (!quant_tensor_sycl_fused_unary_has_kernel(unary_op)) {
            return false;
        }

        if (unary->type != QUANT_TENSOR_TYPE_F32 && unary->type != QUANT_TENSOR_TYPE_F16) {
            return false;
        }

        const quant_tensor_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }

        // one row stride per source comes from nb[1], so rows must be contiguous and equally
        // shaped; the destination is written flat, so it must be fully contiguous
        if (!quant_tensor_is_contiguous_1(unary->src[0]) || !quant_tensor_is_contiguous_1(other) ||
            !quant_tensor_are_same_shape(other, unary) || !quant_tensor_is_contiguous(mul)) {
            return false;
        }

        // the 32-bit fastdiv is inexact past 2^31; decline, the unfused path handles it
        if (quant_tensor_nelements(mul) >= ((int64_t) 1 << 31)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == QUANT_TENSOR_OP_SSM_CONV && ops.begin()[1] == QUANT_TENSOR_OP_UNARY &&
        unary_ops.size() == 1 && unary_ops.begin()[0] == QUANT_TENSOR_UNARY_OP_SILU) {
        const quant_tensor_tensor * ssm_conv = cgraph->nodes[node_idx];
        const quant_tensor_tensor * silu     = cgraph->nodes[node_idx + 1];

        if (quant_tensor_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }
        if (ssm_conv->type != QUANT_TENSOR_TYPE_F32 || silu->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }
        // the fused kernel writes the SiLU output with dense strides, so it must be contiguous
        if (!quant_tensor_is_contiguous(silu)) {
            return false;
        }

        return true;
    }

    // ADD(bias) + UNARY + MUL(scale): the delta-net alpha gate, softplus(alpha + dt) * a.
    // The broadcast is what stops the same-shape UNARY + MUL branch above firing past one token.
    if (ops.size() == 3 && ops.begin()[0] == QUANT_TENSOR_OP_ADD && ops.begin()[1] == QUANT_TENSOR_OP_UNARY &&
        ops.begin()[2] == QUANT_TENSOR_OP_MUL && unary_ops.size() == 1) {
        const quant_tensor_tensor * add   = cgraph->nodes[node_idx];
        const quant_tensor_tensor * unary = cgraph->nodes[node_idx + 1];
        const quant_tensor_tensor * mul   = cgraph->nodes[node_idx + 2];

        const quant_tensor_unary_op unary_op = quant_tensor_get_unary_op(unary);
        if (unary_op != unary_ops.begin()[0]) {
            return false;
        }

        if (!quant_tensor_sycl_fused_unary_has_kernel(unary_op)) {
            return false;
        }

        // quant_tensor_can_fuse() has already pinned the chain: unary consumes add, mul consumes
        // unary, add and unary have one use each, and all three have the same shape
        const quant_tensor_tensor * a     = add->src[0];
        const quant_tensor_tensor * bias  = add->src[1];
        const quant_tensor_tensor * scale = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];

        if (a->type != QUANT_TENSOR_TYPE_F32 || bias->type != QUANT_TENSOR_TYPE_F32 ||
            scale->type != QUANT_TENSOR_TYPE_F32 || mul->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }

        // the activation and the destination are indexed flat
        if (!quant_tensor_is_contiguous(a) || !quant_tensor_is_contiguous(mul) || !quant_tensor_are_same_shape(a, mul)) {
            return false;
        }

        // the kernel reads the bias and the scale as v[col], so each must be a single
        // contiguous row spanning ne0
        if (bias->ne[0] != a->ne[0] || scale->ne[0] != a->ne[0] ||
            quant_tensor_nrows(bias) != 1 || quant_tensor_nrows(scale) != 1 ||
            !quant_tensor_is_contiguous(bias) || !quant_tensor_is_contiguous(scale)) {
            return false;
        }

        // the 32-bit fastdiv is inexact past 2^31; decline, the unfused path handles it
        if (quant_tensor_nelements(mul) >= ((int64_t) 1 << 31)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == QUANT_TENSOR_OP_SSM_CONV && ops.begin()[1] == QUANT_TENSOR_OP_ADD &&
        ops.begin()[2] == QUANT_TENSOR_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == QUANT_TENSOR_UNARY_OP_SILU) {
        const quant_tensor_tensor * ssm_conv = cgraph->nodes[node_idx];
        const quant_tensor_tensor * add      = cgraph->nodes[node_idx + 1];
        const quant_tensor_tensor * silu     = cgraph->nodes[node_idx + 2];

        if (quant_tensor_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }
        if (ssm_conv->type != QUANT_TENSOR_TYPE_F32 || add->type != QUANT_TENSOR_TYPE_F32 || silu->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }
        // the fused kernel writes the SiLU output with dense strides, so it must be contiguous
        if (!quant_tensor_is_contiguous(silu)) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias
        const quant_tensor_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != QUANT_TENSOR_TYPE_F32 || !quant_tensor_is_contiguous(bias)) {
            return false;
        }
        if (quant_tensor_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == QUANT_TENSOR_OP_RMS_NORM && ops.begin()[1] == QUANT_TENSOR_OP_SCALE) {
        const quant_tensor_tensor * rms_norm = cgraph->nodes[node_idx];
        const quant_tensor_tensor * scale    = cgraph->nodes[node_idx + 1];
        QUANT_TENSOR_ASSERT(rms_norm->src[0]->type == QUANT_TENSOR_TYPE_F32);
        QUANT_TENSOR_ASSERT(rms_norm->type == QUANT_TENSOR_TYPE_F32);
        if (scale->src[0]->type != QUANT_TENSOR_TYPE_F32 || scale->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }
        // the fused kernel reads/writes rows flat like the unfused pair
        if (!quant_tensor_is_contiguous_rows(rms_norm) || !quant_tensor_is_contiguous_rows(scale)) {
            return false;
        }
        return true;
    }
    return false;
}
