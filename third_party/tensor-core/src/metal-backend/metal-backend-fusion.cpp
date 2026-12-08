#include "metal-backend-fusion.h"

#include "metal-backend-common.h"
#include "metal-backend-device.h"

#include "quant_tensor_backend_impl.h"
#include "quant_tensor_impl.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<quant_tensor_op> quant_tensor_metal_fusion_filter_ops(const std::vector<quant_tensor_op> & ops_all) {
    std::vector<quant_tensor_op> ops;

    for (quant_tensor_op op : ops_all) {
        if (!quant_tensor_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct quant_tensor_metal_fusion {
    quant_tensor_metal_fusion_id id;

    std::vector<quant_tensor_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<quant_tensor_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + quant_tensor_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of quant_tensor_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct quant_tensor_metal_fusion   * fusion,
                  const struct quant_tensor_tensor * const * nodes,
                  const struct quant_tensor_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        quant_tensor_metal_fusion_mode       mode);

    quant_tensor_metal_fusion(
            quant_tensor_metal_fusion_id id,
            const std::vector<quant_tensor_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct quant_tensor_metal_fusion   * fusion,
                          const struct quant_tensor_tensor * const * nodes,
                          const struct quant_tensor_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                quant_tensor_metal_fusion_mode       mode))
        : id(id),
          ops(quant_tensor_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

quant_tensor_metal_fusion_id quant_tensor_metal_fusion_get_id(const quant_tensor_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool quant_tensor_metal_fusion_same_buffer(const quant_tensor_tensor * a, const quant_tensor_tensor * b, quant_tensor_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    quant_tensor_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    quant_tensor_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == QUANT_TENSOR_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    quant_tensor_metal_buffer_t ca = (quant_tensor_metal_buffer_t) ba->context;
    quant_tensor_metal_buffer_t cb = (quant_tensor_metal_buffer_t) bb->context;

    return quant_tensor_metal_buffer_get_id(ca, a).metal == quant_tensor_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool quant_tensor_metal_fusion_overlap(const quant_tensor_tensor * a, const quant_tensor_tensor * b) {
    quant_tensor_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    quant_tensor_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const quant_tensor_metal_buffer_id bid_a = quant_tensor_metal_buffer_get_id((quant_tensor_metal_buffer_t) ba->context, a);
    const quant_tensor_metal_buffer_id bid_b = quant_tensor_metal_buffer_get_id((quant_tensor_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < quant_tensor_nbytes(a)
        : bid_a.offs - bid_b.offs < quant_tensor_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool quant_tensor_metal_fusion_check_norm(
        const quant_tensor_metal_fusion       * fusion,
        const quant_tensor_tensor * const     * nodes,
        const quant_tensor_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              quant_tensor_metal_fusion_mode    mode) {
    QUANT_TENSOR_UNUSED(mode);

    QUANT_TENSOR_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (quant_tensor_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == QUANT_TENSOR_METAL_FUSION_NORM_SCALE) {
        QUANT_TENSOR_ASSERT(fusion->ops.size() == 2);

        const quant_tensor_tensor * scale = nodes[1];
        if (scale->op != QUANT_TENSOR_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const quant_tensor_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!quant_tensor_is_contiguous_rows(src)) {
            return false;
        }

        if (nodes[j]->type != QUANT_TENSOR_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool quant_tensor_metal_fusion_check_ssm_conv_silu(
        const quant_tensor_metal_fusion       * fusion,
        const quant_tensor_tensor * const     * nodes,
        const quant_tensor_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              quant_tensor_metal_fusion_mode    mode) {
    QUANT_TENSOR_UNUSED(fusion);
    QUANT_TENSOR_UNUSED(gf);
    QUANT_TENSOR_UNUSED(node_idxs);
    QUANT_TENSOR_UNUSED(idx);
    QUANT_TENSOR_UNUSED(mode);

    const quant_tensor_tensor * conv = nodes[0];
    const quant_tensor_tensor * un   = nodes[1];

    if (conv->op != QUANT_TENSOR_OP_SSM_CONV || un->op != QUANT_TENSOR_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (quant_tensor_get_unary_op(un) != QUANT_TENSOR_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != QUANT_TENSOR_TYPE_F32 || un->type != QUANT_TENSOR_TYPE_F32 || !quant_tensor_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool quant_tensor_metal_fusion_check_add_chain(
        const quant_tensor_metal_fusion       * fusion,
        const quant_tensor_tensor * const     * nodes,
        const quant_tensor_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              quant_tensor_metal_fusion_mode    mode) {
    QUANT_TENSOR_UNUSED(gf);
    QUANT_TENSOR_UNUSED(node_idxs);
    QUANT_TENSOR_UNUSED(idx);
    QUANT_TENSOR_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!quant_tensor_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!quant_tensor_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors quant_tensor_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool quant_tensor_metal_fusion_check_gdn_cache(
        const quant_tensor_metal_fusion       * fusion,
        const quant_tensor_tensor * const     * nodes,
        const quant_tensor_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              quant_tensor_metal_fusion_mode    mode) {
    QUANT_TENSOR_UNUSED(fusion);
    QUANT_TENSOR_UNUSED(gf);
    QUANT_TENSOR_UNUSED(node_idxs);
    QUANT_TENSOR_UNUSED(idx);

    const quant_tensor_tensor * gdn = nodes[0];
    const quant_tensor_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != QUANT_TENSOR_TYPE_F32 || (gdn->flags & QUANT_TENSOR_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != QUANT_TENSOR_OP_CPY || (cpy->flags & QUANT_TENSOR_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = quant_tensor_get_op_params_i32(gdn, 0);
    const size_t  tail_off = quant_tensor_row_size(QUANT_TENSOR_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const quant_tensor_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const quant_tensor_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != QUANT_TENSOR_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !quant_tensor_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[QUANT_TENSOR_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != QUANT_TENSOR_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + QUANT_TENSOR_MAX_DIMS, dst->ne) ||
        dst->nb[0] != quant_tensor_type_size(QUANT_TENSOR_TYPE_F32) ||
        dst->nb[1] != quant_tensor_row_size(QUANT_TENSOR_TYPE_F32, D)) {
        return false;
    }

    if (mode == QUANT_TENSOR_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool quant_tensor_metal_fusion_check_snake(
        const quant_tensor_metal_fusion       * fusion,
        const quant_tensor_tensor * const     * nodes,
        const quant_tensor_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              quant_tensor_metal_fusion_mode    mode) {
    QUANT_TENSOR_UNUSED(fusion);
    QUANT_TENSOR_UNUSED(mode);
    QUANT_TENSOR_UNUSED(gf);
    QUANT_TENSOR_UNUSED(node_idxs);
    QUANT_TENSOR_UNUSED(idx);

    const quant_tensor_tensor * mul0     = nodes[0];
    const quant_tensor_tensor * sin_node = nodes[1];
    const quant_tensor_tensor * sqr      = nodes[2];
    const quant_tensor_tensor * mul1     = nodes[3];
    const quant_tensor_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const quant_tensor_tensor * x = quant_tensor_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const quant_tensor_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const quant_tensor_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const quant_tensor_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == QUANT_TENSOR_TYPE_F32 || x->type == QUANT_TENSOR_TYPE_F16 || x->type == QUANT_TENSOR_TYPE_BF16) &&
        (a->type    == QUANT_TENSOR_TYPE_F32) && (inv_b->type    == QUANT_TENSOR_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = quant_tensor_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        quant_tensor_is_contiguous(x) && quant_tensor_is_contiguous(add) &&
        quant_tensor_is_contiguous(a) && quant_tensor_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define QUANT_TENSOR_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<quant_tensor_op> ops_topk_moe = {
    QUANT_TENSOR_OP_SOFT_MAX, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS
};
static const std::vector<quant_tensor_op> ops_topk_moe_scale = {
    QUANT_TENSOR_OP_SOFT_MAX, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS, QUANT_TENSOR_OP_SCALE
};
static const std::vector<quant_tensor_op> ops_topk_moe_norm = {
    QUANT_TENSOR_OP_SOFT_MAX, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_CLAMP, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE
};
static const std::vector<quant_tensor_op> ops_topk_moe_norm_scale = {
    QUANT_TENSOR_OP_SOFT_MAX, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_CLAMP, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SCALE
};
static const std::vector<quant_tensor_op> ops_topk_moe_norm_bias = {
    QUANT_TENSOR_OP_SOFT_MAX, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_SCALE, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE
};
static const std::vector<quant_tensor_op> ops_topk_moe_norm_scale_bias = {
    QUANT_TENSOR_OP_SOFT_MAX, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_SCALE, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SCALE
};

static const std::vector<quant_tensor_op> ops_topk_moe_sp = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_SQRT, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS
};
static const std::vector<quant_tensor_op> ops_topk_moe_sp_scale = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_SQRT, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS, QUANT_TENSOR_OP_SCALE
};
static const std::vector<quant_tensor_op> ops_topk_moe_sp_norm = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_SQRT, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_CLAMP, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE
};
static const std::vector<quant_tensor_op> ops_topk_moe_sp_norm_scale = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_SQRT, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_CLAMP, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SCALE
};
static const std::vector<quant_tensor_op> ops_topk_moe_sp_norm_bias = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_SQRT, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_SCALE, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE
};
static const std::vector<quant_tensor_op> ops_topk_moe_sp_norm_scale_bias = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_SQRT, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_SCALE, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SCALE
};

static const std::vector<quant_tensor_op> ops_topk_moe_sig = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS
};
static const std::vector<quant_tensor_op> ops_topk_moe_sig_scale = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS, QUANT_TENSOR_OP_SCALE
};
static const std::vector<quant_tensor_op> ops_topk_moe_sig_norm = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_CLAMP, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE
};
static const std::vector<quant_tensor_op> ops_topk_moe_sig_norm_scale = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_CLAMP, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SCALE
};
static const std::vector<quant_tensor_op> ops_topk_moe_sig_norm_bias = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_SCALE, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE
};
static const std::vector<quant_tensor_op> ops_topk_moe_sig_norm_scale_bias = {
    QUANT_TENSOR_OP_UNARY, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ARGSORT, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_GET_ROWS,
    QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SUM_ROWS, QUANT_TENSOR_OP_SCALE, QUANT_TENSOR_OP_DIV, QUANT_TENSOR_OP_RESHAPE, QUANT_TENSOR_OP_SCALE
};

static bool quant_tensor_metal_fusion_check_topk_moe(
        const quant_tensor_metal_fusion       * fusion,
        const quant_tensor_tensor * const     * nodes,
        const quant_tensor_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              quant_tensor_metal_fusion_mode    mode) {
    QUANT_TENSOR_ASSERT(fusion->ops.size() >= 3);
    QUANT_TENSOR_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == QUANT_TENSOR_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == QUANT_TENSOR_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<quant_tensor_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const quant_tensor_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != QUANT_TENSOR_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[QUANT_TENSOR_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const quant_tensor_tensor * first = gf->nodes[raw_start];
    const quant_tensor_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == QUANT_TENSOR_OP_UNARY;
    const bool with_sp    = with_unary && quant_tensor_get_unary_op(first) == QUANT_TENSOR_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && quant_tensor_get_unary_op(first) == QUANT_TENSOR_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const quant_tensor_tensor * probs;          // the scoring output
    const quant_tensor_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const quant_tensor_tensor * probs_reshaped;
    const quant_tensor_tensor * argsort;
    const quant_tensor_tensor * ids;
    const quant_tensor_tensor * get_rows;
    const quant_tensor_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != QUANT_TENSOR_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != QUANT_TENSOR_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const quant_tensor_tensor * bias = scores->src[1];
        if (bias->type != QUANT_TENSOR_TYPE_F32 || scores->type != QUANT_TENSOR_TYPE_F32 || !quant_tensor_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != QUANT_TENSOR_TYPE_F32 || probs->type != QUANT_TENSOR_TYPE_F32 ||
        out->type != QUANT_TENSOR_TYPE_F32 || ids->type != QUANT_TENSOR_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > QUANT_TENSOR_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > QUANT_TENSOR_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!quant_tensor_is_contiguous(logits) || !quant_tensor_is_contiguous(out) ||
        ids->nb[0] != quant_tensor_type_size(QUANT_TENSOR_TYPE_I32) ||
        ids->nb[1] != quant_tensor_type_size(QUANT_TENSOR_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const quant_tensor_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const quant_tensor_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const quant_tensor_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const quant_tensor_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const quant_tensor_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == QUANT_TENSOR_OP_SCALE && quant_tensor_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!quant_tensor_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == QUANT_TENSOR_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define QUANT_TENSOR_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct quant_tensor_metal_moe_reduce_match {
    const quant_tensor_tensor * experts;
    const quant_tensor_tensor * weights;
    const quant_tensor_tensor * dst;
    int node_count;
};

static bool quant_tensor_metal_fusion_match_moe_reduce(
        const quant_tensor_cgraph * gf, int node_idx, const std::vector<quant_tensor_op> & ops_all,
        quant_tensor_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const quant_tensor_tensor * mul = gf->nodes[node_idx];
    if (mul->op != QUANT_TENSOR_OP_MUL || mul->type != QUANT_TENSOR_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > QUANT_TENSOR_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == QUANT_TENSOR_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != QUANT_TENSOR_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[QUANT_TENSOR_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const quant_tensor_tensor * experts = mul->src[0];
    const quant_tensor_tensor * weights = mul->src[1];
    const quant_tensor_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != QUANT_TENSOR_TYPE_F32 || weights->type != QUANT_TENSOR_TYPE_F32 || dst->type != QUANT_TENSOR_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!quant_tensor_is_contiguous(experts) || !quant_tensor_is_contiguous(weights) || !quant_tensor_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const quant_tensor_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const quant_tensor_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const quant_tensor_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const quant_tensor_tensor * rhs = gf->nodes[node_idx + j + 1];
        const quant_tensor_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!quant_tensor_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool quant_tensor_metal_fusion_check_moe_reduce(
        const quant_tensor_metal_fusion       * fusion,
        const quant_tensor_tensor * const     * nodes,
        const quant_tensor_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              quant_tensor_metal_fusion_mode    mode) {
    QUANT_TENSOR_UNUSED(nodes);

    quant_tensor_metal_moe_reduce_match match;
    if (!quant_tensor_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == QUANT_TENSOR_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (quant_tensor_metal_fusion_overlap(match.dst, match.experts) || quant_tensor_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool quant_tensor_metal_tensor_is_weight(const struct quant_tensor_tensor * t) {
    const quant_tensor_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && quant_tensor_backend_buffer_get_usage(base->buffer) == QUANT_TENSOR_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct quant_tensor_tensor * quant_tensor_metal_mul_mat_add_operand(const struct quant_tensor_tensor * mm, const struct quant_tensor_tensor * add) {
    if (add->op != QUANT_TENSOR_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const quant_tensor_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == QUANT_TENSOR_TYPE_F32 && add->type == QUANT_TENSOR_TYPE_F32 && !quant_tensor_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct quant_tensor_tensor * quant_tensor_metal_mul_mat_add_residual(const struct quant_tensor_tensor * mm, const struct quant_tensor_tensor * add) {
    const quant_tensor_tensor * res = quant_tensor_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && quant_tensor_are_same_shape(res, mm) &&
        quant_tensor_is_contiguous(res) && quant_tensor_is_contiguous(mm) && quant_tensor_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool quant_tensor_metal_fusion_check_mul_mat_add(
        const quant_tensor_metal_fusion       * fusion,
        const quant_tensor_tensor * const     * nodes,
        const quant_tensor_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              quant_tensor_metal_fusion_mode    mode) {
    QUANT_TENSOR_UNUSED(gf);
    QUANT_TENSOR_UNUSED(node_idxs);
    QUANT_TENSOR_UNUSED(idx);
    QUANT_TENSOR_UNUSED(fusion);

    const quant_tensor_tensor * mm  = nodes[0];
    const quant_tensor_tensor * add = nodes[1];

    if (quant_tensor_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (quant_tensor_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !quant_tensor_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == QUANT_TENSOR_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const quant_tensor_tensor * res = quant_tensor_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !quant_tensor_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !quant_tensor_metal_fusion_overlap(add, mm->src[0]) && !quant_tensor_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !quant_tensor_metal_fusion_overlap(add, res));
}

// ---- patterns ------------------------------------------------------------

static const std::vector<quant_tensor_op> ops_norm_mul         = { QUANT_TENSOR_OP_NORM, QUANT_TENSOR_OP_MUL };
static const std::vector<quant_tensor_op> ops_norm_mul_add     = { QUANT_TENSOR_OP_NORM, QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_ADD };
static const std::vector<quant_tensor_op> ops_norm_scale       = { QUANT_TENSOR_OP_NORM, QUANT_TENSOR_OP_SCALE };
static const std::vector<quant_tensor_op> ops_rms_norm_mul     = { QUANT_TENSOR_OP_RMS_NORM, QUANT_TENSOR_OP_MUL };
static const std::vector<quant_tensor_op> ops_rms_norm_mul_add = { QUANT_TENSOR_OP_RMS_NORM, QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_ADD };
static const std::vector<quant_tensor_op> ops_rms_norm_scale   = { QUANT_TENSOR_OP_RMS_NORM, QUANT_TENSOR_OP_SCALE };

static const std::vector<quant_tensor_op> ops_add_2 = { QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD };
static const std::vector<quant_tensor_op> ops_add_3 = { QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD };
static const std::vector<quant_tensor_op> ops_add_4 = { QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD };
static const std::vector<quant_tensor_op> ops_add_5 = { QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD };
static const std::vector<quant_tensor_op> ops_add_6 = { QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD };
static const std::vector<quant_tensor_op> ops_add_7 = { QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD };
static const std::vector<quant_tensor_op> ops_snake = { QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_SIN, QUANT_TENSOR_OP_SQR, QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_ADD };

static const std::vector<quant_tensor_op> ops_gdn_cache = { QUANT_TENSOR_OP_GATED_DELTA_NET, QUANT_TENSOR_OP_CPY };

static const std::vector<quant_tensor_op> ops_ssm_conv_silu = { QUANT_TENSOR_OP_SSM_CONV, QUANT_TENSOR_OP_UNARY };

static const std::vector<quant_tensor_op> ops_moe_reduce_2 = {
    QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_ADD
};
static const std::vector<quant_tensor_op> ops_moe_reduce_3 = {
    QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD
};
static const std::vector<quant_tensor_op> ops_moe_reduce_4 = {
    QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW,
    QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD
};
static const std::vector<quant_tensor_op> ops_moe_reduce_5 = {
    QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW,
    QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD
};
static const std::vector<quant_tensor_op> ops_moe_reduce_6 = {
    QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW,
    QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD
};
static const std::vector<quant_tensor_op> ops_moe_reduce_7 = {
    QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW,
    QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD
};
static const std::vector<quant_tensor_op> ops_moe_reduce_8 = {
    QUANT_TENSOR_OP_MUL,
    QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW, QUANT_TENSOR_OP_VIEW,
    QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD, QUANT_TENSOR_OP_ADD
};

static const std::vector<quant_tensor_op> ops_mul_mat_add = { QUANT_TENSOR_OP_MUL_MAT, QUANT_TENSOR_OP_ADD };

static const std::vector<quant_tensor_metal_fusion> quant_tensor_metal_fusions = {
    { QUANT_TENSOR_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, quant_tensor_metal_fusion_check_norm },
    { QUANT_TENSOR_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, quant_tensor_metal_fusion_check_norm },
    { QUANT_TENSOR_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, quant_tensor_metal_fusion_check_norm },
    { QUANT_TENSOR_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, quant_tensor_metal_fusion_check_norm },
    { QUANT_TENSOR_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, quant_tensor_metal_fusion_check_norm },
    { QUANT_TENSOR_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, quant_tensor_metal_fusion_check_norm },

    { QUANT_TENSOR_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, quant_tensor_metal_fusion_check_add_chain },
    { QUANT_TENSOR_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, quant_tensor_metal_fusion_check_add_chain },
    { QUANT_TENSOR_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, quant_tensor_metal_fusion_check_add_chain },
    { QUANT_TENSOR_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, quant_tensor_metal_fusion_check_add_chain },
    { QUANT_TENSOR_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, quant_tensor_metal_fusion_check_add_chain },
    { QUANT_TENSOR_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, quant_tensor_metal_fusion_check_add_chain },

    { QUANT_TENSOR_METAL_FUSION_SNAKE, ops_snake, {}, false, quant_tensor_metal_fusion_check_snake },

    { QUANT_TENSOR_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, quant_tensor_metal_fusion_check_gdn_cache },

    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, quant_tensor_metal_fusion_check_topk_moe },
    { QUANT_TENSOR_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, quant_tensor_metal_fusion_check_topk_moe },

    { QUANT_TENSOR_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, quant_tensor_metal_fusion_check_moe_reduce },
    { QUANT_TENSOR_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, quant_tensor_metal_fusion_check_moe_reduce },
    { QUANT_TENSOR_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, quant_tensor_metal_fusion_check_moe_reduce },
    { QUANT_TENSOR_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, quant_tensor_metal_fusion_check_moe_reduce },
    { QUANT_TENSOR_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, quant_tensor_metal_fusion_check_moe_reduce },
    { QUANT_TENSOR_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, quant_tensor_metal_fusion_check_moe_reduce },
    { QUANT_TENSOR_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, quant_tensor_metal_fusion_check_moe_reduce },

    { QUANT_TENSOR_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, quant_tensor_metal_fusion_check_ssm_conv_silu },

    { QUANT_TENSOR_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, quant_tensor_metal_fusion_check_mul_mat_add },
};

// ---- alloc deps -----------------------------------------------------------

static bool quant_tensor_metal_fusion_match_raw_pattern(
        const quant_tensor_cgraph * gf, int node_idx, const std::vector<quant_tensor_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void quant_tensor_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, quant_tensor_tensor *, quant_tensor_tensor *),
        quant_tensor_cgraph * gf,
        const quant_tensor_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<quant_tensor_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        quant_tensor_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < QUANT_TENSOR_MAX_SRC; ++s) {
            quant_tensor_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

void quant_tensor_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, quant_tensor_tensor *, quant_tensor_tensor *),
        quant_tensor_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const quant_tensor_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const quant_tensor_metal_fusion & fusion : quant_tensor_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
                continue;
            }
            if (quant_tensor_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            quant_tensor_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string quant_tensor_metal_fusion_label(const quant_tensor_metal_fusion * fusion) {
    QUANT_TENSOR_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += quant_tensor_op_name(fusion->ops[j]);
    }
    return label;
}

struct quant_tensor_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct quant_tensor_metal_fusion_info * quant_tensor_metal_fusion_info_init(bool enabled, int debug) {
    quant_tensor_metal_fusion_info * finfo = new quant_tensor_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        quant_tensor_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void quant_tensor_metal_fusion_info_free(quant_tensor_metal_fusion_info * finfo) {
    delete finfo;
}

bool quant_tensor_metal_fusion_info_enabled(const quant_tensor_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool quant_tensor_metal_fusion_info_stats(const quant_tensor_metal_fusion_info * finfo) {
    return finfo->stats;
}

int quant_tensor_metal_fusion_info_debug(const quant_tensor_metal_fusion_info * finfo) {
    return finfo->debug;
}

int quant_tensor_metal_fusion_info_n_fusions(const quant_tensor_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * quant_tensor_metal_fusion_info_label(const quant_tensor_metal_fusion_info * finfo, int idx) {
    QUANT_TENSOR_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t quant_tensor_metal_fusion_info_count(const quant_tensor_metal_fusion_info * finfo, int idx) {
    QUANT_TENSOR_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void quant_tensor_metal_fusion_info_count_fusion(quant_tensor_metal_fusion_info * finfo, const quant_tensor_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - quant_tensor_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void quant_tensor_metal_fusion_info_set_enabled(quant_tensor_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void quant_tensor_metal_fusion_info_labels_init(quant_tensor_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(quant_tensor_metal_fusions.size(), 0);
    finfo->labels.reserve(quant_tensor_metal_fusions.size());

    for (const quant_tensor_metal_fusion & fusion : quant_tensor_metal_fusions) {
        finfo->labels.emplace_back(quant_tensor_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void quant_tensor_metal_fusion_info_stats_init(quant_tensor_metal_fusion_info * finfo) {
    finfo->stats = true;
    quant_tensor_metal_fusion_info_labels_init(finfo);
}

void quant_tensor_metal_fusion_info_stats_reset(quant_tensor_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int quant_tensor_metal_fusion_info_stats_get(const quant_tensor_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool quant_tensor_metal_fusion_check_memory_ranges(
        const quant_tensor_metal_fusion      * fusion,
        const quant_tensor_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const quant_tensor_tensor * a, const quant_tensor_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const quant_tensor_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const quant_tensor_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const quant_tensor_tensor * a, const quant_tensor_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + quant_tensor_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + quant_tensor_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const quant_tensor_tensor * src, const quant_tensor_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const quant_tensor_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const quant_tensor_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < QUANT_TENSOR_MAX_SRC; ++s) {
                const quant_tensor_tensor * src = nodes[j]->src[s];
                if (!src || src->op == QUANT_TENSOR_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        QUANT_TENSOR_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const quant_tensor_metal_fusion * quant_tensor_metal_fusion_next(
        const quant_tensor_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        quant_tensor_metal_fusion_mode mode,
        int * n_out) {
    const quant_tensor_metal_fusion * res = nullptr;
    int best = 1;

    for (const quant_tensor_metal_fusion & fusion : quant_tensor_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const quant_tensor_tensor * nodes[QUANT_TENSOR_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!quant_tensor_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[QUANT_TENSOR_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                QUANT_TENSOR_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!quant_tensor_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == QUANT_TENSOR_METAL_FUSION_FULL &&
                !quant_tensor_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int quant_tensor_metal_fusion_max(const quant_tensor_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (quant_tensor_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see quant_tensor_metal_fusion_filter_ops)
    int idxs[QUANT_TENSOR_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < QUANT_TENSOR_METAL_FUSION_MAX; i++) {
        if (!quant_tensor_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < QUANT_TENSOR_METAL_FUSION_MAX) {
        int len = 1;
        const quant_tensor_metal_fusion * fusion = quant_tensor_metal_fusion_next(gf, idxs, n_idxs, i_f, QUANT_TENSOR_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > QUANT_TENSOR_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(QUANT_TENSOR_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
