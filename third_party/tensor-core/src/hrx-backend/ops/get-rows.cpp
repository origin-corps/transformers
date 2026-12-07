#include "hrx-backend-ops.h"

#include <climits>
#include <string>

// EXPERIMENTAL (added this wave; no kernel has run on a device yet):
// GET_ROWS gathers rows of the f32 table src[0] selected by the i32 ids
// in src[1], mirroring the CPU backend's f32 path exactly:
//   dst[i10][i11][i12] row = src0[id][i11][i12], id = ids[i10][i11][i12]
// dst dims 1..3 therefore equal the ids dims 0..2, dst dim 0 equals
// src[0] dim 0, and src[0] dims 2..3 equal the ids dims 1..2. Ids are
// i32 here (the CPU f32 path reads i32 ids); an out-of-range id skips
// its row, mirroring set_rows' defensive contract. Row ids are checked
// against src[0] dim 1 in the kernel.
bool quant_tensor_hrx_supports_get_rows(const quant_tensor_hrx_device_context * dev, const quant_tensor_tensor * op) {
    QUANT_TENSOR_UNUSED(dev);
    const quant_tensor_tensor * src = op->src[0];
    const quant_tensor_tensor * ids = op->src[1];
    if (src == nullptr || ids == nullptr || src->type != QUANT_TENSOR_TYPE_F32 || ids->type != QUANT_TENSOR_TYPE_I32 ||
        op->type != QUANT_TENSOR_TYPE_F32) {
        return false;
    }
    if (op->ne[0] != src->ne[0] || op->ne[1] != ids->ne[0] || op->ne[2] != ids->ne[1] || op->ne[3] != ids->ne[2] ||
        src->ne[2] != ids->ne[1] || src->ne[3] != ids->ne[2]) {
        return false;
    }
    int64_t s[QUANT_TENSOR_MAX_DIMS];
    if (!quant_tensor_hrx_elem_strides(src, s) || !quant_tensor_hrx_elem_strides(ids, s) || !quant_tensor_hrx_elem_strides(op, s)) {
        return false;
    }
    return quant_tensor_hrx_fits_i32(op) && quant_tensor_hrx_fits_i32(src) && quant_tensor_hrx_fits_i32(ids);
}

bool quant_tensor_hrx_op_get_rows(quant_tensor_backend_hrx_context * ctx, const quant_tensor_tensor * node) {
    const quant_tensor_tensor * src = node->src[0];
    const quant_tensor_tensor * ids = node->src[1];

    const int64_t n = quant_tensor_nelements(node);
    if (n == 0) {
        return true;
    }

    int64_t ss[QUANT_TENSOR_MAX_DIMS];
    int64_t is[QUANT_TENSOR_MAX_DIMS];
    int64_t ds[QUANT_TENSOR_MAX_DIMS];
    quant_tensor_hrx_elem_strides(src, ss);
    quant_tensor_hrx_elem_strides(ids, is);
    quant_tensor_hrx_elem_strides(node, ds);

    quant_tensor_hrx_kernel_desc desc;
    desc.file   = "rows/get_rows_f32.loom";
    desc.symbol = "quant_tensor_get_rows_f32";
    desc.config.push_back(quant_tensor_hrx_elementwise_wg_config(ctx->device));
    quant_tensor_hrx_kernel * kernel = quant_tensor_hrx_get_kernel(ctx->device, desc);

    return quant_tensor_hrx_dispatch(ctx, kernel, { n },
        {
            n, src->ne[0], src->ne[1], src->ne[2],
            ss[0], ss[1], ss[2], ss[3], quant_tensor_hrx_span(src),
            ids->ne[0], ids->ne[1], is[0], is[1], is[2], quant_tensor_hrx_span(ids),
            ds[0], ds[1], ds[2], ds[3], quant_tensor_hrx_span(node),
        },
        { src, ids, node });
}
