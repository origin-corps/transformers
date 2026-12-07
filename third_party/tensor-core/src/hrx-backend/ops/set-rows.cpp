#include "hrx-backend-ops.h"

#include <climits>
#include <string>

bool quant_tensor_hrx_supports_set_rows(const quant_tensor_hrx_device_context * dev, const quant_tensor_tensor * op) {
    QUANT_TENSOR_UNUSED(dev);
    const quant_tensor_tensor * src = op->src[0];
    const quant_tensor_tensor * ids = op->src[1];
    if (src->type != QUANT_TENSOR_TYPE_F32 || quant_tensor_hrx_cpy_dst_code(op->type) < 0 || ids->type != QUANT_TENSOR_TYPE_I64) {
        return false;
    }
    int64_t s[QUANT_TENSOR_MAX_DIMS];
    if (!quant_tensor_hrx_elem_strides(src, s) || !quant_tensor_hrx_elem_strides(ids, s) || !quant_tensor_hrx_elem_strides(op, s)) {
        return false;
    }
    return quant_tensor_hrx_fits_i32(op) && quant_tensor_hrx_fits_i32(src) && quant_tensor_hrx_fits_i32(ids);
}

bool quant_tensor_hrx_op_set_rows(quant_tensor_backend_hrx_context * ctx, const quant_tensor_tensor * node) {
    const quant_tensor_tensor * src = node->src[0];
    const quant_tensor_tensor * ids = node->src[1];

    const int64_t n = quant_tensor_nelements(src);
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
    desc.file   = "rows/set_rows_f32.loom";
    desc.symbol = "quant_tensor_set_rows_f32";
    desc.config = { { "quant-tensor.set_rows.dst_type", std::to_string(quant_tensor_hrx_cpy_dst_code(node->type)) } };
    desc.config.push_back(quant_tensor_hrx_elementwise_wg_config(ctx->device));
    quant_tensor_hrx_kernel * kernel = quant_tensor_hrx_get_kernel(ctx->device, desc);

    // node is the dst view. Its binding covers only the rows that the kernel can write.
    return quant_tensor_hrx_dispatch(ctx, kernel, { n },
        {
            n, src->ne[0], src->ne[1], src->ne[2],
            ss[0], ss[1], ss[2], ss[3], quant_tensor_hrx_span(src),
            ids->ne[1], ids->ne[2], is[0], is[1], is[2], quant_tensor_hrx_span(ids),
            node->ne[1], ds[0], ds[1], ds[2], ds[3], quant_tensor_hrx_span(node),
        },
        { src, ids, node });
}
