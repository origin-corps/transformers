#include "hrx-backend-ops.h"

#include <climits>
#include <string>

// The kernel does not use the stride of a size-1 dim. Set it to 0.
static bool quant_tensor_hrx_launch_strides(const quant_tensor_tensor * t, int64_t s[QUANT_TENSOR_MAX_DIMS]) {
    if (!quant_tensor_hrx_elem_strides(t, s)) {
        return false;
    }
    for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
        if (t->ne[i] == 1) {
            s[i] = 0;
        }
        if (s[i] >= INT_MAX) {
            return false;
        }
    }
    return true;
}

bool quant_tensor_hrx_supports_cpy(const quant_tensor_hrx_device_context * dev, const quant_tensor_tensor * op) {
    QUANT_TENSOR_UNUSED(dev);
    const quant_tensor_tensor * src = op->src[0];
    if (src == nullptr || src->type != QUANT_TENSOR_TYPE_F32 || quant_tensor_hrx_cpy_dst_code(op->type) < 0 ||
        quant_tensor_nelements(src) != quant_tensor_nelements(op)) {
        return false;
    }
    int64_t s[QUANT_TENSOR_MAX_DIMS];
    if (!quant_tensor_hrx_launch_strides(src, s) || !quant_tensor_hrx_launch_strides(op, s)) {
        return false;
    }
    return quant_tensor_hrx_fits_i32(src) && quant_tensor_hrx_fits_i32(op);
}

bool quant_tensor_hrx_op_cpy(quant_tensor_backend_hrx_context * ctx, const quant_tensor_tensor * node) {
    const quant_tensor_tensor * src    = node->src[0];
    const quant_tensor_tensor * dst    = node;
    const int64_t       n      = quant_tensor_nelements(dst);
    const bool          stream = dst->type == QUANT_TENSOR_TYPE_F32 && n % 4 == 0 && quant_tensor_is_contiguous(src) && quant_tensor_is_contiguous(dst);
    const int64_t       groups = stream ? quant_tensor_hrx_stream_groups(ctx->device, n) : 0;
    if (groups > 0) {
        quant_tensor_hrx_kernel_desc desc;
        desc.file   = "copy/cpy_f32.loom";
        desc.symbol = "quant_tensor_cpy_f32_stream";
        desc.config.push_back(quant_tensor_hrx_elementwise_wg_config(ctx->device));
        return quant_tensor_hrx_dispatch(ctx, quant_tensor_hrx_get_kernel(ctx->device, desc), { groups }, { n, groups }, { src, dst });
    }

    int64_t ss[QUANT_TENSOR_MAX_DIMS];
    int64_t ts[QUANT_TENSOR_MAX_DIMS];
    quant_tensor_hrx_launch_strides(src, ss);
    quant_tensor_hrx_launch_strides(dst, ts);

    quant_tensor_hrx_kernel_desc desc;
    desc.file   = "copy/cpy_f32.loom";
    desc.symbol = "quant_tensor_cpy_f32";
    desc.config = { { "quant-tensor.cpy.dst_type", std::to_string(quant_tensor_hrx_cpy_dst_code(dst->type)) } };
    desc.config.push_back(quant_tensor_hrx_elementwise_wg_config(ctx->device));
    quant_tensor_hrx_kernel * kernel = quant_tensor_hrx_get_kernel(ctx->device, desc);

    // src and dst can have different shapes. Both use logical element order.
    return quant_tensor_hrx_dispatch(ctx, kernel, { n },
        {
            n,
            src->ne[0], src->ne[1], src->ne[2], ss[0], ss[1], ss[2], ss[3], quant_tensor_hrx_span(src),
            dst->ne[0], dst->ne[1], dst->ne[2], ts[0], ts[1], ts[2], ts[3], quant_tensor_hrx_span(dst),
        },
        { src, dst });
}
