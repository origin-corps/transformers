/*
 * Ported from tools/mtmd/models/snake-vae.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// SnakeBeta, alpha and beta folded at conversion: x + beta * sin(alpha * x)^2
// x: [T, C], alpha/beta: [C]
quant_tensor_tensor * fusion_mtmd_graph_snake_vae::snake(quant_tensor_tensor * x, const fusion_mtmd_snake_vae::snake & s) const {
    quant_tensor_tensor * a = quant_tensor_reshape_2d(ctx0, s.alpha, 1, s.alpha->ne[0]);
    quant_tensor_tensor * b = quant_tensor_reshape_2d(ctx0, s.beta,  1, s.beta->ne[0]);

    // expand reshapes first so mul/sin/sqr/mul/add lands as consecutive nodes, letting backends fuse them
    quant_tensor_build_forward_expand(gf, a);
    quant_tensor_build_forward_expand(gf, b);

    quant_tensor_tensor * y = quant_tensor_sqr(ctx0, quant_tensor_sin(ctx0, quant_tensor_mul(ctx0, x, a)));
    return quant_tensor_add(ctx0, x, quant_tensor_mul(ctx0, y, b));
}

// same-length conv, stride 1; x: [T, IC], w: [K, IC, OC], returns [T, OC]
// im2col in F32: the reference decoders run in FP32
quant_tensor_tensor * fusion_mtmd_graph_snake_vae::conv1d(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int dilation) const {
    const int pad = (int) (w->ne[0] - 1) / 2 * dilation;
    quant_tensor_tensor * col = quant_tensor_im2col(ctx0, w, x, 1, 0, pad, 0, dilation, 0, false, QUANT_TENSOR_TYPE_F32); // [1, T, IC * K]
    quant_tensor_tensor * y = quant_tensor_mul_mat(ctx0,
            quant_tensor_reshape_2d(ctx0, col, col->ne[0], col->ne[1] * col->ne[2]),
            quant_tensor_reshape_2d(ctx0, w, w->ne[0] * w->ne[1], w->ne[2]));
    if (b) {
        y = quant_tensor_add(ctx0, y, quant_tensor_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    return y;
}

quant_tensor_tensor * fusion_mtmd_graph_snake_vae::build_snake_vae(quant_tensor_tensor * x, const fusion_mtmd_snake_vae & vae) const {
    static constexpr int dilations[3] = { 1, 3, 9 };

    if (vae.in_proj_w) {
        x = conv1d(x, vae.in_proj_w, vae.in_proj_b, 1);
    }
    x = conv1d(x, vae.in_w, vae.in_b, 1);
    for (size_t ib = 0; ib < vae.blocks.size(); ib++) {
        const auto & blk = vae.blocks[ib];
        const int stride = (int) (blk.up_w->ne[0] / 2);
        const int pad    = (stride + 1) / 2; // ceil(stride / 2) of the reference
        x = snake(x, blk.act);
        {
            // ConvTranspose1d as GEMM + col2im, same as qwen3tts; up_w: [K, OC, IC]
            const int64_t K  = blk.up_w->ne[0];
            const int64_t OC = blk.up_w->ne[1];
            quant_tensor_tensor * w2  = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, quant_tensor_reshape_2d(ctx0, blk.up_w, K * OC, blk.up_w->ne[2])));
            quant_tensor_tensor * col = quant_tensor_mul_mat(ctx0, w2, quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x))); // [K * OC, T]
            x = quant_tensor_col2im_1d(ctx0, col, stride, (int) OC, pad);
        }
        x = quant_tensor_add(ctx0, x, quant_tensor_reshape_2d(ctx0, blk.up_b, 1, blk.up_b->ne[0]));
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & ru = blk.res[ir];
            quant_tensor_tensor * h = snake(x, ru.act1);
            h = conv1d(h, ru.conv1_w, ru.conv1_b, dilations[ir]);
            h = snake(h, ru.act2);
            h = conv1d(h, ru.conv2_w, ru.conv2_b, 1);
            x = quant_tensor_add(ctx0, x, h);
        }
        cb(x, "vae_block", (int) ib);
    }
    x = snake(x, vae.post);
    return conv1d(x, vae.out_w, vae.out_b, 1);
}
