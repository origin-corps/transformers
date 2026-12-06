/*
 * Ported from tools/mtmd/models/voxcpm2-spkenc.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_tensor * fusion_mtmd_graph_voxcpm2_spkenc::conv(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride, int dilation, int pad, bool depthwise) const {
    if (pad > 0) {
        x = quant_tensor_pad_ext(ctx0, x, pad, 0, 0, 0, 0, 0, 0, 0);
    }
    // im2col in F32: the reference AudioVAE runs in FP32
    quant_tensor_tensor * y = nullptr;
    if (depthwise) {
        quant_tensor_tensor * col = quant_tensor_im2col(ctx0, w, quant_tensor_reshape_4d(ctx0, x, x->ne[0], 1, x->ne[1], 1), stride, 0, 0, 0, dilation, 0, false, QUANT_TENSOR_TYPE_F32);
        y = quant_tensor_mul_mat(ctx0, col, w); // [T, 1, C]
        y = quant_tensor_reshape_2d(ctx0, y, y->ne[0], y->ne[2]);
    } else {
        quant_tensor_tensor * col = quant_tensor_im2col(ctx0, w, x, stride, 0, 0, 0, dilation, 0, false, QUANT_TENSOR_TYPE_F32); // [IC * K, T]
        y = quant_tensor_mul_mat(ctx0,
                quant_tensor_reshape_2d(ctx0, col, col->ne[0], col->ne[1] * col->ne[2]),
                quant_tensor_reshape_2d(ctx0, w, w->ne[0] * w->ne[1], w->ne[2])); // [T, OC]
    }
    if (b) {
        y = quant_tensor_add(ctx0, y, quant_tensor_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    return y;
}

// causal AudioVAE encoder: waveform -> mu of the latents, 4 latents per output row
quant_tensor_cgraph * fusion_mtmd_graph_voxcpm2_spkenc::build() {
    using g = fusion_mtmd_graph_voxcpm2_gen;
    const auto & m = model.voxcpm2;
    fusion_mtmd_graph_qwen3tts_gen::code2wav act(*this);

    // the preprocessor hands over the waveform as a single-row "mel"
    quant_tensor_tensor * inp_raw = build_inp_raw(1);
    quant_tensor_tensor * x = quant_tensor_reshape_2d(ctx0, inp_raw, inp_raw->ne[0], 1); // [T, 1]

    x = conv(x, m.enc_conv_in_w, m.enc_conv_in_b, 1, 1, (int) m.enc_conv_in_w->ne[0] - 1, false);
    for (size_t ib = 0; ib < m.enc.size(); ib++) {
        const auto & blk = m.enc[ib];
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & ru  = blk.res[ir];
            const int    dil = g::res_dilations[ir];
            quant_tensor_tensor * h = act.snake(x, ru.act1_alpha, ru.act1_beta);
            h = conv(h, ru.conv1_w, ru.conv1_b, 1, dil, (int) (ru.conv1_w->ne[0] - 1) * dil, true);
            h = act.snake(h, ru.act2_alpha, ru.act2_beta);
            h = conv(h, ru.conv2_w, ru.conv2_b, 1, 1, 0, false);
            x = quant_tensor_add(ctx0, x, h);
        }
        x = act.snake(x, blk.snake_alpha, blk.snake_beta);
        // kernel 2 * stride, the causal padding is one stride
        const int stride = (int) (blk.conv_w->ne[0] / 2);
        x = conv(x, blk.conv_w, blk.conv_b, stride, 1, stride, false);
        cb(x, "vae_enc_block", (int) ib);
    }
    x = conv(x, m.enc_mu_w, m.enc_mu_b, 1, 1, (int) m.enc_mu_w->ne[0] - 1, false); // [T / hop, n_latent]

    x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));
    x = quant_tensor_reshape_2d(ctx0, x, g::n_latent * g::n_patch, x->ne[1] / g::n_patch);
    quant_tensor_build_forward_expand(gf, x);
    return gf;
}
