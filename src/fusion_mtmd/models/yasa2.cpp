/*
 * Ported from tools/mtmd/models/yasa2.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
// ABOUTME: Yasa2 vision encoder graph builder for ConvNeXt-based architecture.
// ABOUTME: Implements patch embedding, ConvNeXt stages with GRN, and adaptive pooling.

#include "fusion_mtmd_models.h"

static quant_tensor_tensor * add_channel_bias(
        quant_tensor_context * ctx0,
        quant_tensor_tensor * x_whcb,
        quant_tensor_tensor * b_c) {
    if (!b_c) {
        return x_whcb;
    }
    quant_tensor_tensor * b4 = quant_tensor_reshape_4d(ctx0, b_c, 1, 1, b_c->ne[0], 1);
    return quant_tensor_add(ctx0, x_whcb, b4);
}

static quant_tensor_tensor * mul_channel_weight(
        quant_tensor_context * ctx0,
        quant_tensor_tensor * x_whcb,
        quant_tensor_tensor * w_c) {
    if (!w_c) {
        return x_whcb;
    }
    quant_tensor_tensor * w4 = quant_tensor_reshape_4d(ctx0, w_c, 1, 1, w_c->ne[0], 1);
    return quant_tensor_mul(ctx0, x_whcb, w4);
}

quant_tensor_tensor * fusion_mtmd_graph_yasa2::layer_norm_channels(quant_tensor_tensor * inp, quant_tensor_tensor * w, quant_tensor_tensor * b, float eps) {
    // Match HF ConvNextLayerNorm(channels_first):
    // u = mean_c(x), s = mean_c((x-u)^2), x = (x-u)/sqrt(s+eps)
    // cast back to input dtype before affine.
    quant_tensor_tensor * cur = quant_tensor_permute(ctx0, inp, 2, 1, 0, 3); // [W,H,C,B] -> [C,H,W,B]
    cur = quant_tensor_cont(ctx0, cur);

    quant_tensor_tensor * u = quant_tensor_mean(ctx0, cur);                 // [1,H,W,B]
    quant_tensor_tensor * xm = quant_tensor_sub(ctx0, cur, u);              // [C,H,W,B]

    quant_tensor_tensor * s = quant_tensor_mul(ctx0, xm, xm);               // [C,H,W,B]
    s = quant_tensor_mean(ctx0, s);                                 // [1,H,W,B]
    s = quant_tensor_clamp(ctx0, s, eps, 1e30f);                    // avoid div-by-zero in no-alloc warmup
    s = quant_tensor_sqrt(ctx0, s);                                 // [1,H,W,B]

    quant_tensor_tensor * xhat = quant_tensor_div(ctx0, xm, s);             // [C,H,W,B]
    xhat = quant_tensor_permute(ctx0, xhat, 2, 1, 0, 3);            // [W,H,C,B]
    xhat = quant_tensor_cont(ctx0, xhat);
    xhat = mul_channel_weight(ctx0, xhat, w);
    xhat = add_channel_bias(ctx0, xhat, b);
    return xhat;
}

quant_tensor_tensor * fusion_mtmd_graph_yasa2::convnext_grn(quant_tensor_tensor * inp, quant_tensor_tensor * w, quant_tensor_tensor * b) {
    // Exact ConvNeXtV2 GRN:
    // Gx = ||x||_2 over spatial dims (W,H), Nx = Gx / (mean_c(Gx) + eps)
    // y  = w * (x * Nx) + b + x
    const int64_t wdim = inp->ne[0];
    const int64_t hdim = inp->ne[1];
    const int64_t cdim = inp->ne[2];
    const int64_t bdim = inp->ne[3];

    // Keep GRN math in fp32 for stability; fp16/bf16 accumulation can drift.
    quant_tensor_tensor * sq = quant_tensor_mul(ctx0, inp, inp);
    quant_tensor_tensor * sq_flat = quant_tensor_reshape_4d(ctx0, sq, wdim * hdim, cdim, 1, bdim);   // [WH,C,1,B]
    quant_tensor_tensor * gx = quant_tensor_sum_rows(ctx0, sq_flat);                                   // [1,C,1,B]
    gx = quant_tensor_sqrt(ctx0, gx);                                                           // [1,C,1,B]

    quant_tensor_tensor * gx_ch_first = quant_tensor_permute(ctx0, gx, 1, 0, 2, 3);                    // [C,1,1,B]
    gx_ch_first = quant_tensor_cont(ctx0, gx_ch_first);
    quant_tensor_tensor * gx_mean = quant_tensor_mean(ctx0, gx_ch_first);                              // [1,1,1,B]

    gx_mean = quant_tensor_clamp(ctx0, gx_mean, 1e-6f, 1e30f);                                  // approx +eps, warmup-safe
    quant_tensor_tensor * nx = quant_tensor_div(ctx0, gx, gx_mean);                                    // [1,C,1,B]
    nx = quant_tensor_permute(ctx0, nx, 0, 2, 1, 3);                                            // [1,1,C,B]
    nx = quant_tensor_cont(ctx0, nx);

    quant_tensor_tensor * xnx = quant_tensor_mul(ctx0, inp, nx);
    xnx = mul_channel_weight(ctx0, xnx, w);
    xnx = add_channel_bias(ctx0, xnx, b);
    return quant_tensor_add(ctx0, inp, xnx);
}

quant_tensor_cgraph * fusion_mtmd_graph_yasa2::build() {
    quant_tensor_tensor * cur = build_inp_raw();

    // Patch embedding Conv2d(kernel=4, stride=4)
    cur = quant_tensor_conv_2d(ctx0, model.yasa_patch_w, cur, patch_size, patch_size, 0, 0, 1, 1);
    cur = add_channel_bias(ctx0, cur, model.yasa_patch_b);
    quant_tensor_set_name(cur, "yasa2_patch_conv_out");
    cb(cur, "yasa2_patch_conv_out", -1);
    cur = layer_norm_channels(cur, model.yasa_patch_ln_w, model.yasa_patch_ln_b, eps);
    quant_tensor_set_name(cur, "yasa2_patch_ln_out");
    cb(cur, "yasa2_patch_ln_out", -1);

    // ConvNeXt stages
    for (size_t s = 0; s < model.yasa_stages.size(); ++s) {
        const auto & stage = model.yasa_stages[s];

        if (stage.down_conv_w) {
            cur = layer_norm_channels(cur, stage.down_ln_w, stage.down_ln_b, eps);
            cur = quant_tensor_conv_2d(ctx0, stage.down_conv_w, cur, 2, 2, 0, 0, 1, 1);
            cur = add_channel_bias(ctx0, cur, stage.down_conv_b);
            quant_tensor_format_name(cur, "yasa2_stage%zu_down_out", s);
        }

        for (size_t bi = 0; bi < stage.blocks.size(); ++bi) {
            const auto & blk = stage.blocks[bi];
            quant_tensor_tensor * res = cur;

            quant_tensor_tensor * x = quant_tensor_conv_2d_dw(ctx0, blk.dw_w, cur, 1, 1, 3, 3, 1, 1);
            x = add_channel_bias(ctx0, x, blk.dw_b);
            x = layer_norm_channels(x, blk.ln_w, blk.ln_b, eps);

            // pwconv1/pwconv2 are HF Linear layers over channels; implement via matmul on tokens.
            const int64_t w = x->ne[0];
            const int64_t h = x->ne[1];
            const int64_t b = x->ne[3];

            quant_tensor_tensor * tok = quant_tensor_reshape_3d(ctx0, x, w * h, x->ne[2], b); // [T,C,B]
            tok = quant_tensor_permute(ctx0, tok, 1, 0, 2, 3);                        // [C,T,B]
            tok = quant_tensor_cont(ctx0, tok);

            tok = quant_tensor_mul_mat(ctx0, blk.pw1_w, tok);                         // [4C,T,B]
            if (blk.pw1_b) {
                quant_tensor_tensor * b1 = quant_tensor_reshape_3d(ctx0, blk.pw1_b, blk.pw1_b->ne[0], 1, 1); // [4C,1,1]
                tok = quant_tensor_add(ctx0, tok, b1);
            }
            x = quant_tensor_permute(ctx0, tok, 1, 0, 2, 3);                         // [T,4C,B]
            x = quant_tensor_cont(ctx0, x);
            x = quant_tensor_reshape_4d(ctx0, x, w, h, tok->ne[0], b);               // [W,H,4C,B]
            x = quant_tensor_gelu_erf(ctx0, x);
            x = convnext_grn(x, blk.grn_w, blk.grn_b);

            tok = quant_tensor_reshape_3d(ctx0, x, w * h, x->ne[2], b);              // [T,4C,B]
            tok = quant_tensor_permute(ctx0, tok, 1, 0, 2, 3);                       // [4C,T,B]
            tok = quant_tensor_cont(ctx0, tok);

            tok = quant_tensor_mul_mat(ctx0, blk.pw2_w, tok);                        // [C,T,B]
            if (blk.pw2_b) {
                quant_tensor_tensor * b2 = quant_tensor_reshape_3d(ctx0, blk.pw2_b, blk.pw2_b->ne[0], 1, 1); // [C,1,1]
                tok = quant_tensor_add(ctx0, tok, b2);
            }
            x = quant_tensor_permute(ctx0, tok, 1, 0, 2, 3);                         // [T,C,B]
            x = quant_tensor_cont(ctx0, x);
            x = quant_tensor_reshape_4d(ctx0, x, w, h, tok->ne[0], b);               // [W,H,C,B]

            cur = quant_tensor_add(ctx0, res, x);
            quant_tensor_format_name(cur, "yasa2_stage%zu_blk%zu_out", s, bi);
        }
    }

    // HF path adds vision position embeddings BEFORE adaptive pooling.
    const int64_t pre_w = cur->ne[0];
    const int64_t pre_h = cur->ne[1];
    quant_tensor_tensor * tokens_pre = quant_tensor_reshape_3d(ctx0, cur, pre_w * pre_h, cur->ne[2], cur->ne[3]); // [T,C,B]
    tokens_pre = quant_tensor_permute(ctx0, tokens_pre, 1, 0, 2, 3); // [C,T,B]
    tokens_pre = quant_tensor_cont(ctx0, tokens_pre);
    if (model.yasa_vision_pos_embed && tokens_pre->ne[1] == model.yasa_vision_pos_embed->ne[1]) {
        const int64_t n_ch = model.yasa_vision_pos_embed->ne[0];
        const int64_t n_tokens = model.yasa_vision_pos_embed->ne[1];
        quant_tensor_tensor * pos = quant_tensor_reshape_3d(ctx0, model.yasa_vision_pos_embed, (int) n_ch, (int) n_tokens, 1);
        tokens_pre = quant_tensor_add(ctx0, tokens_pre, pos);
    }
    cur = quant_tensor_permute(ctx0, tokens_pre, 1, 0, 2, 3); // [T,C,B]
    cur = quant_tensor_cont(ctx0, cur);
    cur = quant_tensor_reshape_4d(ctx0, cur, pre_w, pre_h, cur->ne[1], cur->ne[2]); // [W,H,C,B]

    // AdaptiveAvgPool2d target is 8x8 for real inputs, but warmup can use tiny images.
    const int pooled_w = std::min(8, (int) cur->ne[0]);
    const int pooled_h = std::min(8, (int) cur->ne[1]);
    const int kw = std::max(1, (int) cur->ne[0] / pooled_w);
    const int kh = std::max(1, (int) cur->ne[1] / pooled_h);
    cur = quant_tensor_pool_2d(ctx0, cur, QUANT_TENSOR_OP_POOL_AVG, kw, kh, kw, kh, 0, 0);

    // [W,H,C,B] -> [C,T,B]
    quant_tensor_tensor * tokens = quant_tensor_reshape_3d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2], cur->ne[3]);
    tokens = quant_tensor_permute(ctx0, tokens, 1, 0, 2, 3);
    tokens = quant_tensor_cont(ctx0, tokens);
    cb(tokens, "yasa2_tokens", -1);

    QUANT_TENSOR_ASSERT(model.mm_0_w && model.mm_2_w);
    quant_tensor_tensor * embeddings = build_ffn(
        tokens,
        model.mm_0_w, model.mm_0_b,
        nullptr, nullptr,
        model.mm_2_w, model.mm_2_b,
        FFN_GELU_ERF,
        -1);
    cb(embeddings, "yasa2_emb", -1);

    quant_tensor_build_forward_expand(gf, embeddings);
    return gf;
}
