/*
 * Ported from tools/mtmd/models/muse-spark-audio.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// Muse Spark audio tower: a causal conv pyramid over the raw waveform, no attention and no spectrogram
// each stage folds `patch` samples into the channel dim, projects, then runs `depth` residual blocks (depthwise causal conv, RMS norm, GELU MLP)
quant_tensor_cgraph * fusion_mtmd_graph_muse_spark_audio::build() {
    const int kernel = hparams.audio_conv_kernel_size;
    const int n_stage = (int) hparams.audio_patch_sizes.size();

    // shape [1, n_samples], so the first stage folds the same way as the others
    quant_tensor_tensor * cur = build_inp_raw(1);
    cur = quant_tensor_reshape_2d(ctx0, cur, 1, img.nx());
    cb(cur, "inp_raw", -1);

    int bid = 0;
    for (int stage = 0; stage < n_stage; ++stage) {
        const int patch = hparams.audio_patch_sizes[stage];
        const auto & pe = model.a_patches[stage];

        // fold `patch` positions into the channel dim
        cur = quant_tensor_reshape_2d(ctx0, cur, cur->ne[0] * patch, cur->ne[1] / patch);
        cb(cur, "patch_folded", stage);

        QUANT_TENSOR_ASSERT(pe.proj_w->ne[1] == hparams.audio_hidden_sizes[stage]);
        cur = quant_tensor_mul_mat(ctx0, pe.proj_w, cur);
        cur = quant_tensor_add(ctx0, cur, pe.proj_b);
        cur = build_norm(cur, pe.norm_w, nullptr, NORM_TYPE_RMS, hparams.eps, stage);
        cb(cur, "patch_embd", stage);

        for (int i = 0; i < hparams.audio_depths[stage]; ++i, ++bid) {
            const auto & layer = model.layers[bid];
            quant_tensor_tensor * residual = cur;

            // depthwise conv over time, pad on the left so it is causal
            quant_tensor_tensor * conv = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
            conv = quant_tensor_pad_ext(ctx0, conv, kernel - 1, 0, 0, 0, 0, 0, 0, 0);
            conv = quant_tensor_conv_1d_dw(ctx0, layer.conv_w, conv, 1, 0, 1);
            conv = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, conv));
            conv = quant_tensor_add(ctx0, conv, layer.conv_b);
            cb(conv, "conv", bid);

            cur = build_norm(conv, layer.conv_norm_w, nullptr, NORM_TYPE_RMS, hparams.eps, bid);

            cur = build_ffn(cur,
                layer.ff_up_w, layer.ff_up_b,
                nullptr, nullptr,
                layer.ff_down_w, layer.ff_down_b,
                FFN_GELU_ERF, bid);
            cb(cur, "ffn_out", bid);

            cur = quant_tensor_add(ctx0, cur, residual);
            cb(cur, "block_out", bid);
        }
    }

    // the leading context tokens only warm up the causal convs
    const int64_t n_ctx = img.audio_n_ctx / hparams.audio_samples_per_token();
    QUANT_TENSOR_ASSERT(img.audio_n_ctx % hparams.audio_samples_per_token() == 0 && n_ctx < cur->ne[1]);
    if (n_ctx > 0) {
        cur = quant_tensor_view_2d(ctx0, cur, cur->ne[0], cur->ne[1] - n_ctx, cur->nb[1], n_ctx * cur->nb[1]);
    }

    cur = build_norm(cur, model.pre_ln_w, nullptr, NORM_TYPE_RMS, hparams.eps, -1);
    cb(cur, "enc_norm", -1);

    // straight into the text hidden size, no adapter
    cur = quant_tensor_mul_mat(ctx0, model.mm_fc_w, cur);
    cur = quant_tensor_add(ctx0, cur, model.mm_fc_b);
    cur = build_norm(cur, model.post_ln_w, nullptr, NORM_TYPE_RMS, hparams.eps, -1);
    cb(cur, "projected", -1);

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}
