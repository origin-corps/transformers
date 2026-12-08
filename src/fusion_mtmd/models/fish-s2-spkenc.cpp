/*
 * Ported from tools/mtmd/models/fish-s2-spkenc.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

#include <cmath>
#include <string>
#include <vector>

// reference clip -> codec frames -> backbone input rows, see DAC.encode() and DownsampleResidualVectorQuantize.encode()
// activations are [C, T]; a conv is a sum of matmuls over tap-shifted views: exact in F32, no im2col buffer

// causal conv, w is taps-major [stride * IC, OC, K / stride], see conversion/fish_s2.py
quant_tensor_tensor * fusion_mtmd_graph_fish_s2_spkenc::conv(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride, int dilation) const {
    const int64_t n_tap = w->ne[2];
    const int     pad   = (int) (n_tap - 1) * stride * dilation;
    if (pad > 0) {
        x = quant_tensor_pad_ext(ctx0, x, 0, 0, pad, 0, 0, 0, 0, 0);
    }
    if (stride > 1) {
        // stride frames per column, then each tap group is one matmul
        x = quant_tensor_reshape_2d(ctx0, x, x->ne[0] * stride, x->ne[1] / stride);
    }
    const int64_t n_out = x->ne[1] - (n_tap - 1) * dilation;
    quant_tensor_tensor * y = nullptr;
    for (int64_t k = 0; k < n_tap; k++) {
        quant_tensor_tensor * wk = quant_tensor_view_2d(ctx0, w, w->ne[0], w->ne[1], w->nb[1], (size_t) k * w->nb[2]);
        quant_tensor_tensor * xk = quant_tensor_view_2d(ctx0, x, x->ne[0], n_out, x->nb[1], (size_t) k * dilation * x->nb[1]);
        quant_tensor_tensor * yk = quant_tensor_mul_mat(ctx0, wk, xk);
        y = y ? quant_tensor_add(ctx0, y, yk) : yk;
    }
    return quant_tensor_add(ctx0, y, b);
}

// x + sin(alpha * x)^2 / alpha, beta = 1 / alpha is folded at conversion
// NOT-IMPLEMENTED-TRACKED[E-054] @ngxson: on Metal, residual codes match the reference less often than on CPU (89-98% vs 99%), maybe the fast-math sin
quant_tensor_tensor * fusion_mtmd_graph_fish_s2_spkenc::snake(quant_tensor_tensor * x, quant_tensor_tensor * alpha, quant_tensor_tensor * beta) const {
    quant_tensor_tensor * s = quant_tensor_sqr(ctx0, quant_tensor_sin(ctx0, quant_tensor_mul(ctx0, x, alpha)));
    return quant_tensor_add(ctx0, x, quant_tensor_mul(ctx0, s, beta));
}

// causal depthwise conv (w [C, K]) -> LayerNorm -> pwconv1 -> GELU -> pwconv2 -> layer scale -> residual
quant_tensor_tensor * fusion_mtmd_graph_fish_s2_spkenc::convnext(quant_tensor_tensor * x, const fusion_mtmd_code2wav::upsample_block & blk) const {
    const int64_t n_tap = blk.dwconv_w->ne[1];
    const int64_t n_pos = x->ne[1];
    quant_tensor_tensor * xp = quant_tensor_pad_ext(ctx0, x, 0, 0, (int) n_tap - 1, 0, 0, 0, 0, 0);
    quant_tensor_tensor * h  = nullptr;
    for (int64_t k = 0; k < n_tap; k++) {
        quant_tensor_tensor * wk = quant_tensor_view_1d(ctx0, blk.dwconv_w, blk.dwconv_w->ne[0], (size_t) k * blk.dwconv_w->nb[1]);
        quant_tensor_tensor * xk = quant_tensor_view_2d(ctx0, xp, xp->ne[0], n_pos, xp->nb[1], (size_t) k * xp->nb[1]);
        quant_tensor_tensor * hk = quant_tensor_mul(ctx0, xk, wk);
        h = h ? quant_tensor_add(ctx0, h, hk) : hk;
    }
    h = quant_tensor_add(ctx0, h, blk.dwconv_b);
    h = quant_tensor_add(ctx0, quant_tensor_mul(ctx0, quant_tensor_norm(ctx0, h, 1e-6f), blk.norm_w), blk.norm_b);
    h = quant_tensor_gelu_erf(ctx0, quant_tensor_add(ctx0, quant_tensor_mul_mat(ctx0, blk.pw1_w, h), blk.pw1_b));
    h = quant_tensor_add(ctx0, quant_tensor_mul_mat(ctx0, blk.pw2_w, h), blk.pw2_b);
    return quant_tensor_add(ctx0, x, quant_tensor_mul(ctx0, h, blk.gamma));
}

quant_tensor_cgraph * fusion_mtmd_graph_fish_s2_spkenc::build() {
    const auto & c2w = model.c2w;

    // the preprocessor hands over the waveform as a single-row "mel", [n_samples, 1] is also [1, n_samples]
    quant_tensor_tensor * inp_raw = build_inp_raw(1);
    quant_tensor_tensor * x = quant_tensor_reshape_2d(ctx0, inp_raw, 1, inp_raw->ne[0]);

    // windowed causal transformer on a cold start: zero state, positions from 0
    fusion_mtmd_graph_qwen3tts_gen::code2wav dec(*this);
    auto zero_state = [&](const std::string & name, int64_t n0, int64_t n1) {
        dec.state_in[name] = quant_tensor_fill(ctx0, quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, n0, n1), 0.0f);
    };
    auto transformer = [&](quant_tensor_tensor * cur, int il0, int il1, int64_t window, quant_tensor_tensor * norm_w) {
        const int64_t n_kv = model.layers[il0].k_w->ne[1];
        zero_state("tfm_pos", 1, 1);
        for (int il = il0; il < il1; il++) {
            zero_state("tfm_k_" + std::to_string(il), n_kv, window - 1);
            zero_state("tfm_v_" + std::to_string(il), n_kv, window - 1);
            cur = dec.tfm_layer_forward(cur, model.layers[il], il, window);
        }
        return quant_tensor_mul(ctx0, quant_tensor_rms_norm(ctx0, cur, hparams.wav_tfm_eps), norm_w);
    };

    // encoder: entry conv, 4x (3 residual units, Snake, strided conv), transformer, Snake, post conv
    x = conv(x, c2w.dac_entry_w, c2w.dac_entry_b, 1, 1);
    static constexpr int DAC_DILATIONS[3] = { 1, 3, 9 };
    for (const auto & blk : c2w.dac) {
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & res = blk.res[ir];
            quant_tensor_tensor * h = snake(x, res.act1_alpha, res.act1_beta);
            h = conv(h, res.conv1_w, res.conv1_b, 1, DAC_DILATIONS[ir]);
            h = snake(h, res.act2_alpha, res.act2_beta);
            h = conv(h, res.conv2_w, res.conv2_b, 1, 1);
            x = quant_tensor_add(ctx0, x, h);
        }
        x = snake(x, blk.snake_alpha, blk.snake_beta);
        x = conv(x, blk.conv_w, blk.conv_b, (int) (blk.conv_w->ne[0] / x->ne[0]), 1);
    }
    x = transformer(x, 0, n_enc_tfm_layer, 512, model.post_ln_w);
    x = snake(x, c2w.dac_post_snake_alpha, c2w.dac_post_snake_beta);
    x = conv(x, c2w.dac_post_conv_w, c2w.dac_post_conv_b, 1, 1);
    cb(x, "codec_enc", -1);

    // quantizer: 2x (strided conv + ConvNeXt), transformer
    for (const auto & down : c2w.upsample) {
        x = conv(x, down.conv_w, down.conv_b, (int) (down.conv_w->ne[0] / x->ne[0]), 1);
        x = convnext(x, down);
    }
    quant_tensor_tensor * z = transformer(x, n_enc_tfm_layer, (int) model.layers.size(), 128, c2w.tfm_output_norm_w);
    cb(z, "codec_latent", -1);

    // nearest entry by cosine similarity, then the entry through out_proj is removed from the residual
    auto vq = [&](quant_tensor_tensor * in_w, quant_tensor_tensor * in_b, quant_tensor_tensor * cb_norm, quant_tensor_tensor * table) {
        quant_tensor_tensor * e = quant_tensor_add(ctx0, quant_tensor_mul_mat(ctx0, in_w, z), in_b);
        e = quant_tensor_l2_norm(ctx0, e, 1e-12f);
        quant_tensor_tensor * idx = quant_tensor_argmax(ctx0, quant_tensor_mul_mat(ctx0, cb_norm, e));
        z = quant_tensor_sub(ctx0, z, quant_tensor_get_rows(ctx0, table, idx));
        return idx;
    };
    auto page = [&](quant_tensor_tensor * t, int64_t g) {
        return quant_tensor_view_2d(ctx0, t, t->ne[0], t->ne[1], t->nb[1], (size_t) g * t->nb[2]);
    };

    const int64_t n_cb = model.gen_code_embd_w->ne[2];
    std::vector<quant_tensor_tensor *> idx(n_cb);
    idx[0] = vq(c2w.quant_first_in_w, c2w.quant_first_in_b, c2w.quant_first_cb_norm_w, c2w.quant_first_cb_w);
    for (int64_t g = 1; g < n_cb; g++) {
        quant_tensor_tensor * in_b = quant_tensor_view_1d(ctx0, c2w.quant_rest_in_b, c2w.quant_rest_in_b->ne[0], (size_t) (g - 1) * c2w.quant_rest_in_b->nb[1]);
        idx[g] = vq(page(c2w.quant_rest_in_w, g - 1), in_b, page(c2w.quant_rest_cb_norm_w, g - 1), page(c2w.quant_rest_cb_w, g - 1));
    }
    // codes of the clip, read back as the gen-side reference
    for (int64_t g = 0; g < n_cb; g++) {
        quant_tensor_set_name(idx[g], ("out_ref_code_" + std::to_string(g)).c_str());
        quant_tensor_set_output(idx[g]);
        quant_tensor_build_forward_expand(gf, idx[g]);
    }

    quant_tensor_tensor * out = nullptr;
    if (hparams.spkenc_drama3_rows) {
        // drama3 backbone row: (E_lm[semantic] + E_cb[1][code 1]) / sqrt(2), see fusion_mtmd_graph_drama3_gen::build_tower()
        out = quant_tensor_add(ctx0, quant_tensor_get_rows(ctx0, model.gen_code_out_embd_w, idx[0]),
                             quant_tensor_get_rows(ctx0, page(model.gen_code_embd_w, 1), idx[1]));
        out = quant_tensor_scale(ctx0, out, 1.0f / sqrtf(2.0f));
    } else {
        // backbone row: (E_lm[semantic] + sum of E_cb[g][code g]) / sqrt(n_cb + 1), same as fish_s2_gen
        out = quant_tensor_add(ctx0, quant_tensor_get_rows(ctx0, model.gen_code_out_embd_w, idx[0]),
                             quant_tensor_get_rows(ctx0, page(model.gen_code_embd_w, 0), idx[0]));
        for (int64_t g = 1; g < n_cb; g++) {
            out = quant_tensor_add(ctx0, out, quant_tensor_get_rows(ctx0, page(model.gen_code_embd_w, g), idx[g]));
        }
        out = quant_tensor_scale(ctx0, out, 1.0f / sqrtf((float) (n_cb + 1)));
    }
    cb(out, "spk_rows", -1);
    quant_tensor_build_forward_expand(gf, out);

    return gf;
}
