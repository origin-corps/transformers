/*
 * Ported from tools/mtmd/models/soprano.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"
#include "../fusion_mtmd_audio.h"

// Soprano Vocos: normalized Qwen3 hidden states -> STFT coefficients.
quant_tensor_cgraph * fusion_mtmd_graph_soprano::build() {
    const auto & v = model.vocos;
    const int n_inp = hparams.projection_dim;
    const int n_up = upscale * (n_frames - 1) + 1;
    quant_tensor_tensor * cur = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, n_inp, n_frames);
    quant_tensor_set_name(cur, "inp_feats");
    quant_tensor_set_input(cur);

    cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
    cur = quant_tensor_interpolate(ctx0, cur, n_up, n_inp, 1, 1, static_cast<uint32_t>(QUANT_TENSOR_SCALE_MODE_BILINEAR) | static_cast<uint32_t>(QUANT_TENSOR_SCALE_FLAG_ALIGN_CORNERS));
    if (quant_tensor_n_dims(v.input_w) == 3) {
        const int k = v.input_w->ne[0];
        cur = quant_tensor_conv_1d(ctx0, v.input_w, cur, 1, k / 2, 1);
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
    } else {
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cur = build_mm(v.input_w, cur);
    }
    cur = quant_tensor_add(ctx0, cur, v.input_b);
    cur = build_norm(cur, v.norm_w, v.norm_b, NORM_TYPE_NORMAL, eps, -1);

    for (size_t il = 0; il < v.blocks.size(); ++il) {
        const auto & b = v.blocks[il];
        const int k = b.dwconv_w->ne[0];
        quant_tensor_tensor * residual = cur;
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cur = quant_tensor_conv_1d_dw(ctx0, b.dwconv_w, cur, 1, k / 2, 1);
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cur = quant_tensor_add(ctx0, cur, b.dwconv_b);
        cur = build_norm(cur, b.norm_w, b.norm_b, NORM_TYPE_NORMAL, eps, il);
        cur = quant_tensor_add(ctx0, build_mm(b.pw1_w, cur), b.pw1_b);
        cur = quant_tensor_gelu_erf(ctx0, cur);
        cur = quant_tensor_add(ctx0, build_mm(b.pw2_w, cur), b.pw2_b);
        cur = quant_tensor_add(ctx0, residual, quant_tensor_mul(ctx0, cur, b.gamma));
        cb(cur, "vocos_block", il);
    }
    cur = build_norm(cur, v.output_norm_w, v.output_norm_b, NORM_TYPE_NORMAL, eps, -1);
    cur = quant_tensor_add(ctx0, build_mm(v.output_w, cur), v.output_b);
    cb(cur, "vocos_head", -1);

    // the head holds n_fft/2+1 log-magnitudes followed by n_fft/2+1 phases
    const int n_bins = v.output_w->ne[1] / 2;
    quant_tensor_tensor * mag = quant_tensor_view_2d(ctx0, cur, n_bins, n_up, cur->nb[1], 0);
    quant_tensor_tensor * phase = quant_tensor_view_2d(ctx0, cur, n_bins, n_up, cur->nb[1], n_bins * sizeof(float));
    mag = quant_tensor_clamp(ctx0, quant_tensor_exp(ctx0, quant_tensor_cont(ctx0, mag)), 0.0f, 100.0f);
    phase = quant_tensor_cont(ctx0, phase);
    quant_tensor_tensor * re = quant_tensor_mul(ctx0, mag, quant_tensor_cos(ctx0, phase));
    quant_tensor_tensor * im = quant_tensor_mul(ctx0, mag, quant_tensor_sin(ctx0, phase));
    re = quant_tensor_reshape_3d(ctx0, re, 1, n_bins, n_up);
    im = quant_tensor_reshape_3d(ctx0, im, 1, n_bins, n_up);
    cur = quant_tensor_concat(ctx0, re, im, 0);
    quant_tensor_set_name(cur, "out_audio");
    quant_tensor_set_output(cur);
    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}

void fusion_mtmd_graph_soprano::decode_spectrum(const fusion_mtmd_model & model, const std::vector<float> & spectrum, std::vector<float> & pcm) {
    const int n_frame_vals = model.vocos.output_w->ne[1];
    const int n_fft = n_frame_vals - 2;
    const int hop_length = model.hparams.audio_hop_len;
    const size_t n_frames = spectrum.size() / n_frame_vals;
    fusion_mtmd_audio_streaming_istft istft(n_fft, hop_length);
    pcm.clear();
    for (size_t i = 0; i < n_frames; ++i) {
        auto frame = istft.process_frame(spectrum.data() + i * n_frame_vals);
        pcm.insert(pcm.end(), frame.begin(), frame.end());
    }
    auto tail = istft.flush();
    pcm.insert(pcm.end(), tail.begin(), tail.end());
    // the shared ISTFT removes (n_fft - hop) / 2 samples, torch.istft(center=True) removes n_fft / 2
    pcm.erase(pcm.begin(), pcm.begin() + hop_length / 2);
    pcm.resize((n_frames - 1) * hop_length);
}
