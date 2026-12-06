/*
 * Ported from tools/mtmd/models/pockettts-spkenc.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// voice-prompt encoder: raw 24kHz waveform -> one conditioning row per 12.5Hz frame
// mimi encoder (SEANet + transformer + downsample), then flow_lm.speaker_proj_weight

// pre-norm block with layer scale on both residual paths, see mimi_transformer.py
quant_tensor_tensor * fusion_mtmd_graph_pockettts_spkenc::tfm_layer_forward(quant_tensor_tensor * cur, const fusion_mtmd_layer & layer, quant_tensor_tensor * inp_pos, quant_tensor_tensor * kq_mask, int il) const {
    const int64_t n_pos      = cur->ne[1];
    const int     tfm_d_head = (int) cur->ne[0] / tfm_n_head;

    quant_tensor_tensor * inp = cur;

    cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, tfm_eps, il);

    quant_tensor_tensor * Qcur = build_mm(layer.q_w, cur);
    quant_tensor_tensor * Kcur = build_mm(layer.k_w, cur);
    quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);

    Qcur = quant_tensor_reshape_3d(ctx0, Qcur, tfm_d_head, tfm_n_head, n_pos);
    Kcur = quant_tensor_reshape_3d(ctx0, Kcur, tfm_d_head, tfm_n_head, n_pos);
    Vcur = quant_tensor_reshape_3d(ctx0, Vcur, tfm_d_head, tfm_n_head, n_pos);

    Qcur = quant_tensor_rope_ext(ctx0, Qcur, inp_pos, nullptr, tfm_d_head, tfm_rope_type, 0,
                         tfm_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    Kcur = quant_tensor_rope_ext(ctx0, Kcur, inp_pos, nullptr, tfm_d_head, tfm_rope_type, 0,
                         tfm_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    cur = build_attn(layer.o_w, nullptr, Qcur, Kcur, Vcur, kq_mask, 1.0f / sqrtf((float) tfm_d_head), il);
    cur = quant_tensor_mul(ctx0, cur, layer.ls_1_w);
    cur = quant_tensor_add(ctx0, cur, inp);

    inp = cur;
    cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, tfm_eps, il);
    cur = build_ffn(cur, layer.ff_up_w, nullptr, nullptr, nullptr, layer.ff_down_w, nullptr, tfm_ffn_type, il);
    cur = quant_tensor_mul(ctx0, cur, layer.ls_2_w);
    cur = quant_tensor_add(ctx0, cur, inp);

    return cur;
}

quant_tensor_tensor * fusion_mtmd_graph_pockettts_spkenc::encode(const fusion_mtmd_graph_pockettts_seanet & seanet, quant_tensor_tensor * x, const std::vector<fusion_mtmd_layer> & layers) {
    quant_tensor_tensor * cur = seanet.encode(x);
    cb(cur, "mimi_enc", -1);

    // [T, 512] -> transformer works on [512, T]
    cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));

    quant_tensor_tensor * inp_pos = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, cur->ne[1]);
    quant_tensor_set_name(inp_pos, "inp_pos");
    quant_tensor_set_input(inp_pos);

    // the mimi transformer is causal with a sliding window, see _build_attention_mask()
    quant_tensor_tensor * kq_mask = build_inp_attn_mask(cur->ne[1], cur->ne[1]);

    for (size_t il = 0; il < layers.size(); il++) {
        cur = tfm_layer_forward(cur, layers[il], inp_pos, kq_mask, (int) il);
    }
    cb(cur, "mimi_enc_tfm", -1);

    // downsample to the model frame rate, [512, T] -> [T, 512] -> [T / mimi_downsample, C]
    cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
    cur = seanet.conv1d(cur, model.downsample_w, nullptr, hparams.mimi_downsample, 1, true);
    cb(cur, "mimi_downsample", -1);

    return cur;
}

quant_tensor_cgraph * fusion_mtmd_graph_pockettts_spkenc::build() {
    // the preprocessor hands over the waveform as a single-row "mel", already [n_samples, 1]
    quant_tensor_tensor * inp_raw = build_inp_raw(1);
    quant_tensor_tensor * cur = quant_tensor_reshape_2d(ctx0, inp_raw, inp_raw->ne[0], inp_raw->ne[1]);

    fusion_mtmd_graph_pockettts_seanet seanet(*this);
    cur = encode(seanet, cur, model.layers);

    // voice latent -> backbone embd
    cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
    cur = build_mm(model.spk_proj_w, cur);
    cb(cur, "spk_proj", -1);

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}
