/*
 * Ported from tools/mtmd/models/lfm3a-gen.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

#include <cmath>

// LFM3-Audio generation
//
// GEN_CODE: one MaskGIT pass of the depthformer, hidden state + known codes (-1 = masked) -> logits per codebook
//           once all codes are known, only the feedback embedding is built
// GEN_WAV : a window of frames -> polar STFT frames of the liquid-codec decoder, the ISTFT runs on the host

// state carried between GEN_WAV calls: rope offset, short-conv taps and attention window of the codec decoder
std::vector<c2w_state_slot> list_lfm3a_gen_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model) {
    std::vector<c2w_state_slot> slots;
    if (model.c2w.tfm_layers.empty()) {
        return slots;
    }
    const int64_t prefix = hparams.wav_tfm_swa - 1;
    slots.push_back({"pos", 1, 1});
    for (size_t il = 0; il < model.c2w.tfm_layers.size(); il++) {
        const auto & layer = model.c2w.tfm_layers[il];
        if (layer.conv_dw_w) {
            slots.push_back({"conv_" + std::to_string(il), layer.conv_dw_w->ne[0] - 1, hparams.wav_tfm_n_embd});
        } else {
            slots.push_back({"k_" + std::to_string(il), layer.k_w->ne[1], prefix});
            slots.push_back({"v_" + std::to_string(il), layer.v_w->ne[1], prefix});
        }
    }
    return slots;
}

// pre-norm LFM block, with the LFM3 sandwich norms when the layer has them
quant_tensor_tensor * fusion_mtmd_graph_lfm3a_gen::build_lfm_layer(quant_tensor_tensor * inpL, const fusion_mtmd_layer & layer, float eps, int il,
                                                    const std::function<quant_tensor_tensor *(quant_tensor_tensor *)> & op) {
    quant_tensor_tensor * cur = build_norm(inpL, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);
    cur = op(cur);
    if (layer.attn_post_norm_w) {
        cur = build_norm(cur, layer.attn_post_norm_w, nullptr, NORM_TYPE_RMS, eps, il);
    }
    inpL = quant_tensor_add(ctx0, cur, inpL);

    cur = build_norm(inpL, layer.ln_2_w, nullptr, NORM_TYPE_RMS, eps, il);
    cur = build_ffn(cur, layer.ff_up_w, nullptr, layer.ff_gate_w, nullptr, layer.ff_down_w, nullptr, FFN_SILU, il);
    if (layer.ff_post_norm_w) {
        cur = build_norm(cur, layer.ff_post_norm_w, nullptr, NORM_TYPE_RMS, eps, il);
    }
    return quant_tensor_add(ctx0, inpL, cur);
}

// GQA with q/k RMSNorm, NEOX rope, an optional cached K/V prefix and the LFM3 per-head sigmoid gate
quant_tensor_tensor * fusion_mtmd_graph_lfm3a_gen::build_lfm_attn(quant_tensor_tensor * cur, const fusion_mtmd_layer & layer, int n_head, int n_head_kv,
                                                   float eps, float rope_theta, int il, quant_tensor_tensor * inp_pos,
                                                   quant_tensor_tensor * kq_mask, quant_tensor_tensor * k_cache, quant_tensor_tensor * v_cache,
                                                   quant_tensor_tensor ** k_all, quant_tensor_tensor ** v_all) {
    const int64_t n_pos   = cur->ne[1];
    const int64_t head_dim = layer.q_norm->ne[0];

    quant_tensor_tensor * Qcur = quant_tensor_reshape_3d(ctx0, build_mm(layer.q_w, cur), head_dim, n_head,    n_pos);
    quant_tensor_tensor * Kcur = quant_tensor_reshape_3d(ctx0, build_mm(layer.k_w, cur), head_dim, n_head_kv, n_pos);
    quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);

    Qcur = build_norm(Qcur, layer.q_norm, nullptr, NORM_TYPE_RMS, eps, il);
    Kcur = build_norm(Kcur, layer.k_norm, nullptr, NORM_TYPE_RMS, eps, il);
    Qcur = quant_tensor_rope_ext(ctx0, Qcur, inp_pos, nullptr, head_dim, QUANT_TENSOR_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    Kcur = quant_tensor_rope_ext(ctx0, Kcur, inp_pos, nullptr, head_dim, QUANT_TENSOR_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    quant_tensor_tensor * k = quant_tensor_reshape_2d(ctx0, Kcur, head_dim * n_head_kv, n_pos);
    quant_tensor_tensor * v = Vcur;
    if (k_cache) {
        k = quant_tensor_concat(ctx0, k_cache, k, 1);
        v = quant_tensor_concat(ctx0, v_cache, v, 1);
    }
    if (k_all) {
        *k_all = k;
        *v_all = v;
    }
    const int64_t n_kv = k->ne[1];

    quant_tensor_tensor * attn = build_attn(layer.attn_gate_w ? nullptr : layer.o_w, nullptr,
        Qcur,
        quant_tensor_reshape_3d(ctx0, k, head_dim, n_head_kv, n_kv),
        quant_tensor_reshape_3d(ctx0, v, head_dim, n_head_kv, n_kv),
        kq_mask, 1.0f / sqrtf((float) head_dim), il);
    if (layer.attn_gate_w) {
        quant_tensor_tensor * gate = quant_tensor_sigmoid(ctx0, build_mm(layer.attn_gate_w, cur));
        attn = quant_tensor_mul(ctx0, quant_tensor_reshape_3d(ctx0, attn, head_dim, n_head, n_pos), quant_tensor_reshape_3d(ctx0, gate, 1, n_head, n_pos));
        attn = build_mm(layer.o_w, quant_tensor_reshape_2d(ctx0, attn, head_dim * n_head, n_pos));
    }
    return attn;
}

// short conv: in_proj -> b * x -> causal depthwise conv over [conv_state | x] -> c * conv -> out_proj
quant_tensor_tensor * fusion_mtmd_graph_lfm3a_gen::build_lfm_conv(quant_tensor_tensor * cur, const fusion_mtmd_layer & layer, int il,
                                                   quant_tensor_tensor * conv_state, quant_tensor_tensor ** conv_state_out) {
    const int64_t n_embd_c = cur->ne[0];
    const int64_t n_pos    = cur->ne[1];

    quant_tensor_tensor * bcx = build_mm(layer.conv_pw1_w, cur);
    quant_tensor_tensor * b = quant_tensor_view_2d(ctx0, bcx, n_embd_c, n_pos, bcx->nb[1], 0);
    quant_tensor_tensor * c = quant_tensor_view_2d(ctx0, bcx, n_embd_c, n_pos, bcx->nb[1], quant_tensor_row_size(bcx->type, n_embd_c));
    quant_tensor_tensor * x = quant_tensor_view_2d(ctx0, bcx, n_embd_c, n_pos, bcx->nb[1], quant_tensor_row_size(bcx->type, 2 * n_embd_c));

    quant_tensor_tensor * bx = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, quant_tensor_mul(ctx0, b, x)));
    bx = quant_tensor_concat(ctx0, conv_state, bx, 0);
    const int64_t d_conv = conv_state->ne[0];
    *conv_state_out = quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, bx, d_conv, n_embd_c, bx->nb[1], (size_t) n_pos * bx->nb[0]));

    cur = quant_tensor_ssm_conv(ctx0, quant_tensor_reshape_3d(ctx0, bx, bx->ne[0], n_embd_c, 1), layer.conv_dw_w);
    cur = quant_tensor_mul(ctx0, c, quant_tensor_reshape_2d(ctx0, cur, n_embd_c, n_pos));
    cb(cur, "conv", il);
    return build_mm(layer.conv_pw2_w, cur);
}

quant_tensor_tensor * fusion_mtmd_graph_lfm3a_gen::build_gen_code() {
    quant_tensor_tensor * embd_w = model.gen_code_embd_w; // [n_embd, n_vocab, n_codebooks], tied to the output head
    const int64_t n_cb    = embd_w->ne[2];
    const int64_t n_vocab = embd_w->ne[1];

    // rows of the merged per-codebook tables: code + codebook * n_vocab
    quant_tensor_tensor * inp_codes = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_cb);
    quant_tensor_set_name(inp_codes, "inp_codes");
    quant_tensor_set_input(inp_codes);

    // feedback embedding for the backbone
    quant_tensor_tensor * fb = quant_tensor_get_rows(ctx0, model.gen_code_out_embd_w, inp_codes); // [n_mmproj_embd, n_cb]
    fb = quant_tensor_sum_rows(ctx0, quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, fb)));
    fb = quant_tensor_reshape_2d(ctx0, fb, n_mmproj_embd, 1);
    cb(fb, "gen_embd", -1);
    if (all_known) {
        return fb;
    }

    quant_tensor_tensor * h_state = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_F32, n_mmproj_embd);
    quant_tensor_set_name(h_state, "inp_raw");
    quant_tensor_set_input(h_state);

    // 1 for a revealed codebook, 0 for a masked one
    quant_tensor_tensor * inp_mask = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 1, n_cb);
    quant_tensor_set_name(inp_mask, "inp_mask");
    quant_tensor_set_input(inp_mask);

    // one position per codebook: projected hidden state + token embedding or the mask embedding
    quant_tensor_tensor * cur = quant_tensor_add(ctx0, build_mm(model.gen_code_proj_in_w, h_state), model.gen_code_proj_in_b);
    cur = quant_tensor_reshape_2d(ctx0, cur, n_embd, n_cb);

    quant_tensor_tensor * tok = quant_tensor_get_rows(ctx0, quant_tensor_reshape_2d(ctx0, embd_w, n_embd, n_vocab * n_cb), inp_codes);
    tok = quant_tensor_mul(ctx0, tok, inp_mask);
    quant_tensor_tensor * msk = quant_tensor_mul(ctx0, quant_tensor_repeat(ctx0, model.gen_code_mask_embd, cur), quant_tensor_scale_bias(ctx0, inp_mask, -1.0f, 1.0f));
    cur = quant_tensor_add(ctx0, cur, quant_tensor_add(ctx0, tok, msk));
    cb(cur, "depth_inp", -1);

    // bidirectional: no mask, no state
    quant_tensor_tensor * inp_pos = quant_tensor_cast(ctx0, quant_tensor_arange(ctx0, 0.0f, (float) n_cb, 1.0f), QUANT_TENSOR_TYPE_I32);
    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];
        cur = build_lfm_layer(cur, layer, eps, il, [&](quant_tensor_tensor * x) {
            return build_lfm_attn(x, layer, hparams.n_head, hparams.n_head_kv, eps, hparams.rope_theta, il, inp_pos,
                                  nullptr, nullptr, nullptr, nullptr, nullptr);
        });
    }

    cur = build_norm(cur, model.gen_code_norm_w, nullptr, NORM_TYPE_RMS, eps, -1);
    cur = build_norm(cur, model.gen_code_head_norm_w, nullptr, NORM_TYPE_RMS, eps, -1); // per codebook
    quant_tensor_tensor * logits = quant_tensor_mul_mat(ctx0, embd_w, quant_tensor_reshape_3d(ctx0, cur, n_embd, 1, n_cb)); // [n_vocab, 1, n_cb]
    logits = quant_tensor_reshape_2d(ctx0, logits, n_vocab, n_cb);
    quant_tensor_set_name(logits, "out_feats");
    quant_tensor_set_output(logits);
    quant_tensor_build_forward_expand(gf, logits);

    return fb;
}

quant_tensor_tensor * fusion_mtmd_graph_lfm3a_gen::build_gen_wav() {
    const auto & c2w = model.c2w;
    const int64_t n_cb   = model.gen_code_embd_w->ne[2];
    const int64_t n_fs   = hparams.wav_frame_stack;
    const int64_t n_pos  = n_fs * n_frames;
    const int64_t prefix = hparams.wav_tfm_swa - 1;

    // frame-major codes
    quant_tensor_tensor * inp_codes = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_cb * n_frames);
    quant_tensor_set_name(inp_codes, "inp_codes");
    quant_tensor_set_input(inp_codes);

    std::map<std::string, quant_tensor_tensor *> state_in;
    std::vector<std::pair<std::string, quant_tensor_tensor *>> state_out;
    for (const auto & slot : list_lfm3a_gen_state_slots(hparams, model)) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, slot.ne0, slot.ne1);
        quant_tensor_set_name(t, ("state_in_" + slot.name).c_str());
        quant_tensor_set_input(t);
        state_in[slot.name] = t;
    }

    // FSQ decode: every codebook shares the level table, one projection over the n_cb code vectors of a frame
    quant_tensor_tensor * q = quant_tensor_get_rows(ctx0, c2w.quant_first_cb_w, inp_codes); // [n_lvl, n_cb * n_frames]
    q = quant_tensor_reshape_2d(ctx0, q, q->ne[0] * n_cb, n_frames);
    quant_tensor_tensor * cur = quant_tensor_add(ctx0, build_mm(c2w.quant_first_out_w, q), c2w.quant_first_out_b);
    cur = quant_tensor_add(ctx0, build_mm(c2w.tfm_in_proj_w, cur), c2w.tfm_in_proj_b); // [n_embd_dec, n_frames]
    const int64_t n_embd_dec = cur->ne[0];

    // nearest-exact upsampling: every frame becomes n_fs decoder positions
    cur = quant_tensor_repeat_4d(ctx0, quant_tensor_reshape_3d(ctx0, cur, n_embd_dec, 1, n_frames), n_embd_dec, n_fs, n_frames, 1);
    cur = quant_tensor_reshape_2d(ctx0, cur, n_embd_dec, n_pos);

    // positions continue across calls from the "pos" slot, see fusion_mtmd_subcontext::encode()
    quant_tensor_tensor * inp_pos = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(inp_pos, "positions");
    quant_tensor_set_input(inp_pos);
    state_out.push_back({"pos", quant_tensor_scale_bias(ctx0, state_in.at("pos"), 1.0f, (float) n_pos)});

    // sliding-window causal mask over [cached window | this chunk]
    quant_tensor_tensor * kq_mask = build_inp_attn_mask(prefix + n_pos, n_pos);

    const float eps_dec = hparams.wav_tfm_eps;
    for (size_t il = 0; il < c2w.tfm_layers.size(); il++) {
        const auto & layer = c2w.tfm_layers[il];
        cur = build_lfm_layer(cur, layer, eps_dec, (int) il, [&](quant_tensor_tensor * x) {
            if (layer.conv_dw_w) {
                const std::string name = "conv_" + std::to_string(il);
                quant_tensor_tensor * st = nullptr;
                quant_tensor_tensor * out = build_lfm_conv(x, layer, (int) il, state_in.at(name), &st);
                state_out.push_back({name, st});
                return out;
            }
            // this chunk's tail of the window is kept for the next call
            const std::string k_name = "k_" + std::to_string(il);
            const std::string v_name = "v_" + std::to_string(il);
            quant_tensor_tensor * k = nullptr;
            quant_tensor_tensor * v = nullptr;
            quant_tensor_tensor * out = build_lfm_attn(x, layer, hparams.wav_tfm_n_head, hparams.wav_tfm_n_head_kv, eps_dec,
                                               hparams.wav_tfm_rope_theta, (int) il, inp_pos, kq_mask,
                                               state_in.at(k_name), state_in.at(v_name), &k, &v);
            state_out.push_back({k_name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, k, k->ne[0], prefix, k->nb[1], (size_t) n_pos * k->nb[1]))});
            state_out.push_back({v_name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, v, v->ne[0], prefix, v->nb[1], (size_t) n_pos * v->nb[1]))});
            return out;
        });
    }

    cur = build_norm(cur, c2w.tfm_output_norm_w, nullptr, NORM_TYPE_RMS, eps_dec, -1);
    cur = quant_tensor_add(ctx0, build_mm(c2w.tfm_out_proj_w, cur), c2w.tfm_out_proj_b); // [2 * n_bins, n_pos]
    cb(cur, "polar_out", -1);

    for (const auto & s : state_out) {
        quant_tensor_set_name(s.second, ("state_out_" + s.first).c_str());
        quant_tensor_set_output(s.second);
        quant_tensor_build_forward_expand(gf, s.second);
    }

    quant_tensor_set_name(cur, "out_feats");
    quant_tensor_set_output(cur);
    return cur;
}

quant_tensor_cgraph * fusion_mtmd_graph_lfm3a_gen::build() {
    quant_tensor_tensor * out = gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV ? build_gen_wav() : build_gen_code();
    quant_tensor_build_forward_expand(gf, out);
    return gf;
}
