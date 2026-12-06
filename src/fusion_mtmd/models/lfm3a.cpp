/*
 * Ported from tools/mtmd/models/lfm3a.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

#include <algorithm>
#include <memory>

// streaming encoder state: base position, conv left context, short-conv taps and attention window
// a zero state gives the same result as encoding the whole clip
std::vector<c2w_state_slot> list_lfm3a_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model) {
    std::vector<c2w_state_slot> slots;

    const int64_t n_mel  = hparams.n_mel_bins;
    const int64_t n_ch   = model.pre_encode_conv_X_w[0]->ne[3];
    const int64_t prefix = hparams.attn_window_size - 1;

    slots.push_back({"pos", 1, 1});
    slots.push_back({"ds0", 1, n_mel});
    slots.push_back({"ds1", 1, (n_mel / 2) * n_ch});
    slots.push_back({"ds2", 1, (n_mel / 4) * n_ch});
    for (size_t il = 0; il < model.layers.size(); il++) {
        const auto & layer = model.layers[il];
        if (layer.conv_dw_w) {
            slots.push_back({"conv_" + std::to_string(il), layer.conv_dw_w->ne[0] - 1, hparams.n_embd});
        } else {
            slots.push_back({"k_" + std::to_string(il), layer.k_w->ne[1], prefix});
            slots.push_back({"v_" + std::to_string(il), layer.v_w->ne[1], prefix});
        }
    }

    return slots;
}

// LFM3-Audio encoder: conv downsampler (8x in time) -> causal LFM2 stack -> MLP projector
quant_tensor_cgraph * fusion_mtmd_graph_lfm3a::build() {
    const norm_type norm_t = NORM_TYPE_RMS;
    const float rope_theta = hparams.rope_theta;
    const int64_t prefix   = hparams.attn_window_size - 1;

    // the graph always streams, a zero state encodes a clip from its start
    std::map<std::string, quant_tensor_tensor *> state_in;
    std::vector<std::pair<std::string, quant_tensor_tensor *>> state_out;
    for (const auto & slot : list_lfm3a_state_slots(hparams, model)) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, slot.ne0, slot.ne1);
        quant_tensor_set_name(t, ("state_in_" + slot.name).c_str());
        quant_tensor_set_input(t);
        state_in[slot.name] = t;
    }

    // stride-2 conv over [time, freq, ch]; the left column comes from the state and the right edge is zero-padded
    auto conv_down = [&](quant_tensor_tensor * x, const std::string & name, quant_tensor_tensor * w, quant_tensor_tensor * b, bool depthwise) {
        quant_tensor_tensor * left = quant_tensor_reshape_4d(ctx0, state_in.at(name), 1, x->ne[1], x->ne[2], 1);
        x = quant_tensor_concat(ctx0, left, x, 0);
        quant_tensor_tensor * last = quant_tensor_view_4d(ctx0, x, 1, x->ne[1], x->ne[2], 1, x->nb[1], x->nb[2], x->nb[3], (x->ne[0] - 1) * x->nb[0]);
        state_out.push_back({name, quant_tensor_reshape_2d(ctx0, quant_tensor_cont(ctx0, last), 1, x->ne[1] * x->ne[2])});
        x = quant_tensor_pad_ext(ctx0, x, 0, 1, 0, 0, 0, 0, 0, 0);
        x = depthwise ? quant_tensor_conv_2d_dw_direct(ctx0, w, x, 2, 2, 0, 1, 1, 1)
                      : quant_tensor_conv_2d(ctx0, w, x, 2, 2, 0, 1, 1, 1);
        return quant_tensor_add(ctx0, x, b);
    };

    // inp: [n_frames, n_mel, 1]
    quant_tensor_tensor * cur = build_inp_raw(1);

    // downsampler, same layout as the lfm2a pre-encoder but with SiLU
    cur = conv_down(cur, "ds0", model.pre_encode_conv_X_w[0], model.pre_encode_conv_X_b[0], false);
    cur = quant_tensor_silu(ctx0, cur);

    cur = conv_down(cur, "ds1", model.pre_encode_conv_X_w[2], model.pre_encode_conv_X_b[2], true);
    cur = quant_tensor_conv_2d_direct(ctx0, model.pre_encode_conv_X_w[3], cur, 1, 1, 0, 0, 1, 1);
    cur = quant_tensor_add(ctx0, cur, model.pre_encode_conv_X_b[3]);
    cur = quant_tensor_silu(ctx0, cur);

    cur = conv_down(cur, "ds2", model.pre_encode_conv_X_w[5], model.pre_encode_conv_X_b[5], true);
    cur = quant_tensor_conv_2d_direct(ctx0, model.pre_encode_conv_X_w[6], cur, 1, 1, 0, 0, 1, 1);
    cur = quant_tensor_add(ctx0, cur, model.pre_encode_conv_X_b[6]);
    cur = quant_tensor_silu(ctx0, cur);
    cb(cur, "downsample.conv", -1);

    // [n_pos, n_mel/8, n_ch] -> [n_ch * n_mel/8, n_pos]
    const int n_pos = cur->ne[0];
    cur = quant_tensor_reshape_2d(ctx0, cur, n_pos, cur->ne[1] * cur->ne[2]);
    cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
    cur = build_mm(model.pre_encode_out_w, cur);
    cur = quant_tensor_add(ctx0, cur, model.pre_encode_out_b);
    cb(cur, "downsample.out", -1);

    quant_tensor_tensor * positions = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(positions, "positions");
    quant_tensor_set_input(positions);
    state_out.push_back({"pos", quant_tensor_scale_bias(ctx0, state_in.at("pos"), 1.0f, (float) n_pos)});

    // causal mask with a sliding window, shared by all attention layers
    quant_tensor_tensor * kq_mask = build_inp_attn_mask(prefix + n_pos, n_pos);

    quant_tensor_tensor * inpL = cur;

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];

        cur = build_norm(inpL, layer.ln_1_w, nullptr, norm_t, eps, il);
        cb(cur, "operator_norm", il);

        if (layer.conv_dw_w) {
            // short conv: in_proj -> b * x -> causal depthwise conv -> c * conv -> out_proj
            quant_tensor_tensor * bcx = build_mm(layer.conv_pw1_w, cur);
            cb(bcx, "conv_in_proj", il);

            quant_tensor_tensor * b = quant_tensor_view_2d(ctx0, bcx, n_embd, n_pos, bcx->nb[1], 0);
            quant_tensor_tensor * c = quant_tensor_view_2d(ctx0, bcx, n_embd, n_pos, bcx->nb[1], quant_tensor_row_size(bcx->type, n_embd));
            quant_tensor_tensor * x = quant_tensor_view_2d(ctx0, bcx, n_embd, n_pos, bcx->nb[1], quant_tensor_row_size(bcx->type, 2 * n_embd));

            quant_tensor_tensor * bx = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, quant_tensor_mul(ctx0, b, x)));
            const int d_conv = layer.conv_dw_w->ne[0] - 1;
            const std::string name = "conv_" + std::to_string(il);
            bx = quant_tensor_concat(ctx0, state_in.at(name), bx, 0);
            state_out.push_back({name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, bx, d_conv, n_embd, bx->nb[1], (size_t) n_pos * bx->nb[0]))});
            bx = quant_tensor_reshape_3d(ctx0, bx, bx->ne[0], n_embd, 1);

            cur = quant_tensor_ssm_conv(ctx0, bx, layer.conv_dw_w);
            cur = quant_tensor_reshape_2d(ctx0, cur, n_embd, n_pos);
            cb(cur, "conv_conv", il);

            cur = quant_tensor_mul(ctx0, c, cur);
            cur = build_mm(layer.conv_pw2_w, cur);
            cb(cur, "conv_out_proj", il);
        } else {
            quant_tensor_tensor * Qcur = build_mm(layer.q_w, cur);
            quant_tensor_tensor * Kcur = build_mm(layer.k_w, cur);
            quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);

            Qcur = quant_tensor_reshape_3d(ctx0, Qcur, d_head, n_head,    n_pos);
            Kcur = quant_tensor_reshape_3d(ctx0, Kcur, d_head, n_head_kv, n_pos);
            Vcur = quant_tensor_reshape_3d(ctx0, Vcur, d_head, n_head_kv, n_pos);

            Qcur = build_norm(Qcur, layer.q_norm, nullptr, norm_t, eps, il);
            Kcur = build_norm(Kcur, layer.k_norm, nullptr, norm_t, eps, il);

            Qcur = quant_tensor_rope_ext(ctx0, Qcur, positions, nullptr, d_head, QUANT_TENSOR_ROPE_TYPE_NEOX, 0,
                                 rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            Kcur = quant_tensor_rope_ext(ctx0, Kcur, positions, nullptr, d_head, QUANT_TENSOR_ROPE_TYPE_NEOX, 0,
                                 rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // the cached window goes in front, this chunk's tail is kept for the next call
            const std::string k_name = "k_" + std::to_string(il);
            const std::string v_name = "v_" + std::to_string(il);
            const int64_t n_embd_kv = d_head * n_head_kv;
            quant_tensor_tensor * K = quant_tensor_concat(ctx0, state_in.at(k_name), quant_tensor_reshape_2d(ctx0, Kcur, n_embd_kv, n_pos), 1);
            quant_tensor_tensor * V = quant_tensor_concat(ctx0, state_in.at(v_name), quant_tensor_reshape_2d(ctx0, Vcur, n_embd_kv, n_pos), 1);
            state_out.push_back({k_name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, K, n_embd_kv, prefix, K->nb[1], (size_t) n_pos * K->nb[1]))});
            state_out.push_back({v_name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, V, n_embd_kv, prefix, V->nb[1], (size_t) n_pos * V->nb[1]))});
            Kcur = quant_tensor_reshape_3d(ctx0, K, d_head, n_head_kv, prefix + n_pos);
            Vcur = quant_tensor_reshape_3d(ctx0, V, d_head, n_head_kv, prefix + n_pos);

            cur = build_attn(layer.o_w, nullptr, Qcur, Kcur, Vcur, kq_mask, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        cur = quant_tensor_add(ctx0, cur, inpL);
        inpL = cur;

        cur = build_norm(cur, layer.ln_2_w, nullptr, norm_t, eps, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
            layer.ff_up_w, nullptr,
            layer.ff_gate_w, nullptr,
            layer.ff_down_w, nullptr,
            FFN_SILU, il);
        cb(cur, "ffn_out", il);

        cur = quant_tensor_add(ctx0, inpL, cur);
        inpL = cur;
    }

    cur = build_norm(inpL, model.post_ln_w, nullptr, norm_t, eps, -1);
    cb(cur, "embedding_norm", -1);

    // projector: LayerNorm -> Linear -> GELU -> Linear
    cur = build_norm(cur, model.mm_0_w, model.mm_0_b, NORM_TYPE_NORMAL, 1e-5, -1);
    cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_3_w, model.mm_3_b, FFN_GELU_ERF, -1);
    cb(cur, "projected", -1);

    // the state outputs go first so that the embeddings stay the last node of the graph
    for (const auto & s : state_out) {
        quant_tensor_set_name(s.second, ("state_out_" + s.first).c_str());
        quant_tensor_set_output(s.second);
        quant_tensor_build_forward_expand(gf, s.second);
    }

    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}

bool fusion_mtmd_graph_lfm3a::encode_pieces(fusion_mtmd_subcontext * ctx, fusion_mtmd_subctx_encode_params * params) {
    QUANT_TENSOR_ASSERT(params->imgs->entries.size() == 1 && params->out_embd != nullptr);
    const fusion_mtmd_image_f32 & clip = params->imgs->entries[0];
    const auto &  buf      = clip.get_ro_buf();
    const int64_t n_frames = clip.nx();
    const int64_t n_mel    = clip.ny();
    const int64_t n_embd   = ctx->model.n_mmproj_embd();
    QUANT_TENSOR_ASSERT((int64_t) buf.size() == n_frames * n_mel);

    auto & out = *params->out_embd;
    QUANT_TENSOR_ASSERT(out.size() == (size_t) n_embd * ctx->model.n_output_tokens(&clip));

    // without a stream, a zero state encodes the clip from its start
    std::unique_ptr<fusion_mtmd_subctx_enc_state> own;
    fusion_mtmd_subctx_enc_state * st = params->enc_state;
    if (st == nullptr) {
        own.reset(ctx->enc_state_init(0));
        if (!own) {
            return false;
        }
        st = own.get();
    }

    size_t n_out = 0;
    for (int64_t off = 0; off < n_frames; off += max_frames) {
        const int64_t n_cur = std::min<int64_t>(max_frames, n_frames - off);

        std::vector<float> data((size_t) n_cur * n_mel);
        for (int64_t r = 0; r < n_mel; r++) {
            std::copy_n(buf.data() + r * n_frames + off, n_cur, data.data() + r * n_cur);
        }
        fusion_mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.emplace_back();
        batch.entries[0].set_size({(int) n_cur, (int) n_mel}, false, true);
        batch.entries[0].cpy_buf(data);

        std::vector<float> embd((size_t) n_embd * ctx->model.n_output_tokens(&batch.entries[0]));
        fusion_mtmd_subctx_encode_params pp = *params;
        pp.imgs      = &batch;
        pp.out_embd  = &embd;
        pp.enc_state = st;
        if (!ctx->encode(&pp)) {
            return false;
        }
        QUANT_TENSOR_ASSERT(n_out + embd.size() <= out.size());
        std::copy(embd.begin(), embd.end(), out.begin() + n_out);
        n_out += embd.size();
    }
    QUANT_TENSOR_ASSERT(n_out == out.size());
    return true;
}
