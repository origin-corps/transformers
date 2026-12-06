/*
 * Ported from tools/mtmd/models/pockettts-seanet.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// SEANet convolution stack of the mimi codec, see pocket_tts/modules/seanet.py
//
// tensors are T-first here: [T, C]
// the convs are causal: left context comes from a state slot, or from padding on a cold start

static int64_t div_ceil(int64_t a, int64_t b) {
    return a / b + (a % b ? 1 : 0);
}

// x: [T, IC], w: [K, IC, OC] -> [T / stride, OC]
// the convs are causal, so the whole K - stride padding goes on the left
quant_tensor_tensor * fusion_mtmd_graph_pockettts_seanet::conv1d(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride, int dilation,
                                                  bool pad_replicate, const std::string & state_name) const {
    const int64_t k_size  = (w->ne[0] - 1) * dilation + 1;
    const int64_t p_total = k_size - stride;

    // trailing padding so the last frame is not dropped, see pad_for_conv1d() in conv.py
    const int64_t n_frames  = div_ceil(x->ne[0] - k_size + p_total, stride);
    const int64_t ideal_len = n_frames * stride + k_size - p_total;
    const int64_t p_extra   = ideal_len - x->ne[0];

    if (!state_name.empty() && p_total > 0) {
        // streaming: the left context is the tail of the previous call
        quant_tensor_tensor * left = state_in.at(state_name); // [p_total, IC]
        x = quant_tensor_concat(ctx0, left, x, 0);
        state_out.push_back({state_name,
            quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, x, p_total, x->ne[1], x->nb[1],
                                         (size_t) (x->ne[0] - p_total) * x->nb[0]))});
    } else if (pad_replicate && p_total > 0) {
        // the resamplers repeat the first frame instead of zero-padding
        quant_tensor_tensor * first = quant_tensor_view_2d(ctx0, x, 1, x->ne[1], x->nb[1], 0);
        quant_tensor_tensor * left  = quant_tensor_repeat_4d(ctx0, first, p_total, x->ne[1], 1, 1);
        x = quant_tensor_concat(ctx0, left, x, 0);
        if (pad_replicate_end && p_extra > 0) {
            quant_tensor_tensor * last  = quant_tensor_view_2d(ctx0, x, 1, x->ne[1], x->nb[1], (size_t) (x->ne[0] - 1) * x->nb[0]);
            quant_tensor_tensor * right = quant_tensor_repeat_4d(ctx0, last, p_extra, x->ne[1], 1, 1);
            x = quant_tensor_concat(ctx0, x, right, 0);
        } else {
            x = quant_tensor_pad_ext(ctx0, x, 0, p_extra, 0, 0, 0, 0, 0, 0);
        }
    } else {
        x = quant_tensor_pad_ext(ctx0, x, p_total, p_extra, 0, 0, 0, 0, 0, 0);
    }

    quant_tensor_tensor * y;
    if (f32_im2col) {
        // quant_tensor_conv_1d() with an F32 im2col, the kernel must be F32
        quant_tensor_tensor * col = quant_tensor_im2col(ctx0, w, x, stride, 0, 0, 0, dilation, 0, false, QUANT_TENSOR_TYPE_F32);
        y = quant_tensor_mul_mat(ctx0, quant_tensor_reshape_2d(ctx0, col, col->ne[0], col->ne[2] * col->ne[1]),
                         quant_tensor_reshape_2d(ctx0, w, w->ne[0] * w->ne[1], w->ne[2]));
    } else {
        y = quant_tensor_conv_1d(ctx0, w, x, stride, 0, dilation);
    }
    y = quant_tensor_reshape_2d(ctx0, y, y->ne[0], y->ne[1]);
    if (b) {
        y = quant_tensor_add(ctx0, y, quant_tensor_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    return y;
}

// x: [T, IC], w: [K, OC/groups, IC] -> [T * stride, OC]
// the K - stride overlap tail belongs to the next call: added to its head when streaming, else dropped
quant_tensor_tensor * fusion_mtmd_graph_pockettts_seanet::conv_transpose1d(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride,
                                                            const std::string & state_name) const {
    const int64_t K         = w->ne[0];
    const int64_t T         = x->ne[0];
    const int64_t p_total   = K - stride;
    const bool    depthwise = w->ne[1] == 1 && w->ne[2] > 1;
    const int64_t OC        = depthwise ? w->ne[2] : w->ne[1];
    const int64_t emit_len  = T * stride;

    // one column per input step, holding the [K, OC] window that col2im scatter-adds at t * stride
    quant_tensor_tensor * col;
    if (depthwise) {
        // one group per channel: a batched matmul over the channels scales the kernel by each step
        quant_tensor_tensor * krn = quant_tensor_reshape_3d(ctx0, w, 1, K, OC);             // [1, K, OC]
        quant_tensor_tensor * xs  = quant_tensor_reshape_3d(ctx0, x, 1, T, OC);             // [1, T, OC]
        col = quant_tensor_mul_mat(ctx0, krn, xs);                                  // [K, T, OC]
        col = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, col, 0, 2, 1, 3));         // [K, OC, T]
        col = quant_tensor_reshape_2d(ctx0, col, K * OC, T);
    } else {
        quant_tensor_tensor * w2 = quant_tensor_reshape_2d(ctx0, w, K * OC, w->ne[2]);
        w2               = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, w2));       // [IC, K * OC]
        quant_tensor_tensor * xt = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));        // [IC, T]
        col = quant_tensor_mul_mat(ctx0, w2, xt);
    }
    quant_tensor_tensor * full = quant_tensor_col2im_1d(ctx0, col, stride, OC, 0);          // [emit_len + p_total, OC]

    quant_tensor_tensor * out;
    if (state_name.empty() || p_total == 0) {
        out = quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, full, emit_len, full->ne[1], full->nb[1], 0));
    } else {
        // overlap-add the tail the previous call held back
        quant_tensor_tensor * prev = state_in.at(state_name); // [p_total, OC]
        quant_tensor_tensor * head = quant_tensor_add(ctx0, quant_tensor_view_2d(ctx0, full, p_total, full->ne[1], full->nb[1], 0), prev);
        if (emit_len > p_total) {
            quant_tensor_tensor * rest = quant_tensor_view_2d(ctx0, full, emit_len - p_total, full->ne[1], full->nb[1],
                                              (size_t) p_total * full->nb[0]);
            out = quant_tensor_concat(ctx0, head, rest, 0);
        } else {
            out = head;
        }
        state_out.push_back({state_name,
            quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, full, p_total, full->ne[1], full->nb[1],
                                         (size_t) emit_len * full->nb[0]))});
    }

    if (b) {
        out = quant_tensor_add(ctx0, out, quant_tensor_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    return out;
}

quant_tensor_tensor * fusion_mtmd_graph_pockettts_seanet::res_unit(quant_tensor_tensor * x, const fusion_mtmd_seanet::stage & stage, int dilation,
                                                    const std::string & state_prefix) const {
    quant_tensor_tensor * h = quant_tensor_elu(ctx0, x);
    h = conv1d(h, stage.res_conv1_w, stage.res_conv1_b, 1, dilation, false, state_prefix);
    h = quant_tensor_elu(ctx0, h);
    // the second conv is pointwise, it needs no left context
    h = conv1d(h, stage.res_conv2_w, stage.res_conv2_b, 1, 1);
    return quant_tensor_add(ctx0, x, h);
}

quant_tensor_tensor * fusion_mtmd_graph_pockettts_seanet::encode(quant_tensor_tensor * x) const {
    const auto & seanet = model.seanet;
    const bool   stream = !state_in.empty();

    quant_tensor_tensor * cur = conv1d(x, seanet.conv_in_w, seanet.conv_in_b, 1, 1, false,
                               stream ? "enc_in" : "");
    cb(cur, "seanet_enc_in", -1);

    for (int i = 0; i < hparams.seanet_n_stage; i++) {
        const auto & stage  = seanet.stages[i];
        const int    stride = hparams.seanet_ratios[i];
        const std::string id = std::to_string(i);

        cur = res_unit(cur, stage, 1, stream ? "enc_res_" + id : "");
        cur = quant_tensor_elu(ctx0, cur);
        cur = conv1d(cur, stage.scale_conv_w, stage.scale_conv_b, stride, 1, false,
                     stream ? "enc_down_" + id : "");
        cb(cur, "seanet_enc_stage", i);
    }

    cur = quant_tensor_elu(ctx0, cur);
    cur = conv1d(cur, seanet.conv_out_w, seanet.conv_out_b, 1, 1, false,
                 stream ? "enc_out" : "");
    cb(cur, "seanet_enc_out", -1);

    return cur;
}

quant_tensor_tensor * fusion_mtmd_graph_pockettts_seanet::decode(quant_tensor_tensor * x) const {
    const auto & seanet = model.seanet;
    const bool   stream = !state_in.empty();

    quant_tensor_tensor * cur = conv1d(x, seanet.conv_in_w, seanet.conv_in_b, 1, 1, false,
                               stream ? "dec_in" : "");
    cb(cur, "seanet_dec_in", -1);

    for (int i = 0; i < hparams.seanet_n_stage; i++) {
        const auto & stage = seanet.stages[i];
        // the decoder mirrors the encoder, so the ratios are walked backwards
        const int    stride = hparams.seanet_ratios[hparams.seanet_n_stage - 1 - i];
        const std::string id = std::to_string(i);

        cur = quant_tensor_elu(ctx0, cur);
        cur = conv_transpose1d(cur, stage.scale_conv_w, stage.scale_conv_b, stride,
                               stream ? "dec_up_" + id : "");
        cur = res_unit(cur, stage, 1, stream ? "dec_res_" + id : "");
        cb(cur, "seanet_dec_stage", i);
    }

    cur = quant_tensor_elu(ctx0, cur);
    cur = conv1d(cur, seanet.conv_out_w, seanet.conv_out_b, 1, 1, false,
                 stream ? "dec_out" : "");
    cb(cur, "seanet_dec_out", -1);

    return cur;
}

// pre-norm blocks with layer scale on both residual paths, see mimi_transformer.py
// causal over a window of mimi_tfm_context frames, streams through the slots pos, tfm_k_<il>, tfm_v_<il>
// x: [dim, n_pos] -> [dim, n_pos]
quant_tensor_tensor * fusion_mtmd_graph_pockettts_seanet::transformer(quant_tensor_tensor * cur, const std::vector<fusion_mtmd_layer> & layers, int n_head, float eps) const {
    const int64_t n_pos  = cur->ne[1];
    const int64_t d_head = cur->ne[0] / n_head;
    const int64_t prefix = hparams.mimi_tfm_context - 1;
    const int64_t n_kv   = prefix + n_pos;
    const float   scale  = 1.0f / sqrtf((float) d_head);

    // positions continue across calls, the counter lives in the state
    quant_tensor_tensor * base    = quant_tensor_reshape_1d(ctx0, state_in.at("pos"), 1);
    quant_tensor_tensor * inp_pos = quant_tensor_cast(ctx0, quant_tensor_add(ctx0, quant_tensor_arange(ctx0, 0.0f, (float) n_pos, 1.0f), base),
                                      QUANT_TENSOR_TYPE_I32);
    state_out.push_back({"pos", quant_tensor_scale_bias(ctx0, state_in.at("pos"), 1.0f, (float) n_pos)});

    // banded causal mask over [cached prefix | this chunk]
    // the last factor masks out cache rows that hold no real frame yet
    quant_tensor_tensor * pos_k = quant_tensor_reshape_2d(ctx0, quant_tensor_arange(ctx0, 0.0f, (float) n_kv, 1.0f), n_kv, 1);
    quant_tensor_tensor * pos_q = quant_tensor_reshape_2d(ctx0, quant_tensor_arange(ctx0, (float) prefix, (float) (prefix + n_pos), 1.0f), 1, n_pos);
    quant_tensor_tensor * diff  = quant_tensor_sub(ctx0, quant_tensor_repeat_4d(ctx0, pos_q, n_kv, n_pos, 1, 1), pos_k);

    quant_tensor_tensor * keep = quant_tensor_mul(ctx0,
        quant_tensor_step(ctx0, quant_tensor_scale_bias(ctx0, diff, 1.0f, 0.5f)),                                     // delta >= 0
        quant_tensor_step(ctx0, quant_tensor_scale_bias(ctx0, diff, -1.0f, (float) hparams.mimi_tfm_context - 0.5f))); // delta < context
    keep = quant_tensor_mul(ctx0, keep,
        quant_tensor_step(ctx0, quant_tensor_scale_bias(ctx0, quant_tensor_add(ctx0, pos_k, base), 1.0f, 0.5f - (float) prefix)));
    quant_tensor_tensor * kq_mask = quant_tensor_reshape_4d(ctx0, quant_tensor_log(ctx0, keep), n_kv, n_pos, 1, 1);
    if (flash_attn_type == FUSION_MTMD_FLASH_ATTN_TYPE_ENABLED) {
        kq_mask = quant_tensor_cast(ctx0, kq_mask, QUANT_TENSOR_TYPE_F16);
    }

    for (size_t il = 0; il < layers.size(); il++) {
        const auto & layer = layers[il];
        quant_tensor_tensor * inp = cur;

        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);

        quant_tensor_tensor * Qcur = build_mm(layer.q_w, cur);
        quant_tensor_tensor * Kcur = build_mm(layer.k_w, cur);
        quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);

        Qcur = quant_tensor_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
        Kcur = quant_tensor_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);

        Qcur = quant_tensor_rope_ext(ctx0, Qcur, inp_pos, nullptr, d_head, QUANT_TENSOR_ROPE_TYPE_NORMAL, 0,
                             hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        Kcur = quant_tensor_rope_ext(ctx0, Kcur, inp_pos, nullptr, d_head, QUANT_TENSOR_ROPE_TYPE_NORMAL, 0,
                             hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // prepend the cached window, then keep this chunk's tail for the next call
        const std::string k_name = "tfm_k_" + std::to_string(il);
        const std::string v_name = "tfm_v_" + std::to_string(il);
        quant_tensor_tensor * k_full = quant_tensor_concat(ctx0, state_in.at(k_name),
                                           quant_tensor_reshape_2d(ctx0, Kcur, d_head * n_head, n_pos), 1);
        quant_tensor_tensor * v_full = quant_tensor_concat(ctx0, state_in.at(v_name), Vcur, 1);
        state_out.push_back({k_name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, k_full, k_full->ne[0], prefix,
                                                                  k_full->nb[1], (size_t) n_pos * k_full->nb[1]))});
        state_out.push_back({v_name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, v_full, v_full->ne[0], prefix,
                                                                  v_full->nb[1], (size_t) n_pos * v_full->nb[1]))});

        quant_tensor_tensor * q_cur = quant_tensor_reshape_4d(ctx0, Qcur,   d_head, n_head, n_pos, 1);
        quant_tensor_tensor * k_cur = quant_tensor_reshape_4d(ctx0, k_full, d_head, n_head, n_kv,  1);
        quant_tensor_tensor * v_cur = quant_tensor_reshape_4d(ctx0, v_full, d_head, n_head, n_kv,  1);

        cur = build_attn(layer.o_w, nullptr, q_cur, k_cur, v_cur, kq_mask, scale, il);
        cur = quant_tensor_mul(ctx0, cur, layer.ls_1_w);
        cur = quant_tensor_add(ctx0, cur, inp);

        inp = cur;
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
        cur = build_ffn(cur, layer.ff_up_w, nullptr, nullptr, nullptr, layer.ff_down_w, nullptr, FFN_GELU, il);
        cur = quant_tensor_mul(ctx0, cur, layer.ls_2_w);
        cur = quant_tensor_add(ctx0, cur, inp);
    }
    return cur;
}

quant_tensor_tensor * fusion_mtmd_graph_pockettts_seanet::mimi_decode(quant_tensor_tensor * x, int n_head, float eps) const {
    // model frame rate -> encoder frame rate, depthwise transposed conv
    quant_tensor_tensor * cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));
    cur = conv_transpose1d(cur, model.gen_upsample_w, nullptr, hparams.mimi_downsample, "up");
    cb(cur, "mimi_upsample", -1);

    cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
    cur = transformer(cur, model.gen_tfm_layers, n_head, eps);
    cb(cur, "mimi_dec_tfm", -1);

    cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
    return decode(cur);
}

void fusion_mtmd_graph_pockettts_seanet::state_inputs(const std::vector<c2w_state_slot> & slots) {
    for (const auto & slot : slots) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, slot.ne0, slot.ne1);
        quant_tensor_set_name(t, ("state_in_" + slot.name).c_str());
        quant_tensor_set_input(t);
        state_in[slot.name] = t;
    }
}

void fusion_mtmd_graph_pockettts_seanet::state_outputs(quant_tensor_cgraph * graph) const {
    for (const auto & s : state_out) {
        quant_tensor_set_name(s.second, ("state_out_" + s.first).c_str());
        quant_tensor_set_output(s.second);
        quant_tensor_build_forward_expand(graph, s.second);
    }
}
