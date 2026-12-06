/*
 * Ported from tools/mtmd/models/zonos3-gen.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// GEN_CODE: hidden state -> logits of the 10 codebooks (out_feats), or codes -> backbone row (graph output)
quant_tensor_cgraph * fusion_mtmd_graph_zonos3_gen::build_gen_code() {
    quant_tensor_tensor * embd_w = model.gen_code_out_embd_w; // [n_embd, n_vocab * n_codebooks]
    const int64_t n_vocab = embd_w->ne[1] / n_codebooks;

    if (!all_known) {
        quant_tensor_tensor * h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_F32, n_mmproj_embd);
        quant_tensor_set_name(h, "inp_raw");
        quant_tensor_set_input(h);

        quant_tensor_tensor * logits = quant_tensor_mul_mat(ctx0, model.gen_code_head_w, h);
        logits = quant_tensor_scale(ctx0, quant_tensor_tanh(ctx0, quant_tensor_scale(ctx0, logits, 1.0f / softcap)), softcap);
        logits = quant_tensor_reshape_2d(ctx0, logits, n_vocab, n_codebooks);
        quant_tensor_set_name(logits, "out_feats");
        quant_tensor_set_output(logits);
        quant_tensor_build_forward_expand(gf, logits);
    }

    quant_tensor_tensor * inp_codes = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_codebooks);
    quant_tensor_set_name(inp_codes, "inp_codes");
    quant_tensor_set_input(inp_codes);

    quant_tensor_tensor * embd = quant_tensor_get_rows(ctx0, embd_w, inp_codes); // [n_embd, n_codebooks]
    embd = quant_tensor_sum_rows(ctx0, quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, embd)));
    embd = quant_tensor_reshape_2d(ctx0, embd, n_mmproj_embd, 1);
    cb(embd, "gen_embd", -1);
    quant_tensor_build_forward_expand(gf, embd);

    return gf;
}

std::vector<c2w_state_slot> list_zonos3_gen_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model) {
    QUANT_TENSOR_UNUSED(hparams);
    const auto & z = model.zonos3;
    std::vector<c2w_state_slot> slots;
    slots.push_back({"pos", 1, 1});
    for (size_t i = 0; i < z.sem.size(); i++) {
        slots.push_back({"sem_conv_" + std::to_string(i), z.sem[i].dw_w->ne[0] - 1, z.sem[i].dw_w->ne[1]});
    }
    for (size_t s = 0; s < z.stages.size(); s++) {
        const int64_t d = z.stages[s].layers.empty() ? 0 : z.stages[s].layers[0].wo_w->ne[1];
        for (size_t il = 0; il < z.stages[s].layers.size(); il++) {
            const std::string sfx = std::to_string(s) + "_" + std::to_string(il);
            slots.push_back({"tfm_k_" + sfx, d, fusion_mtmd_graph_zonos3_gen::stage_ctx[s] - 1});
            slots.push_back({"tfm_v_" + sfx, d, fusion_mtmd_graph_zonos3_gen::stage_ctx[s] - 1});
        }
    }
    for (size_t i = 0; i < z.head.size(); i++) {
        slots.push_back({"head_conv_" + std::to_string(i), z.head[i].dw_w->ne[0] - 1, z.head[i].dw_w->ne[1]});
    }
    return slots;
}

static quant_tensor_tensor * zonos3_layer_norm(quant_tensor_context * ctx, quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, float eps) {
    return quant_tensor_add(ctx, quant_tensor_mul(ctx, quant_tensor_norm(ctx, x, eps), w), b);
}

// causal ConvNeXt block, the conv history is kept in the state
quant_tensor_tensor * fusion_mtmd_graph_zonos3_gen::convnext(quant_tensor_tensor * x, const fusion_mtmd_zonos3_wav::convnext & b, const std::string & state_name) {
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t K = b.dw_w->ne[0];

    quant_tensor_tensor * hist = state_in.at(state_name); // [K - 1, C]
    quant_tensor_tensor * xt   = quant_tensor_concat(ctx0, hist, quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x)), 0); // [K - 1 + T, C]
    state_out.push_back({state_name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, xt, K - 1, C, xt->nb[1], (size_t) T * xt->nb[0]))});

    quant_tensor_tensor * h = quant_tensor_ssm_conv(ctx0, quant_tensor_reshape_3d(ctx0, xt, K - 1 + T, C, 1), b.dw_w); // [C, T, 1]
    h = quant_tensor_add(ctx0, quant_tensor_reshape_2d(ctx0, h, C, T), b.dw_b);
    h = zonos3_layer_norm(ctx0, h, b.norm_w, b.norm_b, convnext_eps);
    h = quant_tensor_gelu_erf(ctx0, quant_tensor_add(ctx0, quant_tensor_mul_mat(ctx0, b.pw1_w, h), b.pw1_b));
    h = quant_tensor_add(ctx0, quant_tensor_mul_mat(ctx0, b.pw2_w, h), b.pw2_b);
    return quant_tensor_add(ctx0, x, h);
}

// windowed causal MOSS layer, adapted from qwen3tts code2wav tfm_layer_forward()
quant_tensor_tensor * fusion_mtmd_graph_zonos3_gen::moss_layer(quant_tensor_tensor * x, const fusion_mtmd_zonos3_wav::layer & l, int s, int il, quant_tensor_tensor * base) {
    const int64_t d      = x->ne[0];
    const int64_t N      = x->ne[1];
    const int64_t n_head = d / head_dim;
    const int64_t W      = stage_ctx[s];
    const int64_t prefix = W - 1;
    const int64_t n_kv   = prefix + N;
    const std::string sfx = std::to_string(s) + "_" + std::to_string(il);

    quant_tensor_tensor * h   = zonos3_layer_norm(ctx0, x, l.norm1_w, l.norm1_b, ln_eps);
    quant_tensor_tensor * qkv = quant_tensor_mul_mat(ctx0, l.qkv_w, h); // [3d, N]
    auto section = [&](int i) {
        return quant_tensor_cont(ctx0, quant_tensor_view_3d(ctx0, qkv, head_dim, n_head, N, quant_tensor_row_size(qkv->type, head_dim), qkv->nb[1],
                                            quant_tensor_row_size(qkv->type, i * d)));
    };

    quant_tensor_tensor * pos = quant_tensor_cast(ctx0, quant_tensor_add(ctx0, quant_tensor_arange(ctx0, 0.0f, (float) N, 1.0f), base), QUANT_TENSOR_TYPE_I32);
    quant_tensor_tensor * q = quant_tensor_rope_ext(ctx0, section(0), pos, nullptr, head_dim, QUANT_TENSOR_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    quant_tensor_tensor * k = quant_tensor_rope_ext(ctx0, section(1), pos, nullptr, head_dim, QUANT_TENSOR_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    quant_tensor_tensor * v = section(2);

    quant_tensor_tensor * k_full = quant_tensor_concat(ctx0, state_in.at("tfm_k_" + sfx), quant_tensor_reshape_2d(ctx0, k, d, N), 1); // [d, n_kv]
    quant_tensor_tensor * v_full = quant_tensor_concat(ctx0, state_in.at("tfm_v_" + sfx), quant_tensor_reshape_2d(ctx0, v, d, N), 1);
    state_out.push_back({"tfm_k_" + sfx, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, k_full, d, prefix, k_full->nb[1], (size_t) N * k_full->nb[1]))});
    state_out.push_back({"tfm_v_" + sfx, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, v_full, d, prefix, v_full->nb[1], (size_t) N * v_full->nb[1]))});

    // key j is visible to query i iff 0 <= (prefix + i) - j < W and j >= prefix - base (cold start)
    quant_tensor_tensor * pos_k = quant_tensor_reshape_2d(ctx0, quant_tensor_arange(ctx0, 0.0f, (float) n_kv, 1.0f), n_kv, 1);
    quant_tensor_tensor * pos_q = quant_tensor_reshape_2d(ctx0, quant_tensor_arange(ctx0, (float) prefix, (float) (prefix + N), 1.0f), 1, N);
    quant_tensor_tensor * diff  = quant_tensor_sub(ctx0, quant_tensor_repeat_4d(ctx0, pos_q, n_kv, N, 1, 1), pos_k); // [n_kv, N]
    quant_tensor_tensor * keep  = quant_tensor_mul(ctx0, quant_tensor_step(ctx0, quant_tensor_scale_bias(ctx0, diff, 1.0f, 0.5f)),
                                         quant_tensor_step(ctx0, quant_tensor_scale_bias(ctx0, diff, -1.0f, (float) W - 0.5f)));
    keep = quant_tensor_mul(ctx0, keep, quant_tensor_step(ctx0, quant_tensor_scale_bias(ctx0, quant_tensor_add(ctx0, pos_k, base), 1.0f, 0.5f - (float) prefix)));
    quant_tensor_tensor * mask = quant_tensor_reshape_4d(ctx0, quant_tensor_log(ctx0, keep), n_kv, N, 1, 1); // 0 = keep, -inf = masked
    if (flash_attn_type == FUSION_MTMD_FLASH_ATTN_TYPE_ENABLED) {
        mask = quant_tensor_cast(ctx0, mask, QUANT_TENSOR_TYPE_F16);
    }

    quant_tensor_tensor * attn = build_attn(l.wo_w, nullptr,
                                    quant_tensor_reshape_4d(ctx0, q, head_dim, n_head, N, 1),
                                    quant_tensor_reshape_4d(ctx0, k_full, head_dim, n_head, n_kv, 1),
                                    quant_tensor_reshape_4d(ctx0, v_full, head_dim, n_head, n_kv, 1),
                                    mask, 1.0f / sqrtf((float) head_dim), il);
    x = quant_tensor_add(ctx0, x, quant_tensor_mul(ctx0, attn, l.attn_scale));

    h = zonos3_layer_norm(ctx0, x, l.norm2_w, l.norm2_b, ln_eps);
    h = quant_tensor_mul_mat(ctx0, l.ffn2_w, quant_tensor_gelu_erf(ctx0, quant_tensor_mul_mat(ctx0, l.ffn1_w, h)));
    return quant_tensor_add(ctx0, x, quant_tensor_mul(ctx0, h, l.ffn_scale));
}

quant_tensor_cgraph * fusion_mtmd_graph_zonos3_gen::build_gen_wav() {
    const auto & z = model.zonos3;
    const int64_t T = n_frames;

    for (const auto & slot : list_zonos3_gen_state_slots(hparams, model)) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, slot.ne0, slot.ne1);
        quant_tensor_set_name(t, ("state_in_" + slot.name).c_str());
        quant_tensor_set_input(t);
        state_in[slot.name] = t;
    }

    // codebook-major, residual codes are rows of the merged table
    quant_tensor_tensor * inp_codes = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, T * n_codebooks);
    quant_tensor_set_name(inp_codes, "inp_codes");
    quant_tensor_set_input(inp_codes);
    auto codes_of = [&](int c) {
        return quant_tensor_view_1d(ctx0, inp_codes, T, (size_t) c * T * quant_tensor_element_size(inp_codes));
    };

    // 1 for a known residual code, 0 for a missing one (early decode of a frame), codebook-major
    quant_tensor_tensor * inp_keep = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_F32, T * (n_codebooks - 1));
    quant_tensor_set_name(inp_keep, "inp_keep");
    quant_tensor_set_input(inp_keep);

    quant_tensor_tensor * x = quant_tensor_add(ctx0, quant_tensor_get_rows(ctx0, z.sem_table, codes_of(0)), z.sem_bias); // [semantic_dim, T]
    for (size_t i = 0; i < z.sem.size(); i++) {
        x = convnext(x, z.sem[i], "sem_conv_" + std::to_string(i));
    }
    x = quant_tensor_add(ctx0, quant_tensor_mul_mat(ctx0, z.sem_out_w, x), z.sem_out_b); // [latent, T]
    for (int c = 1; c < n_codebooks; c++) {
        quant_tensor_tensor * bias = quant_tensor_view_1d(ctx0, z.res_bias, z.res_bias->ne[0], (size_t) (c - 1) * z.res_bias->nb[1]);
        quant_tensor_tensor * keep = quant_tensor_view_2d(ctx0, inp_keep, 1, T, quant_tensor_element_size(inp_keep), (size_t) (c - 1) * T * quant_tensor_element_size(inp_keep));
        x = quant_tensor_add(ctx0, x, quant_tensor_mul(ctx0, quant_tensor_add(ctx0, quant_tensor_get_rows(ctx0, z.res_table, codes_of(c)), bias), keep));
    }
    cb(x, "zac_latent", -1);

    quant_tensor_tensor * frames = quant_tensor_reshape_1d(ctx0, state_in.at("pos"), 1);
    int cpf = 1; // positions per frame
    for (int s = 0; s < n_stages; s++) {
        const auto & st = z.stages[s];
        x = quant_tensor_mul_mat(ctx0, st.in_w, x);
        quant_tensor_tensor * base = quant_tensor_scale(ctx0, frames, (float) cpf);
        for (size_t il = 0; il < st.layers.size(); il++) {
            x = moss_layer(x, st.layers[il], s, (int) il, base);
        }
        if (st.out_w) {
            x = quant_tensor_mul_mat(ctx0, st.out_w, x);
        }
        if (s + 1 < n_stages) {
            // patch up x2: out[ch, 2t + j] = in[2ch + j, t]
            const int64_t C = x->ne[0], N = x->ne[1];
            x = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, quant_tensor_reshape_3d(ctx0, x, 2, C / 2, N), 1, 0, 2, 3));
            x = quant_tensor_reshape_2d(ctx0, x, C / 2, 2 * N);
            cpf *= 2;
        }
        cb(x, "zac_stage_out", s);
    }
    state_out.push_back({"pos", quant_tensor_scale_bias(ctx0, state_in.at("pos"), 1.0f, (float) T)});

    for (size_t i = 0; i < z.head.size(); i++) {
        x = convnext(x, z.head[i], "head_conv_" + std::to_string(i));
    }
    x = zonos3_layer_norm(ctx0, x, z.head_norm_w, z.head_norm_b, convnext_eps);
    quant_tensor_tensor * spec = quant_tensor_add(ctx0, quant_tensor_mul_mat(ctx0, z.head_out_w, x), z.head_out_b); // [n_fft0 + 2 + n_fft1 + 2, 16T]
    quant_tensor_set_name(spec, "out_feats");
    quant_tensor_set_output(spec);
    quant_tensor_build_forward_expand(gf, spec);

    for (auto & slot : state_out) {
        quant_tensor_set_name(slot.second, ("state_out_" + slot.first).c_str());
        quant_tensor_set_output(slot.second);
        quant_tensor_build_forward_expand(gf, slot.second);
    }
    return gf;
}

quant_tensor_cgraph * fusion_mtmd_graph_zonos3_gen::build() {
    return gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV ? build_gen_wav() : build_gen_code();
}
