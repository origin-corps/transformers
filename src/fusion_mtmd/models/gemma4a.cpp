/*
 * Ported from tools/mtmd/models/gemma4a.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
/**
 * Gemma 4 Audio Conformer Encoder (fusion_mtmd_graph_gemma4a)
 *
 * Architecture: Conformer with dual half-step FFN, full self-attention
 * with sinusoidal RPE, depthwise light conv, and output projection.
 */

#include "fusion_mtmd_models.h"
#include <cmath>
#include <map>

// state of the streaming encoder, a zero state is a cold start
std::vector<c2w_state_slot> list_gemma4a_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model) {
    std::vector<c2w_state_slot> slots;

    const int64_t n_mel = hparams.n_mel_bins;
    const int64_t n_ch  = model.sscp_conv_w[0]->ne[3];

    slots.push_back({"pos", 1, 1});
    slots.push_back({"sscp_0", n_mel, 1});
    slots.push_back({"sscp_1", (n_mel - 1) / 2 + 1, n_ch});
    for (size_t il = 0; il < model.layers.size(); il++) {
        const auto & layer = model.layers[il];
        if (layer.q_w && layer.k_w && layer.v_w && layer.o_w) {
            slots.push_back({"k_" + std::to_string(il), layer.k_w->ne[1], fusion_mtmd_graph_gemma4a::max_past});
            slots.push_back({"v_" + std::to_string(il), layer.v_w->ne[1], fusion_mtmd_graph_gemma4a::max_past});
        }
        if (layer.norm_conv_w && layer.conv_pw1_w && layer.conv_dw_w && layer.conv_pw2_w) {
            slots.push_back({"conv_" + std::to_string(il), layer.conv_dw_w->ne[0] - 1, layer.conv_dw_w->ne[1]});
        }
    }

    return slots;
}

quant_tensor_cgraph * fusion_mtmd_graph_gemma4a::build() {
    const float res_weight = 0.5f;
    const float norm_eps   = 1e-6f;

    std::map<std::string, quant_tensor_tensor *> state_in;
    std::vector<std::pair<std::string, quant_tensor_tensor *>> state_out;
    for (const auto & slot : list_gemma4a_state_slots(hparams, model)) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, slot.ne0, slot.ne1);
        quant_tensor_set_name(t, ("state_in_" + slot.name).c_str());
        quant_tensor_set_input(t);
        state_in[slot.name] = t;
    }

    // 1. Input
    quant_tensor_tensor * inp = build_inp_raw(1);
    auto * cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp));

    // 2. Subsampling Conv2D (padding=1, matching PyTorch)
    // in time, the left pad comes from the state
    {
        for (int i = 0; i < 2; i++) {
            const std::string name = "sscp_" + std::to_string(i);
            quant_tensor_tensor * left = quant_tensor_reshape_3d(ctx0, state_in.at(name), cur->ne[0], 1, cur->ne[2]);
            cur = quant_tensor_concat(ctx0, left, cur, 1);
            quant_tensor_tensor * last = quant_tensor_view_3d(ctx0, cur, cur->ne[0], 1, cur->ne[2], cur->nb[1], cur->nb[2], (cur->ne[1] - 1) * cur->nb[1]);
            state_out.push_back({name, quant_tensor_reshape_2d(ctx0, quant_tensor_cont(ctx0, last), cur->ne[0], cur->ne[2])});
            cur = quant_tensor_pad_ext(ctx0, cur, 0, 0, 0, 1, 0, 0, 0, 0);
            cur = quant_tensor_conv_2d(ctx0, model.sscp_conv_w[i], cur, 2, 2, 1, 0, 1, 1);
            if (model.sscp_conv_b[i]) {
                cur = quant_tensor_add(ctx0, cur, model.sscp_conv_b[i]);
            }
            // nn.LayerNorm(channels): permute ch to ne[0], normalize, permute back
            if (model.sscp_norm_w[i]) {
                cur = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, cur, 1, 2, 0, 3));
                cur = quant_tensor_norm(ctx0, cur, norm_eps);
                cur = quant_tensor_mul(ctx0, cur, model.sscp_norm_w[i]);
                cur = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, cur, 2, 0, 1, 3));
            }
            cur = quant_tensor_relu(ctx0, cur);
        }
        // Flatten [freq, time, ch, 1] -> [ch*freq, time]
        cur = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, cur, 1, 2, 0, 3));
        cur = quant_tensor_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
        if (model.sscp_inp_proj_w) {
            cur = build_mm(model.sscp_inp_proj_w, cur);
            if (model.sscp_inp_proj_b) {
                cur = quant_tensor_add(ctx0, cur, model.sscp_inp_proj_b);
            }
        }
    }

    const int64_t n_pos = cur->ne[1];
    state_out.push_back({"pos", quant_tensor_scale_bias(ctx0, state_in.at("pos"), 1.0f, (float) n_pos)});

    // Chunked local attention parameters
    const int64_t C  = chunk_size;
    const int64_t P  = max_past;
    const int64_t S  = C + P;                           // context_size = 24
    const int64_t R  = P + 1;                           // RPE positions = 13
    const int64_t B  = (n_pos + C - 1) / C;            // num_blocks
    const int64_t Np = B * C;                           // padded sequence length
    const int64_t pad_seq = Np - n_pos;

    // Input tensors: blocked RPE and blocked attention mask
    quant_tensor_tensor * pos_emb = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, n_head * d_head, R);
    quant_tensor_set_name(pos_emb, "pos_emb");
    quant_tensor_set_input(pos_emb);

    quant_tensor_tensor * kq_mask = quant_tensor_new_tensor_3d(ctx0, QUANT_TENSOR_TYPE_F32, S, C, B);
    quant_tensor_set_name(kq_mask, "kq_mask");
    quant_tensor_set_input(kq_mask);

    // 3. Conformer Blocks
    for (int il = 0; il < hparams.n_layer; il++) {
        const auto & layer = model.layers[il];
        auto * residual = cur;

        // FFN 1 (half-step)
        if (layer.ff_norm_w && layer.ff_up_w && layer.ff_down_w) {
            cur = build_norm(cur, layer.ff_norm_w, nullptr, NORM_TYPE_RMS, norm_eps, il);
            cur = build_ffn(cur,
                layer.ff_up_w, nullptr, nullptr, nullptr,
                layer.ff_down_w, nullptr, FFN_SILU, il);
            if (layer.ff_post_norm_w) {
                cur = build_norm(cur, layer.ff_post_norm_w, nullptr, NORM_TYPE_RMS, norm_eps, il);
            }
            residual = quant_tensor_add(ctx0, residual, quant_tensor_scale(ctx0, cur, res_weight));
        }

        // Chunked local self-attention with RPE
        if (layer.q_w && layer.k_w && layer.v_w && layer.o_w) {
            const float q_scale = (1.0f / sqrtf((float)d_head)) / logf(2.0f);
            const float k_scale = logf(1.0f + expf(1.0f)) / logf(2.0f);
            const float softcap = 50.0f;

            quant_tensor_tensor * attn_norm_w = layer.attn_pre_norm_w ? layer.attn_pre_norm_w : layer.ln_1_w;
            cur = attn_norm_w
                ? build_norm(residual, attn_norm_w, nullptr, NORM_TYPE_RMS, norm_eps, il)
                : residual;

            quant_tensor_tensor * Qcur = build_mm(layer.q_w, cur);
            quant_tensor_tensor * Kcur = build_mm(layer.k_w, cur);
            quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);

            // [n_embd, n_pos] -> [D, H, N]
            Qcur = quant_tensor_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
            Kcur = quant_tensor_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
            Vcur = quant_tensor_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);

            // Q/K scaling
            Qcur = quant_tensor_scale(ctx0, Qcur, q_scale);
            if (layer.per_dim_scale_w) {
                Qcur = quant_tensor_mul(ctx0, Qcur, quant_tensor_reshape_3d(ctx0, layer.per_dim_scale_w, d_head, 1, 1));
            }
            Kcur = quant_tensor_scale(ctx0, Kcur, k_scale);
            if (layer.per_dim_k_scale_w) {
                Kcur = quant_tensor_mul(ctx0, Kcur, quant_tensor_reshape_3d(ctx0, layer.per_dim_k_scale_w, d_head, 1, 1));
            }

            // Q blocking: [D, H, N] -> pad to Np -> reshape [D, H, C, B]
            // quant_tensor permute: ne[ax_i] = src->ne[i], so (0,3,1,2) sends H->3, C->1, B->2
            Qcur = quant_tensor_pad(ctx0, Qcur, 0, 0, pad_seq, 0);          // [D, H, Np]
            Qcur = quant_tensor_reshape_4d(ctx0, Qcur, d_head, n_head, C, B); // [D, H, C, B]
            Qcur = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, Qcur, 0, 3, 1, 2)); // [D, C, B, H]

            // K/V block context extraction via overlapping view:
            // put the P cached positions in front, right pad to S*B, then view with stride C in the block dimension
            auto extract_blocks = [&](quant_tensor_tensor * t, const std::string & name) -> quant_tensor_tensor * {
                t = quant_tensor_concat(ctx0, quant_tensor_reshape_3d(ctx0, state_in.at(name), d_head, n_head, P), t, 2);
                quant_tensor_tensor * tail = quant_tensor_view_3d(ctx0, t, d_head, n_head, P, t->nb[1], t->nb[2], n_pos * t->nb[2]);
                state_out.push_back({name, quant_tensor_reshape_2d(ctx0, quant_tensor_cont(ctx0, tail), d_head * n_head, P)});
                t = quant_tensor_pad_ext(ctx0, t, 0, 0, 0, 0, 0, S * B - P - n_pos, 0, 0); // [D, H, S*B]
                // Overlapping view: stride for B dim is C positions, not S
                // ne = [D, H, S, B], data_size = D*H*S*B*sizeof = source_nbytes (exact fit)
                // nb1=D*sizeof, nb2=D*H*sizeof, nb3=C*D*H*sizeof (overlap: C < S)
                t = quant_tensor_view_4d(ctx0, t, d_head, n_head, S, B,
                    t->nb[1], t->nb[2], C * t->nb[2], 0);
                t = quant_tensor_cont(ctx0, t);                       // materialize overlapping windows
                return t;
            };

            quant_tensor_tensor * Kblk = extract_blocks(Kcur, "k_" + std::to_string(il));
            // [D, H, S, B] -> [D, S, B, H] via permute(0,3,1,2)
            Kblk = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, Kblk, 0, 3, 1, 2));

            quant_tensor_tensor * Vblk = extract_blocks(Vcur, "v_" + std::to_string(il));
            // [D, H, S, B] -> [S, D, B, H] via permute(1,3,0,2)
            Vblk = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, Vblk, 1, 3, 0, 2));

            // Content attention: Q @ K^T
            // Kblk=[D,S,B,H], Qcur=[D,C,B,H] -> mul_mat contracts on D -> [S,C,B,H]
            quant_tensor_tensor * matrix_ac = quant_tensor_mul_mat(ctx0, Kblk, Qcur);

            // Relative position attention
            if (layer.attn_k_rel_w) {
                // RPE: [n_embd, R] -> project -> [D, H, R] -> [D, R, H]
                auto * p = quant_tensor_mul_mat(ctx0, layer.attn_k_rel_w, pos_emb);
                p = quant_tensor_reshape_3d(ctx0, p, d_head, n_head, R);
                p = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, p, 0, 2, 1, 3)); // [D, R, H]

                // Q_flat @ RPE^T: [D, C*B, H] @ [D, R, H] -> [R, C*B, H]
                auto * Q_flat = quant_tensor_reshape_3d(ctx0, Qcur, d_head, C * B, n_head);
                auto * matrix_bd = quant_tensor_mul_mat(ctx0, p, Q_flat);       // [R, C*B, H]
                matrix_bd = quant_tensor_reshape_4d(ctx0, matrix_bd, R, C, B, n_head); // [R, C, B, H]

                // Blocked relative shift (appendix B of Transformer-XL)
                {
                    matrix_bd = quant_tensor_pad(ctx0, matrix_bd, S + 1 - R, 0, 0, 0); // [S+1, C, B, H]
                    matrix_bd = quant_tensor_reshape_3d(ctx0, matrix_bd, (S + 1) * C, B, n_head);
                    matrix_bd = quant_tensor_view_3d(ctx0, matrix_bd,
                        C * S, B, n_head,
                        matrix_bd->nb[1], matrix_bd->nb[2], 0);
                    matrix_bd = quant_tensor_cont(ctx0, matrix_bd);              // [C*S, B, H]
                    matrix_bd = quant_tensor_reshape_4d(ctx0, matrix_bd, S, C, B, n_head); // [S, C, B, H]
                }

                matrix_ac = quant_tensor_add(ctx0, matrix_ac, matrix_bd);
            }

            auto * scores = matrix_ac; // [S, C, B, H]

            // Softcap
            scores = quant_tensor_scale(ctx0, scores, 1.0f / softcap);
            scores = quant_tensor_tanh(ctx0, scores);
            scores = quant_tensor_scale(ctx0, scores, softcap);

            // Blocked attention mask: [S, C, B] broadcasts over H
            scores = quant_tensor_add(ctx0, scores, kq_mask);

            quant_tensor_tensor * attn = quant_tensor_soft_max(ctx0, scores);

            // attn @ V: [S,C,B,H] @ [S,D,B,H] -> [D,C,B,H]
            quant_tensor_tensor * x = quant_tensor_mul_mat(ctx0, Vblk, attn);

            // [D,C,B,H] -> [D,H,C,B] via permute(0,2,3,1) -> flatten -> trim
            x = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, x, 0, 2, 3, 1));
            x = quant_tensor_cont_2d(ctx0, x, d_head * n_head, C * B);
            if (pad_seq > 0) {
                x = quant_tensor_view_2d(ctx0, x, d_head * n_head, n_pos, x->nb[1], 0);
                x = quant_tensor_cont(ctx0, x);
            }

            x = build_mm(layer.o_w, x);
            if (layer.o_b) { x = quant_tensor_add(ctx0, x, layer.o_b); }

            if (layer.attn_post_norm_w) {
                x = build_norm(x, layer.attn_post_norm_w, nullptr, NORM_TYPE_RMS, norm_eps, il);
            }
            residual = quant_tensor_add(ctx0, residual, x);
        }

        // Convolution Module
        if (layer.norm_conv_w && layer.conv_pw1_w && layer.conv_dw_w && layer.conv_pw2_w) {
            cur = build_norm(residual, layer.norm_conv_w, nullptr, NORM_TYPE_RMS, norm_eps, il);
            auto * x = build_mm(layer.conv_pw1_w, cur);

            // GLU
            {
                int64_t d = x->ne[0] / 2;
                quant_tensor_tensor * gate = quant_tensor_sigmoid(ctx0,
                    quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, x, d, x->ne[1], x->nb[1], d * x->nb[0])));
                x = quant_tensor_mul(ctx0,
                    quant_tensor_view_2d(ctx0, x, d, x->ne[1], x->nb[1], 0), gate);
                x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));
            }

            // Causal depthwise Conv1D via quant_tensor_ssm_conv, the left context comes from the state
            {
                const int64_t d_conv = layer.conv_dw_w->ne[0] - 1;
                const std::string name = "conv_" + std::to_string(il);
                x = quant_tensor_concat(ctx0, state_in.at(name), x, 0);
                state_out.push_back({name, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, x, d_conv, x->ne[1], x->nb[1], n_pos * x->nb[0]))});
            }
            x = quant_tensor_ssm_conv(ctx0, x, layer.conv_dw_w);
            if (layer.conv_dw_b) {
                x = quant_tensor_add(ctx0, x, layer.conv_dw_b);
            }

            if (layer.conv_norm_w) {
                x = quant_tensor_rms_norm(ctx0, x, norm_eps);
                x = quant_tensor_mul(ctx0, x, layer.conv_norm_w);
            }
            x = quant_tensor_silu(ctx0, x);
            x = build_mm(layer.conv_pw2_w, x);
            residual = quant_tensor_add(ctx0, residual, x);
        }

        // FFN 2 (half-step)
        if (layer.ff_norm_1_w && layer.ff_up_1_w && layer.ff_down_1_w) {
            cur = build_norm(residual, layer.ff_norm_1_w, nullptr, NORM_TYPE_RMS, norm_eps, il);
            cur = build_ffn(cur,
                layer.ff_up_1_w, nullptr, nullptr, nullptr,
                layer.ff_down_1_w, nullptr, FFN_SILU, il);
            if (layer.ff_post_norm_1_w) {
                cur = build_norm(cur, layer.ff_post_norm_1_w, nullptr, NORM_TYPE_RMS, norm_eps, il);
            }
            residual = quant_tensor_add(ctx0, residual, quant_tensor_scale(ctx0, cur, res_weight));
        }

        // Layer output norm
        cur = layer.ln_2_w
            ? build_norm(residual, layer.ln_2_w, nullptr, NORM_TYPE_RMS, norm_eps, il)
            : residual;

    }

    // 4. Output Projection
    if (model.audio_out_proj_w) {
        cur = build_mm(model.audio_out_proj_w, cur);
        if (model.audio_out_proj_b) {
            cur = quant_tensor_add(ctx0, cur, model.audio_out_proj_b);
        }
    }

    // 5. Audio Multimodal Embedder
    cur = quant_tensor_rms_norm(ctx0, cur, norm_eps);
    if (model.mm_soft_emb_norm_w) {
        cur = quant_tensor_mul(ctx0, cur, model.mm_soft_emb_norm_w);
    }
    if (model.mm_input_proj_w) {
        cur = build_mm(model.mm_input_proj_w, cur);
    }

    // the embeddings must stay the last node
    for (const auto & s : state_out) {
        quant_tensor_set_name(s.second, ("state_out_" + s.first).c_str());
        quant_tensor_set_output(s.second);
        quant_tensor_build_forward_expand(gf, s.second);
    }

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}

quant_tensor_tensor * fusion_mtmd_graph_gemma4a::build_mm(quant_tensor_tensor * w, quant_tensor_tensor * x) const {
    auto it = model.clamp_info_map.find(w->name);
    if (it == model.clamp_info_map.end()) {
        return quant_tensor_mul_mat(ctx0, w, x);
    }
    const auto & ci = it->second;
    quant_tensor_tensor * clamped = quant_tensor_clamp(ctx0, x, ci.inp_min, ci.inp_max);
    quant_tensor_tensor * out = quant_tensor_mul_mat(ctx0, w, clamped);
    return quant_tensor_clamp(ctx0, out, ci.out_min, ci.out_max);
}
