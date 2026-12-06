/*
 * Ported from tools/mtmd/models/granite-speech.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

#include <algorithm>

quant_tensor_cgraph * fusion_mtmd_graph_granite_speech::build() {
    const int n_frames     = img.nx();
    const int context_size = hparams.audio_chunk_size;
    const int ctc_layer    = n_layer / 2;
    const int conv_kernel  = hparams.audio_conv_kernel_size;
    const int conv_pad     = conv_kernel / 2;

    const int num_blocks   = (n_frames + context_size - 1) / context_size;
    const int padded_len   = num_blocks * context_size;
    const int remainder    = n_frames % context_size;

    // Calculate projector input dimension based on feature layers
    const int proj_input_dim = n_embd * (hparams.feature_layers.size() + 1);
    const bool use_feature_concat = !hparams.feature_layers.empty();

    quant_tensor_tensor * attn_dists = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, context_size * context_size);
    quant_tensor_set_name(attn_dists, "attn_dists");
    quant_tensor_set_input(attn_dists);

    quant_tensor_tensor * attn_mask = nullptr;
    if (remainder > 0) {
        attn_mask = quant_tensor_new_tensor_4d(ctx0, QUANT_TENSOR_TYPE_F32,
            context_size, context_size, 1, num_blocks);
        quant_tensor_set_name(attn_mask, "attn_mask");
        quant_tensor_set_input(attn_mask);
    }

    quant_tensor_tensor * inp = build_inp_raw(1);
    auto * cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp));
    cb(cur, "inp_transposed", -1);

    cur = build_mm(model.inp_proj_w, cur);
    cur = quant_tensor_add(ctx0, cur, model.inp_proj_b);
    cb(cur, "inp_linear", -1);

    // Capture layer 0 if requested (after input_linear)
    quant_tensor_tensor * concat_result = nullptr;
    if (use_feature_concat) {
        if (std::find(hparams.feature_layers.begin(), hparams.feature_layers.end(), 0) != hparams.feature_layers.end()) {
            concat_result = cur;
            cb(concat_result, "feature_layer_0", -1);
        }
    }

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];
        auto * residual = cur;

        // ffn1 (half-step)
        {
            auto * ffn1 = build_norm(cur, layer.ff_norm_w, layer.ff_norm_b,
                                     NORM_TYPE_NORMAL, eps, il);
            cb(ffn1, "ffn1_norm", il);

            ffn1 = build_ffn(ffn1,
                layer.ff_up_w, layer.ff_up_b,
                nullptr, nullptr,
                layer.ff_down_w, layer.ff_down_b,
                FFN_SILU, il);
            cb(ffn1, "ffn1_out", il);

            residual = quant_tensor_add(ctx0, residual, quant_tensor_scale(ctx0, ffn1, 0.5f));
            cb(residual, "ffn1_residual", il);
        }

        // build_attn not used here: Shaw RPE needs pos_attn = mul_mat(pos_emb, Q)
        // injected between KQ product and softmax, which build_attn doesn't support
        {
            auto * normed = build_norm(residual, layer.ln_1_w, layer.ln_1_b,
                                       NORM_TYPE_NORMAL, eps, il);
            cb(normed, "attn_norm", il);

            if (n_frames < padded_len) {
                normed = quant_tensor_pad(ctx0, normed, 0, padded_len - n_frames, 0, 0);
            }

            quant_tensor_tensor * Q = build_mm(layer.q_w, normed);
            quant_tensor_tensor * K = build_mm(layer.k_w, normed);
            quant_tensor_tensor * V = build_mm(layer.v_w, normed);

            Q = quant_tensor_reshape_4d(ctx0, Q, d_head, n_head, context_size, num_blocks);
            K = quant_tensor_reshape_4d(ctx0, K, d_head, n_head, context_size, num_blocks);
            V = quant_tensor_reshape_4d(ctx0, V, d_head, n_head, context_size, num_blocks);

            quant_tensor_tensor * Q_perm = quant_tensor_permute(ctx0, Q, 0, 2, 1, 3);
            quant_tensor_tensor * K_perm = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, K, 0, 2, 1, 3));

            quant_tensor_tensor * kq = quant_tensor_mul_mat(ctx0, K_perm, Q_perm);

            // Shaw RPE: pos_emb ne[2]=1 broadcasts against Q ne[2]=num_blocks in mul_mat
            quant_tensor_tensor * pos_emb = quant_tensor_get_rows(ctx0, layer.attn_rel_pos_emb, attn_dists);
            pos_emb = quant_tensor_reshape_3d(ctx0, pos_emb, d_head, context_size, context_size);
            pos_emb = quant_tensor_reshape_4d(ctx0, pos_emb, d_head, context_size, 1, context_size);

            quant_tensor_tensor * Q_shaw = quant_tensor_permute(ctx0, Q, 0, 1, 3, 2);
            quant_tensor_tensor * pos_attn = quant_tensor_mul_mat(ctx0, pos_emb, Q_shaw);
            pos_attn = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, pos_attn, 0, 2, 3, 1));

            quant_tensor_tensor * scores = quant_tensor_add(ctx0, kq, pos_attn);
            quant_tensor_tensor * attn_weights = quant_tensor_soft_max_ext(ctx0, scores, attn_mask,
                                                            kq_scale, 0.0f);

            quant_tensor_tensor * V_perm = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, V, 1, 2, 0, 3));
            quant_tensor_tensor * attn_out = quant_tensor_mul_mat(ctx0, V_perm, attn_weights);

            attn_out = quant_tensor_permute(ctx0, attn_out, 0, 2, 1, 3);
            attn_out = quant_tensor_cont_2d(ctx0, attn_out, n_embd, padded_len);

            if (n_frames < padded_len) {
                attn_out = quant_tensor_view_2d(ctx0, attn_out,
                    n_embd, n_frames, attn_out->nb[1], 0);
            }

            cur = build_mm(layer.o_w, attn_out);
            cur = quant_tensor_add(ctx0, cur, layer.o_b);
            cb(cur, "attn_out", il);
        }

        residual = quant_tensor_add(ctx0, residual, cur);

        // conv module
        {
            cur = build_norm(residual, layer.norm_conv_w, layer.norm_conv_b,
                             NORM_TYPE_NORMAL, eps, il);
            cb(cur, "conv_norm", il);

            auto * x = build_mm(layer.conv_pw1_w, cur);
            x = quant_tensor_add(ctx0, x, layer.conv_pw1_b);
            cb(x, "conv_pw1", il);

            // GLU: quant_tensor has no fused op, manual split + sigmoid gate
            {
                int64_t d = x->ne[0] / 2;
                quant_tensor_tensor * gate = quant_tensor_sigmoid(ctx0,
                    quant_tensor_view_2d(ctx0, x, d, x->ne[1], x->nb[1], d * x->nb[0]));
                x = quant_tensor_mul(ctx0,
                    quant_tensor_view_2d(ctx0, x, d, x->ne[1], x->nb[1], 0), gate);
                x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));
            }
            cb(x, "conv_glu", il);

            x = quant_tensor_pad_ext(ctx0, x, conv_pad, conv_pad, 0, 0, 0, 0, 0, 0);
            x = quant_tensor_ssm_conv(ctx0, x, layer.conv_dw_w);
            cb(x, "conv_dw", il);

            // folded batch norm
            x = quant_tensor_add(ctx0, quant_tensor_mul(ctx0, x, layer.conv_norm_w), layer.conv_norm_b);
            x = quant_tensor_silu(ctx0, x);
            cb(x, "conv_bn_silu", il);

            x = build_mm(layer.conv_pw2_w, x);
            x = quant_tensor_add(ctx0, x, layer.conv_pw2_b);
            cb(x, "conv_pw2", il);

            cur = x;
        }

        residual = quant_tensor_add(ctx0, residual, cur);

        // ffn2 (half-step)
        {
            auto * ffn2 = build_norm(residual, layer.ff_norm_1_w, layer.ff_norm_1_b,
                                     NORM_TYPE_NORMAL, eps, il);
            cb(ffn2, "ffn2_norm", il);

            ffn2 = build_ffn(ffn2,
                layer.ff_up_1_w, layer.ff_up_1_b,
                nullptr, nullptr,
                layer.ff_down_1_w, layer.ff_down_1_b,
                FFN_SILU, il);
            cb(ffn2, "ffn2_out", il);

            residual = quant_tensor_add(ctx0, residual, quant_tensor_scale(ctx0, ffn2, 0.5f));
        }

        cur = build_norm(residual, layer.ln_2_w, layer.ln_2_b,
                         NORM_TYPE_NORMAL, eps, il);
        cb(cur, "layer_out", il);

        // Capture intermediate layer (il + 1) if requested
        if (use_feature_concat) {
            if (hparams.is_feature_layer(il + 1)) {
                if (concat_result == nullptr) {
                    concat_result = cur;
                } else {
                    concat_result = quant_tensor_concat(ctx0, concat_result, cur, 0);
                }
                cb(concat_result, fusion_mtmd_format("feature_layer_%d", il + 1).c_str(), il);
            }
        }

        // CTC branch
        if (il + 1 == ctc_layer) {
            auto * mid = build_mm(model.ctc_out_w, cur);
            mid = quant_tensor_add(ctx0, mid, model.ctc_out_b);
            mid = quant_tensor_soft_max(ctx0, mid);
            mid = build_mm(model.ctc_out_mid_w, mid);
            mid = quant_tensor_add(ctx0, mid, model.ctc_out_mid_b);
            cur = quant_tensor_add(ctx0, cur, mid);
            cb(cur, "ctc_branch", il);
        }
    }

    // Append final output to concatenated features if using feature concatenation
    if (use_feature_concat && concat_result != nullptr) {
        concat_result = quant_tensor_concat(ctx0, concat_result, cur, 0);
        cb(concat_result, "concat_final", -1);
        cur = concat_result;
    }

    cb(cur, "encoder_out", -1);

    // QFormer projector
    {
        const int window_size     = hparams.audio_proj_window_size;
        const int num_queries     = window_size / hparams.audio_proj_downsample_rate;
        const int proj_n_head     = hparams.audio_proj_head_count;
        const int proj_d_head     = n_embd / proj_n_head;
        const float proj_kq_scale = 1.0f / sqrtf((float)proj_d_head);
        const float proj_eps      = 1e-12f;
        const int nblocks_proj    = (n_frames + window_size - 1) / window_size;
        const int padded_proj     = nblocks_proj * window_size;

        if (n_frames < padded_proj) {
            cur = quant_tensor_pad(ctx0, cur, 0, padded_proj - n_frames, 0, 0);
        }

        quant_tensor_tensor * enc_windows = quant_tensor_reshape_3d(ctx0, cur, proj_input_dim, window_size, nblocks_proj);

        quant_tensor_tensor * queries = build_norm(model.qf_proj_blocks[0].qf_proj_query,
            model.qf_proj_blocks[0].qf_proj_norm_w, model.qf_proj_blocks[0].qf_proj_norm_b,
            NORM_TYPE_NORMAL, proj_eps, -1);
        {
            quant_tensor_tensor * q_3d    = quant_tensor_reshape_3d(ctx0, queries, n_embd, num_queries, 1);
            quant_tensor_tensor * q_shape = quant_tensor_new_tensor_3d(ctx0, QUANT_TENSOR_TYPE_F32,
                n_embd, num_queries, nblocks_proj);
            queries = quant_tensor_repeat(ctx0, q_3d, q_shape);
        }

        for (int il = 0; il < (int)model.qf_proj_blocks[0].qf_proj_layers.size(); il++) {
            const auto & pl = model.qf_proj_blocks[0].qf_proj_layers[il];

            // self-attention
            {
                quant_tensor_tensor * Q = quant_tensor_add(ctx0, build_mm(pl.q_w, queries), pl.q_b);
                quant_tensor_tensor * K = quant_tensor_add(ctx0, build_mm(pl.k_w, queries), pl.k_b);
                quant_tensor_tensor * V = quant_tensor_add(ctx0, build_mm(pl.v_w, queries), pl.v_b);

                Q = quant_tensor_reshape_4d(ctx0, Q, proj_d_head, proj_n_head, num_queries, nblocks_proj);
                K = quant_tensor_reshape_4d(ctx0, K, proj_d_head, proj_n_head, num_queries, nblocks_proj);
                V = quant_tensor_reshape_4d(ctx0, V, proj_d_head, proj_n_head, num_queries, nblocks_proj);

                quant_tensor_tensor * sa_out = build_attn(pl.o_w, pl.o_b,
                    Q, K, V, nullptr, proj_kq_scale, il);
                sa_out = quant_tensor_reshape_3d(ctx0, sa_out, n_embd, num_queries, nblocks_proj);

                queries = build_norm(quant_tensor_add(ctx0, sa_out, queries),
                    pl.ln_1_w, pl.ln_1_b,
                    NORM_TYPE_NORMAL, proj_eps, il);
            }

            // cross-attention
            {
                quant_tensor_tensor * Q = quant_tensor_add(ctx0, build_mm(pl.cross_attn_q_w, queries), pl.cross_attn_q_b);
                quant_tensor_tensor * K = quant_tensor_add(ctx0, build_mm(pl.cross_attn_k_w, enc_windows), pl.cross_attn_k_b);
                quant_tensor_tensor * V = quant_tensor_add(ctx0, build_mm(pl.cross_attn_v_w, enc_windows), pl.cross_attn_v_b);

                Q = quant_tensor_reshape_4d(ctx0, Q, proj_d_head, proj_n_head, num_queries, nblocks_proj);
                K = quant_tensor_reshape_4d(ctx0, K, proj_d_head, proj_n_head, window_size, nblocks_proj);
                V = quant_tensor_reshape_4d(ctx0, V, proj_d_head, proj_n_head, window_size, nblocks_proj);

                quant_tensor_tensor * ca_out = build_attn(pl.cross_attn_o_w, pl.cross_attn_o_b,
                    Q, K, V, nullptr, proj_kq_scale, il);
                ca_out = quant_tensor_reshape_3d(ctx0, ca_out, n_embd, num_queries, nblocks_proj);

                queries = build_norm(quant_tensor_add(ctx0, ca_out, queries),
                    pl.cross_attn_norm_w, pl.cross_attn_norm_b,
                    NORM_TYPE_NORMAL, proj_eps, il);
            }

            // ffn
            {
                quant_tensor_tensor * ffn_out = build_ffn(queries,
                    pl.ff_up_w, pl.ff_up_b,
                    nullptr, nullptr,
                    pl.ff_down_w, pl.ff_down_b,
                    FFN_GELU, il);

                queries = build_norm(quant_tensor_add(ctx0, ffn_out, queries),
                    pl.ln_2_w, pl.ln_2_b,
                    NORM_TYPE_NORMAL, proj_eps, il);
            }
        }

        cur = quant_tensor_reshape_2d(ctx0, queries, n_embd, num_queries * nblocks_proj);
        cur = quant_tensor_add(ctx0, build_mm(model.qf_proj_blocks[0].qf_proj_linear_w, cur), model.qf_proj_blocks[0].qf_proj_linear_b);
        cb(cur, "projector_out", -1);
    }

    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
