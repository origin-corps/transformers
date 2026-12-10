/*
 * Ported from tools/mtmd/models/conformer.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_conformer::build() {
    const int n_frames   = img.nx();
    const int n_pos      = n_frames / 2;
    const int n_pos_embd = (((((n_frames + 1) / 2) + 1) / 2 + 1) / 2) * 2 - 1;
    QUANT_TENSOR_ASSERT(!model.position_embeddings || model.position_embeddings->ne[1] >= n_pos);

    quant_tensor_tensor * pos_emb = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 512, n_pos_embd);
    quant_tensor_set_name(pos_emb, "pos_emb");
    quant_tensor_set_input(pos_emb);
    quant_tensor_build_forward_expand(gf, pos_emb);

    quant_tensor_tensor * inp = build_inp_raw(1);

    auto * cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp));

    // pre encode, conv subsampling
    {
        // layer.0 - conv2d
        cur = quant_tensor_conv_2d(ctx0, model.pre_encode_conv_X_w[0], cur, 2, 2, 1, 1, 1, 1);
        cur = quant_tensor_add(ctx0, cur, model.pre_encode_conv_X_b[0]);
        cb(cur, "conformer.pre_encode.conv.{}", 0);

        // layer.1 - relu
        cur = quant_tensor_relu(ctx0, cur);

        // layer.2 conv2d dw
        cur = quant_tensor_conv_2d_dw_direct(ctx0, model.pre_encode_conv_X_w[2], cur, 2, 2, 1, 1, 1, 1);
        cur = quant_tensor_add(ctx0, cur, model.pre_encode_conv_X_b[2]);
        cb(cur, "conformer.pre_encode.conv.{}", 2);

        // layer.3 conv2d
        cur = quant_tensor_conv_2d_direct(ctx0, model.pre_encode_conv_X_w[3], cur, 1, 1, 0, 0, 1, 1);
        cur = quant_tensor_add(ctx0, cur, model.pre_encode_conv_X_b[3]);
        cb(cur, "conformer.pre_encode.conv.{}", 3);

        // layer.4 - relu
        cur = quant_tensor_relu(ctx0, cur);

        // layer.5 conv2d dw
        cur = quant_tensor_conv_2d_dw_direct(ctx0, model.pre_encode_conv_X_w[5], cur, 2, 2, 1, 1, 1, 1);
        cur = quant_tensor_add(ctx0, cur, model.pre_encode_conv_X_b[5]);
        cb(cur, "conformer.pre_encode.conv.{}", 5);

        // layer.6 conv2d
        cur = quant_tensor_conv_2d_direct(ctx0, model.pre_encode_conv_X_w[6], cur, 1, 1, 0, 0, 1, 1);
        cur = quant_tensor_add(ctx0, cur, model.pre_encode_conv_X_b[6]);
        cb(cur, "conformer.pre_encode.conv.{}", 6);

        // layer.7 - relu
        cur = quant_tensor_relu(ctx0, cur);

        // flatten channel and frequency axis
        cur = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, cur, 0, 2, 1, 3));
        cur = quant_tensor_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);

        // calculate out
        cur = build_mm(model.pre_encode_out_w, cur);
        cur = quant_tensor_add(ctx0, cur, model.pre_encode_out_b);
        cb(cur, "conformer.pre_encode.out", -1);
    }

    // pos_emb
    cb(pos_emb, "pos_emb", -1);

    for (int il = 0; il < hparams.n_layer; il++) {
        const auto & layer = model.layers[il];

        auto * residual = cur;

        cb(cur, "layer.in", il);

        // feed_forward1
        cur = build_norm(cur, layer.ff_norm_w, layer.ff_norm_b, NORM_TYPE_NORMAL, 1e-5, il);
        cb(cur, "conformer.layers.{}.norm_feed_forward1", il);

        cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, nullptr, nullptr, layer.ff_down_w, layer.ff_down_b, hparams.ffn_op,
                        il);
        cb(cur, "conformer.layers.{}.feed_forward1.linear2", il);

        const auto fc_factor = 0.5f;
        residual             = quant_tensor_add(ctx0, residual, quant_tensor_scale(ctx0, cur, fc_factor));

        // self-attention
        {
            cur = build_norm(residual, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, 1e-5, il);
            cb(cur, "conformer.layers.{}.norm_self_att", il);

            quant_tensor_tensor * Qcur     = build_mm(layer.q_w, cur);
            Qcur                   = quant_tensor_add(ctx0, Qcur, layer.q_b);
            Qcur                   = quant_tensor_reshape_3d(ctx0, Qcur, d_head, n_head, Qcur->ne[1]);
            quant_tensor_tensor * Q_bias_u = quant_tensor_add(ctx0, Qcur, layer.pos_bias_u);
            Q_bias_u               = quant_tensor_permute(ctx0, Q_bias_u, 0, 2, 1, 3);
            quant_tensor_tensor * Q_bias_v = quant_tensor_add(ctx0, Qcur, layer.pos_bias_v);
            Q_bias_v               = quant_tensor_permute(ctx0, Q_bias_v, 0, 2, 1, 3);

            // NOT-IMPLEMENTED-TRACKED[E-051]: the cont() calls after permute
            // stay until quant_tensor_mul_mat accepts permuted operands;
            // blocked on that tensor-core capability.
            quant_tensor_tensor * Kcur = build_mm(layer.k_w, cur);
            Kcur               = quant_tensor_add(ctx0, Kcur, layer.k_b);
            Kcur               = quant_tensor_reshape_3d(ctx0, Kcur, d_head, n_head, Kcur->ne[1]);
            Kcur               = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, Kcur, 0, 2, 1, 3));

            quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);
            Vcur               = quant_tensor_add(ctx0, Vcur, layer.v_b);
            Vcur               = quant_tensor_reshape_3d(ctx0, Vcur, d_head, n_head, Vcur->ne[1]);
            Vcur               = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, Vcur, 1, 2, 0, 3));

            // build_attn won't fit due to matrix_ac and matrix_bd separation
            quant_tensor_tensor * matrix_ac = quant_tensor_mul_mat(ctx0, Q_bias_u, Kcur);
            matrix_ac               = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, matrix_ac, 1, 0, 2, 3));
            cb(matrix_ac, "conformer.layers.{}.self_attn.id3", il);

            auto * p = build_mm(layer.linear_pos_w, pos_emb);
            cb(p, "conformer.layers.{}.self_attn.linear_pos", il);
            p = quant_tensor_reshape_3d(ctx0, p, d_head, n_head, p->ne[1]);
            p = quant_tensor_permute(ctx0, p, 0, 2, 1, 3);

            auto * matrix_bd = quant_tensor_mul_mat(ctx0, Q_bias_v, p);
            matrix_bd        = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, matrix_bd, 1, 0, 2, 3));

            // rel shift
            {
                const auto pos_len = matrix_bd->ne[0];
                const auto q_len   = matrix_bd->ne[1];
                const auto h       = matrix_bd->ne[2];
                matrix_bd          = quant_tensor_pad_ext(ctx0, matrix_bd, 1, 0, 0, 0, 0, 0, 0, 0);
                matrix_bd          = quant_tensor_reshape_3d(ctx0, matrix_bd, q_len, pos_len + 1, h);
                matrix_bd          = quant_tensor_view_3d(ctx0, matrix_bd, q_len, pos_len, h, matrix_bd->nb[1],
                                                        matrix_bd->nb[2], matrix_bd->nb[0] * q_len);
                matrix_bd          = quant_tensor_cont_3d(ctx0, matrix_bd, pos_len, q_len, h);
            }

            matrix_bd     = quant_tensor_view_3d(ctx0, matrix_bd, matrix_ac->ne[0], matrix_bd->ne[1],
                                               matrix_bd->ne[2], matrix_bd->nb[1], matrix_bd->nb[2], 0);
            auto * scores = quant_tensor_add(ctx0, matrix_ac, matrix_bd);
            scores        = quant_tensor_scale(ctx0, scores, 1.0f / std::sqrt(d_head));
            cb(scores, "conformer.layers.{}.self_attn.id0", il);

            quant_tensor_tensor * attn = quant_tensor_soft_max(ctx0, scores);
            quant_tensor_tensor * x    = quant_tensor_mul_mat(ctx0, attn, Vcur);
            x                  = quant_tensor_permute(ctx0, x, 2, 0, 1, 3);
            x                  = quant_tensor_cont_2d(ctx0, x, x->ne[0] * x->ne[1], x->ne[2]);

            quant_tensor_tensor * out = build_mm(layer.o_w, x);
            out               = quant_tensor_add(ctx0, out, layer.o_b);
            cb(out, "conformer.layers.{}.self_attn.linear_out", il);

            cur = out;
        }

        residual = quant_tensor_add(ctx0, residual, cur);
        cur      = build_norm(residual, layer.norm_conv_w, layer.norm_conv_b, NORM_TYPE_NORMAL, 1e-5, il);
        cb(cur, "conformer.layers.{}.norm_conv", il);

        // conv
        {
            auto * x = cur;
            x = build_mm(layer.conv_pw1_w, x);
            x = quant_tensor_add(ctx0, x, layer.conv_pw1_b);
            cb(x, "conformer.layers.{}.conv.pointwise_conv1", il);

            // quant_tensor_glu has no sigmoid-gated (SIGLU) op: its enum
            // offers REGLU/GEGLU/SWIGLU(+OAI/ERF/QUICK/CLAMP) only
            // (third_party/tensor-core/include/quant_tensor.h), none of
            // which is x * sigmoid(gate). Blocked on a tensor-core SIGLU
            // op + kernel; the manual sigmoid+mul below is equivalent.
            // NOT-IMPLEMENTED-TRACKED[E-052]: add SIGLU to quant_tensor_glu
            {
                int64_t       d    = x->ne[0] / 2;
                quant_tensor_tensor * gate = quant_tensor_sigmoid(ctx0, quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, x, d, x->ne[1], x->nb[1], d * x->nb[0])));
                x                  = quant_tensor_mul(ctx0, quant_tensor_view_2d(ctx0, x, d, x->ne[1], x->nb[1], 0), gate);
                x                  = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));
            }

            // use quant_tensor_ssm_conv for f32 precision
            x = quant_tensor_pad(ctx0, x, 4, 0, 0, 0);
            x = quant_tensor_roll(ctx0, x, 4, 0, 0, 0);
            x = quant_tensor_pad(ctx0, x, 4, 0, 0, 0);
            x = quant_tensor_ssm_conv(ctx0, x, layer.conv_dw_w);
            x = quant_tensor_add(ctx0, x, layer.conv_dw_b);

            x = quant_tensor_add(ctx0, quant_tensor_mul(ctx0, x, layer.conv_norm_w), layer.conv_norm_b);
            x = quant_tensor_silu(ctx0, x);

            // pointwise_conv2
            x = build_mm(layer.conv_pw2_w, x);
            x = quant_tensor_add(ctx0, x, layer.conv_pw2_b);

            cur = x;
        }

        residual = quant_tensor_add(ctx0, residual, cur);

        cur = build_norm(residual, layer.ff_norm_1_w, layer.ff_norm_1_b, NORM_TYPE_NORMAL, 1e-5, il);
        cb(cur, "conformer.layers.{}.norm_feed_forward2", il);

        cur = build_ffn(cur, layer.ff_up_1_w, layer.ff_up_1_b, nullptr, nullptr, layer.ff_down_1_w, layer.ff_down_1_b,
                        hparams.ffn_op, il);
        cb(cur, "conformer.layers.{}.feed_forward2.linear2", il);

        residual = quant_tensor_add(ctx0, residual, quant_tensor_scale(ctx0, cur, fc_factor));
        cb(residual, "conformer.layers.{}.conv.id", il);

        cur = build_norm(residual, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, 1e-5, il);
        cb(cur, "conformer.layers.{}.norm_out", il);
    }

    // audio adapter
    cur = build_norm(cur, model.mm_0_w, model.mm_0_b, NORM_TYPE_NORMAL, 1e-5, -1);
    cb(cur, "audio_adapter.model.{}", 0);
    cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_3_w, model.mm_3_b, FFN_GELU_ERF, -1);

    // d1omni_a: residual block after the projector
    if (model.mm_4_w) {
        quant_tensor_tensor * x = build_norm(cur, model.mm_4_w, model.mm_4_b, NORM_TYPE_NORMAL, 1e-5, -1);
        x   = build_ffn(x, model.mm_5_w, model.mm_5_b, nullptr, nullptr, model.mm_6_w, model.mm_6_b, FFN_GELU_ERF, -1);
        cur = quant_tensor_add(ctx0, cur, x);
    }

    cb(cur, "projected", -1);

    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
