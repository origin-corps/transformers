/*
 * Ported from tools/mtmd/models/mimo-audio.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_mimo_audio::build() {
    quant_tensor_tensor * inp = build_inp_raw(1); // [n_frames, n_mel, 1]

    quant_tensor_tensor * cur = quant_tensor_conv_1d_ph(ctx0, model.conv1d_1_w, inp, 1, 1);
    cur = quant_tensor_add(ctx0, cur, model.conv1d_1_b);
    cur = quant_tensor_gelu_erf(ctx0, cur);

    cur = quant_tensor_conv_1d_ph(ctx0, model.conv1d_2_w, cur, 2, 1);
    cur = quant_tensor_add(ctx0, cur, model.conv1d_2_b);
    cur = quant_tensor_gelu_erf(ctx0, cur);

    quant_tensor_tensor * inpL = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur)); // [n_embd, n_pos]
    const int64_t n_pos = inpL->ne[1];
    cb(inpL, "after_conv1d", -1);

    QUANT_TENSOR_ASSERT((int) hparams.wa_pattern_mode.size() == n_layer);

    quant_tensor_tensor * inp_pos = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(inp_pos, "mimo_audio_positions");
    quant_tensor_set_input(inp_pos);

    quant_tensor_tensor * full_mask   = build_inp_attn_mask(n_pos, n_pos, 0);
    quant_tensor_tensor * window_mask = build_inp_attn_mask(n_pos, n_pos, 1);

    build_vit_opts opts;
    opts.attn_mask_layers.resize(n_layer);
    for (int il = 0; il < n_layer; il++) {
        opts.attn_mask_layers[il] = hparams.wa_pattern_mode[il] == -1 ? full_mask : window_mask;
    }
    // the skip connection below must be added before the post-transformer  norm,
    // so build_vit must not apply that norm itself
    opts.skip_post_ln = true;

    // encoder_skip_layer_id=3 (1-indexed) -> capture output of layer index 2
    const int skip_capture_il = 2;
    QUANT_TENSOR_ASSERT(n_layer > skip_capture_il);
    quant_tensor_tensor * skip_hidden = nullptr;
    opts.callback_layer_out = [&](quant_tensor_tensor * layer_cur, int il) {
        if (il == skip_capture_il) {
            skip_hidden = layer_cur;
        }
    };

    auto add_pos = [&](quant_tensor_tensor * x, const fusion_mtmd_layer &) {
        return quant_tensor_rope_ext(ctx0, x, inp_pos, nullptr, d_head,
                             QUANT_TENSOR_ROPE_TYPE_NEOX, 0, hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    inpL = build_vit(inpL, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos, opts);
    inpL = quant_tensor_reshape_2d(ctx0, inpL, n_embd, n_pos); // build_vit restores a (size-1) batch dim

    QUANT_TENSOR_ASSERT(skip_hidden != nullptr);
    inpL = quant_tensor_add(ctx0, inpL, skip_hidden);

    inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, NORM_TYPE_NORMAL, eps, -1);
    cb(inpL, "after_transformer", -1);

    // downsample: strided conv (no bias) + gelu + layernorm
    {
        quant_tensor_tensor * ds = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inpL)); // [n_pos, n_embd]
        ds = quant_tensor_conv_1d(ctx0, model.downsample_conv_w, ds, 2, 0, 1);
        ds = quant_tensor_gelu_erf(ctx0, ds);
        ds = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, ds)); // [n_embd, n_pos/2]
        ds = build_norm(ds, model.downsample_norm_w, model.downsample_norm_b, NORM_TYPE_NORMAL, eps, -1);
        inpL = ds;
    }
    cb(inpL, "after_downsample", -1);

    // RVQ quantize: codebook ne=[dim, max_bins, n_q]
    // quantize input vector to codes (type=I32)
    std::vector<quant_tensor_tensor *> codes;
    {
        QUANT_TENSOR_ASSERT(model.rvq_codebook != nullptr);
        const int64_t dim = model.rvq_codebook->ne[0];
        QUANT_TENSOR_ASSERT(dim == inpL->ne[0]);
        QUANT_TENSOR_ASSERT((int64_t) hparams.rvq_codebook_size.size() == model.rvq_codebook->ne[2]);

        quant_tensor_tensor * residual = inpL; // [dim, n_pos_ds]

        for (size_t q = 0; q < hparams.rvq_codebook_size.size(); q++) {
            const int64_t bins = hparams.rvq_codebook_size[q];
            quant_tensor_tensor * codebook_q = quant_tensor_view_2d(ctx0, model.rvq_codebook, dim, bins,
                model.rvq_codebook->nb[1], q * model.rvq_codebook->nb[2]);
            codebook_q = quant_tensor_cont(ctx0, codebook_q);

            quant_tensor_tensor * codebook_norm = quant_tensor_sum_rows(ctx0, quant_tensor_sqr(ctx0, codebook_q)); // [1, bins]
            codebook_norm = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, codebook_norm));          // [bins, 1]

            quant_tensor_tensor * dot    = quant_tensor_mul_mat(ctx0, codebook_q, residual); // [bins, n_pos_ds]
            quant_tensor_tensor * scores = quant_tensor_sub(ctx0, quant_tensor_scale(ctx0, dot, 2.0f), codebook_norm);

            quant_tensor_tensor * idx = quant_tensor_argmax(ctx0, scores); // [n_pos_ds]
            codes.push_back(idx);

            quant_tensor_tensor * quant = quant_tensor_get_rows(ctx0, codebook_q, idx); // [dim, n_pos_ds]
            residual = quant_tensor_sub(ctx0, residual, quant);
            cb(idx, "rvq_code", (int) q);
        }
    }

    // convert codes to LLM embeddings
    quant_tensor_tensor * code_embd_sum = nullptr;
    {
        QUANT_TENSOR_ASSERT(model.mm_a_code_embd != nullptr);
        const int64_t dim   = model.mm_a_code_embd->ne[0];
        const int64_t vocab = model.mm_a_code_embd->ne[1];
        QUANT_TENSOR_ASSERT((int64_t) codes.size() == model.mm_a_code_embd->ne[2]);
        QUANT_TENSOR_ASSERT(dim == inpL->ne[0]);

        for (size_t i = 0; i < codes.size(); i++) {
            quant_tensor_tensor * table_i = quant_tensor_view_2d(ctx0, model.mm_a_code_embd, dim, vocab,
                model.mm_a_code_embd->nb[1], i * model.mm_a_code_embd->nb[2]);
            table_i = quant_tensor_cont(ctx0, table_i);

            quant_tensor_tensor * embd_i = quant_tensor_get_rows(ctx0, table_i, codes[i]); // [dim, n_pos_ds]
            code_embd_sum = code_embd_sum ? quant_tensor_add(ctx0, code_embd_sum, embd_i) : embd_i;
        }
        cb(code_embd_sum, "code_embd_sum", -1);
    }

    // input_local_transformer
    // groups of `group_size` consecutive downsampled frames are processed together, attending only within their own group.
    // Implemented as a block-diagonal mask + in-group-repeating positions
    // (rather than a real batch dim) - same technique as the encoder's masks above, and as gemma4a's / deepseekocr2's chunked attention.

    // note: hand-rolled here instead of build_vit() because this is a second, independent layer stack
    // (own layer array/count, RMSNorm instead of LN, SiLU FFN, own RoPE theta)

    quant_tensor_tensor * projected;
    {
        const int group_size = hparams.audio_local_group_size;
        QUANT_TENSOR_ASSERT(group_size > 0);
        const int64_t n_pos_ds = code_embd_sum->ne[1];
        const int64_t n_groups = (n_pos_ds + group_size - 1) / group_size;
        const int64_t n_padded = n_groups * group_size;

        quant_tensor_tensor * cur_local = code_embd_sum;
        if (n_padded != n_pos_ds) {
            cur_local = quant_tensor_pad(ctx0, cur_local, 0, (int) (n_padded - n_pos_ds), 0, 0);
        }

        quant_tensor_tensor * local_pos = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_padded);
        quant_tensor_set_name(local_pos, "mimo_audio_local_positions");
        quant_tensor_set_input(local_pos);

        quant_tensor_tensor * local_mask = build_inp_attn_mask(n_padded, n_padded, 2);

        const float local_rope_theta = 640000.0f; // audio_config.rope_theta (differs from the encoder's)
        auto apply_local_rope = [&](quant_tensor_tensor * x) {
            return quant_tensor_rope_ext(ctx0, x, local_pos, nullptr, d_head,
                                 QUANT_TENSOR_ROPE_TYPE_NEOX, 0, local_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        };

        for (int il = 0; il < hparams.audio_local_n_layer; il++) {
            auto & layer = model.mm_a_local_layers[il];

            quant_tensor_tensor * attn_in = build_norm(cur_local, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);

            quant_tensor_tensor * Qcur = build_mm(layer.q_w, attn_in);
            if (layer.q_b) {
                Qcur = quant_tensor_add(ctx0, Qcur, layer.q_b);
            }
            quant_tensor_tensor * Kcur = build_mm(layer.k_w, attn_in);
            if (layer.k_b) {
                Kcur = quant_tensor_add(ctx0, Kcur, layer.k_b);
            }
            quant_tensor_tensor * Vcur = build_mm(layer.v_w, attn_in);
            if (layer.v_b) {
                Vcur = quant_tensor_add(ctx0, Vcur, layer.v_b);
            }

            Qcur = quant_tensor_reshape_3d(ctx0, Qcur, d_head, n_head, n_padded);
            Kcur = quant_tensor_reshape_3d(ctx0, Kcur, d_head, n_head, n_padded);
            Vcur = quant_tensor_reshape_3d(ctx0, Vcur, d_head, n_head, n_padded);

            Qcur = apply_local_rope(Qcur);
            Kcur = apply_local_rope(Kcur);

            quant_tensor_tensor * attn_out = build_attn(layer.o_w, nullptr, Qcur, Kcur, Vcur, local_mask, kq_scale, il);
            cur_local = quant_tensor_add(ctx0, cur_local, attn_out);

            quant_tensor_tensor * ffn_in = build_norm(cur_local, layer.ln_2_w, nullptr, NORM_TYPE_RMS, eps, il);
            quant_tensor_tensor * ffn_out = build_ffn(ffn_in,
                layer.ff_up_w, nullptr,
                layer.ff_gate_w, nullptr,
                layer.ff_down_w, nullptr,
                FFN_SILU, il);
            cur_local = quant_tensor_add(ctx0, cur_local, ffn_out);
        }

        cur_local = build_norm(cur_local, model.mm_a_local_norm_w, nullptr, NORM_TYPE_RMS, eps, -1);
        cb(cur_local, "after_local_transformer", -1);

        // flatten each group of `group_size` frames into one (group_size*n_embd)-dim vector
        // (matching AudioProjection's flattened input)
        quant_tensor_tensor * grouped = quant_tensor_reshape_2d(ctx0, cur_local, n_embd * group_size, n_groups);

        // AudioProjection: Linear (no bias) -> GELU -> Linear (no bias)
        projected = build_ffn(grouped,
            model.mm_1_w, nullptr,
            nullptr, nullptr,
            model.mm_2_w, nullptr,
            FFN_GELU_ERF, -1);
        cb(projected, "after_projection", -1);
    }

    quant_tensor_build_forward_expand(gf, projected);
    return gf;
}
