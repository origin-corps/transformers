/*
 * Ported from tools/mtmd/models/exaone4_5.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
// similar to qwen2vl, except for GQA attention
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_exaone4_5::build() {
    QUANT_TENSOR_ASSERT(model.patch_bias == nullptr);
    QUANT_TENSOR_ASSERT(model.class_embedding == nullptr);

    const int batch_size = 1;
    const bool use_window_attn = hparams.n_wa_pattern > 0;
    const int n_wa_pattern     = hparams.n_wa_pattern;
    const int n_pos            = n_patches;
    const int num_position_ids = n_pos * 4;

    const norm_type norm_t = NORM_TYPE_RMS;

    const int64_t n_kv_head = hparams.n_head_kv > 0 ? hparams.n_head_kv : n_head;
    QUANT_TENSOR_ASSERT(n_head % n_kv_head == 0);

    int rope_sections[4] = { d_head / 4, d_head / 4, d_head / 4, d_head / 4 };
    const float rope_freq_base = hparams.rope_theta > 0.0f ? hparams.rope_theta : 10000.0f;

    quant_tensor_tensor * inp_raw = build_inp_raw();
    quant_tensor_tensor * inp = quant_tensor_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);

    QUANT_TENSOR_ASSERT(img.nx() % (patch_size * 2) == 0);
    QUANT_TENSOR_ASSERT(img.ny() % (patch_size * 2) == 0);

    {
        quant_tensor_tensor * inp_1 = quant_tensor_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
        inp = quant_tensor_add(ctx0, inp, inp_1);
        inp = quant_tensor_permute(ctx0, inp, 1, 2, 0, 3);
        inp = quant_tensor_cont_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, n_patches_y, batch_size);
        inp = quant_tensor_reshape_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, 2, batch_size * (n_patches_y / 2));
        inp = quant_tensor_permute(ctx0, inp, 0, 2, 1, 3);
        inp = quant_tensor_cont_3d(
            ctx0, inp,
            n_embd, n_patches_x * n_patches_y, batch_size);
    }

    quant_tensor_tensor * positions = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, num_position_ids);
    quant_tensor_set_name(positions, "positions");
    quant_tensor_set_input(positions);

    quant_tensor_tensor * window_mask    = nullptr;
    quant_tensor_tensor * window_idx     = nullptr;
    quant_tensor_tensor * inv_window_idx = nullptr;

    if (use_window_attn) {
        window_idx = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos / 4);
        quant_tensor_set_name(window_idx, "window_idx");
        quant_tensor_set_input(window_idx);

        inv_window_idx = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos / 4);
        quant_tensor_set_name(inv_window_idx, "inv_window_idx");
        quant_tensor_set_input(inv_window_idx);

        window_mask = build_inp_attn_mask(n_pos, n_pos);
    }

    quant_tensor_tensor * inpL = inp;

    if (use_window_attn) {
        QUANT_TENSOR_ASSERT(batch_size == 1);
        inpL = quant_tensor_reshape_2d(ctx0, inpL, n_embd * 4, n_patches_x * n_patches_y * batch_size / 4);
        inpL = quant_tensor_get_rows(ctx0, inpL, inv_window_idx);
        inpL = quant_tensor_reshape_3d(ctx0, inpL, n_embd, n_patches_x * n_patches_y, batch_size);
    }

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];
        const bool full_attn = use_window_attn ? (il + 1) % n_wa_pattern == 0 : true;
        quant_tensor_tensor * cur = inpL;

        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "ln1", il);

        {
            QUANT_TENSOR_ASSERT(layer.qkv_w != nullptr);
            cur = build_mm(layer.qkv_w, cur);
            if (layer.qkv_b) {
                cur = quant_tensor_add(ctx0, cur, layer.qkv_b);
            }

            const int64_t n_embd_kv = d_head * n_kv_head;
            quant_tensor_tensor * Qcur = quant_tensor_view_3d(ctx0, cur, d_head, n_head, n_patches,
                quant_tensor_row_size(cur->type, d_head),
                cur->nb[1],
                0);
            quant_tensor_tensor * Kcur = quant_tensor_view_3d(ctx0, cur, d_head, n_kv_head, n_patches,
                quant_tensor_row_size(cur->type, d_head),
                cur->nb[1],
                quant_tensor_row_size(cur->type, n_embd));
            quant_tensor_tensor * Vcur = quant_tensor_view_3d(ctx0, cur, d_head, n_kv_head, n_patches,
                quant_tensor_row_size(cur->type, d_head),
                cur->nb[1],
                quant_tensor_row_size(cur->type, n_embd + n_embd_kv));

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            Qcur = quant_tensor_rope_multi(
                ctx0, Qcur, positions, nullptr,
                d_head / 2, rope_sections, QUANT_TENSOR_ROPE_TYPE_VISION, 32768, rope_freq_base, 1, 0, 1, 32, 1);
            Kcur = quant_tensor_rope_multi(
                ctx0, Kcur, positions, nullptr,
                d_head / 2, rope_sections, QUANT_TENSOR_ROPE_TYPE_VISION, 32768, rope_freq_base, 1, 0, 1, 32, 1);

            cb(Qcur, "Qcur_rope", il);
            cb(Kcur, "Kcur_rope", il);
            cb(Vcur, "Vcur", il);

            quant_tensor_tensor * attn_mask = full_attn ? nullptr : window_mask;
            cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, attn_mask, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        cur = quant_tensor_add(ctx0, cur, inpL);
        inpL = cur;

        cb(cur, "ffn_inp", il);

        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cb(cur, "ffn_inp_normed", il);

        cur = build_ffn(cur,
            layer.ff_up_w, layer.ff_up_b,
            layer.ff_gate_w, layer.ff_gate_b,
            layer.ff_down_w, layer.ff_down_b,
            hparams.ffn_op, il);

        cb(cur, "ffn_out", il);

        cur = quant_tensor_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);

        inpL = cur;
    }

    quant_tensor_tensor * embeddings = inpL;
    embeddings = build_norm(embeddings, model.post_ln_w, model.post_ln_b, norm_t, eps, n_layer);
    embeddings = quant_tensor_reshape_3d(ctx0, embeddings, n_embd * 4, n_pos / 4, batch_size);
    embeddings = build_ffn(embeddings,
        model.mm_0_w, model.mm_0_b,
        nullptr, nullptr,
        model.mm_1_w, model.mm_1_b,
        FFN_GELU,
        -1);

    if (use_window_attn) {
        QUANT_TENSOR_ASSERT(batch_size == 1);
        embeddings = quant_tensor_reshape_2d(ctx0, embeddings, hparams.projection_dim, n_patches_x * n_patches_y / 4);
        embeddings = quant_tensor_get_rows(ctx0, embeddings, window_idx);
        embeddings = quant_tensor_reshape_3d(ctx0, embeddings, hparams.projection_dim, n_patches_x * n_patches_y / 4, batch_size);
    }

    quant_tensor_build_forward_expand(gf, embeddings);

    return gf;
}
