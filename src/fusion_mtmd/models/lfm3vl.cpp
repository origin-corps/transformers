/*
 * Ported from tools/mtmd/models/lfm3vl.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_lfm3vl::build() {
    QUANT_TENSOR_ASSERT(model.patch_embeddings_0 != nullptr);
    QUANT_TENSOR_ASSERT(model.lfm3vl_embedding_norm_w != nullptr);
    QUANT_TENSOR_ASSERT(model.class_embedding == nullptr);
    QUANT_TENSOR_ASSERT(n_batch == 1 || n_batch == 2);

    const int batch_size       = 1;
    const int n_pos            = n_patches;
    const int num_position_ids = n_pos * 4; // m-rope requires 4 dim per position

    const norm_type norm_t = NORM_TYPE_RMS;

    // 2D rope: pairs (j, j+n_dims); first d_head/4 pairs rotate by y, next d_head/4 by x
    int mrope_sections[4] = {d_head/4, d_head/4, 0, 0};

    // one patchifier kernel per temporal slice: a still image fills both slices, video frames are merged in pairs
    quant_tensor_tensor * inp;
    if (model.patch_embeddings_1 == nullptr) {
        QUANT_TENSOR_ASSERT(n_batch == 1);
        inp = quant_tensor_conv_2d(ctx0, model.patch_embeddings_0, build_inp_raw(), patch_size, patch_size, 0, 0, 1, 1);
    } else {
        inp = build_inp_temporal_merge();
    }
    inp = quant_tensor_reshape_2d(ctx0, inp, n_pos, n_embd);
    inp = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp));
    cb(inp, "patchifier_out", -1);

    // the 2x2 interleave waits for the projector, the conv layers need raster-scan order
    inp = build_norm(inp, model.lfm3vl_embedding_norm_w, nullptr, norm_t, eps, -1);
    cb(inp, "embedding_norm", -1);

    quant_tensor_tensor * inpL = inp;

    // position IDs for 2D RoPE (same format as Qwen3VL)
    quant_tensor_tensor * positions = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, num_position_ids);
    quant_tensor_set_name(positions, "positions");
    quant_tensor_set_input(positions);

    const float rope_theta = hparams.rope_theta;

    for (int il = 0; il < n_layer; il++) {
        auto & layer = model.layers[il];

        const bool is_conv_layer = (layer.conv2d_in_proj_w != nullptr);

        quant_tensor_tensor * cur = inpL;

        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "ln1", il);

        if (is_conv_layer) {
            quant_tensor_tensor * proj = build_mm(layer.conv2d_in_proj_w, cur);
            cb(proj, "conv_in_proj", il);

            quant_tensor_tensor * first  = quant_tensor_view_2d(ctx0, proj, n_embd, n_pos,
                proj->nb[1], 0);
            quant_tensor_tensor * middle = quant_tensor_view_2d(ctx0, proj, n_embd, n_pos,
                proj->nb[1], quant_tensor_row_size(proj->type, n_embd));
            quant_tensor_tensor * third  = quant_tensor_view_2d(ctx0, proj, n_embd, n_pos,
                proj->nb[1], quant_tensor_row_size(proj->type, 2 * n_embd));

            quant_tensor_tensor * gated = quant_tensor_mul(ctx0, first, third);
            cb(gated, "conv_gated", il);

            quant_tensor_tensor * conv_out;
            if (layer.conv2d_spatial_w) {
                quant_tensor_tensor * gated_3d = quant_tensor_reshape_4d(ctx0, gated,
                    n_embd, n_patches_x, n_patches_y, batch_size);
                quant_tensor_tensor * gated_2d = quant_tensor_cont(ctx0,
                    quant_tensor_permute(ctx0, gated_3d, 2, 0, 1, 3));
                cb(gated_2d, "conv_gated_2d", il);

                conv_out = quant_tensor_conv_2d_dw_direct(ctx0, layer.conv2d_spatial_w, gated_2d,
                    1, 1, 1, 1, 1, 1);
                cb(conv_out, "conv_spatial", il);

                conv_out = quant_tensor_cont(ctx0,
                    quant_tensor_permute(ctx0, conv_out, 1, 2, 0, 3));
                conv_out = quant_tensor_reshape_2d(ctx0, conv_out, n_embd, n_pos);
            } else {
                conv_out = gated;
            }

            cur = quant_tensor_mul(ctx0, middle, conv_out);
            cb(cur, "conv_mul", il);

            cur = build_mm(layer.conv2d_out_proj_w, cur);
            cb(cur, "conv_out_proj", il);
        } else {
            quant_tensor_tensor * Qcur = build_mm(layer.q_w, cur);
            quant_tensor_tensor * Kcur = build_mm(layer.k_w, cur);
            quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            Qcur = quant_tensor_reshape_3d(ctx0, Qcur, d_head, n_head,    n_pos);
            Kcur = quant_tensor_reshape_3d(ctx0, Kcur, d_head, n_head_kv, n_pos);
            Vcur = quant_tensor_reshape_3d(ctx0, Vcur, d_head, n_head_kv, n_pos);

            if (layer.q_norm) {
                Qcur = build_norm(Qcur, layer.q_norm, nullptr, norm_t, eps, il);
            }
            if (layer.k_norm) {
                Kcur = build_norm(Kcur, layer.k_norm, nullptr, norm_t, eps, il);
            }

            Qcur = quant_tensor_rope_multi(
                ctx0, Qcur, positions, nullptr,
                d_head/2, mrope_sections, QUANT_TENSOR_ROPE_TYPE_VISION,
                32768, rope_theta, 1, 0, 1, 32, 1);
            Kcur = quant_tensor_rope_multi(
                ctx0, Kcur, positions, nullptr,
                d_head/2, mrope_sections, QUANT_TENSOR_ROPE_TYPE_VISION,
                32768, rope_theta, 1, 0, 1, 32, 1);

            cb(Qcur, "Qcur_rope", il);
            cb(Kcur, "Kcur_rope", il);

            cur = build_attn(layer.o_w, layer.o_b,
                Qcur, Kcur, Vcur, nullptr, kq_scale, il);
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

    // no post-layernorm for LFM3-VL

    quant_tensor_tensor * embeddings = inpL;

    // projector input LayerNorm, eps is projector_layer_norm_eps (not the encoder eps)
    embeddings = build_norm(embeddings, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, 1e-6f, -1);
    cb(embeddings, "proj_input_norm", -1);

    // 2x2 patch interleave (same as Qwen3VL) so the reshape below merges spatial 2x2 blocks
    {
        embeddings = quant_tensor_cont_4d(
            ctx0, embeddings,
            n_embd * 2, n_patches_x / 2, n_patches_y, batch_size);
        embeddings = quant_tensor_reshape_4d(
            ctx0, embeddings,
            n_embd * 2, n_patches_x / 2, 2, batch_size * (n_patches_y / 2));
        embeddings = quant_tensor_permute(ctx0, embeddings, 0, 2, 1, 3);
        embeddings = quant_tensor_cont_3d(
            ctx0, embeddings,
            n_embd, n_patches_x * n_patches_y, batch_size);
    }
    cb(embeddings, "proj_interleaved", -1);

    embeddings = quant_tensor_reshape_3d(ctx0, embeddings, n_embd * 4, n_pos / 4, batch_size);

    // projector MLP: linear_1 -> GELU (erf, as HF "gelu") -> linear_2
    embeddings = build_ffn(embeddings,
        model.mm_0_w, model.mm_0_b,
        nullptr, nullptr,
        model.mm_1_w, model.mm_1_b,
        ffn_op_type::FFN_GELU_ERF, -1);

    quant_tensor_build_forward_expand(gf, embeddings);

    return gf;
}
