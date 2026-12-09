/*
 * Ported from tools/mtmd/models/deepseekocr2.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_deepseekocr2::build() {
    QUANT_TENSOR_ASSERT(hparams.n_head_kv > 0);
    QUANT_TENSOR_ASSERT(n_head % hparams.n_head_kv == 0);

    // patch embedding
    quant_tensor_tensor * inp_raw = build_inp_raw();

    quant_tensor_tensor * sam_out = build_sam(inp_raw);

    quant_tensor_tensor * qwen2_out;
    // Building Qwen2 encoder
    {
        quant_tensor_tensor * inp;

        // H*W, C, B
        inp = quant_tensor_reshape_3d(ctx0, sam_out, sam_out->ne[0] * sam_out->ne[1], sam_out->ne[2], sam_out->ne[3]);
        inp = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, inp, 1, 0, 2, 3)); // C, H*W, B

        auto num_image_tokens = inp->ne[1]; // H*W
        QUANT_TENSOR_ASSERT(num_image_tokens == 144 || num_image_tokens == 256);

        // query based on numbers of image tokens (in SAM output)
        // 16x16 -> query_1024 (1024x1024 images)
        // 12x12 -> query_768 (768x768 images)

        quant_tensor_tensor * query_embed = model.resample_query_1024;
        int           num_queries = 256;

        if (num_image_tokens == 144) {
            query_embed = model.resample_query_768;
            num_queries = 144;
        }

        // repeat the query embedding per batch item, then append: (C, num_image_tokens + num_queries, B)
        query_embed = quant_tensor_cast(ctx0, query_embed, inp->type);
        query_embed = quant_tensor_repeat_4d(ctx0, query_embed, query_embed->ne[0], num_queries, inp->ne[2], 1);
        inp = quant_tensor_concat(ctx0, inp, query_embed, 1);

        auto seq_len = inp->ne[1];

        // qwen2 encoder attention mask
        quant_tensor_tensor * attn_mask = build_inp_attn_mask(seq_len, seq_len);

        quant_tensor_tensor * inp_pos = quant_tensor_cast(ctx0, quant_tensor_arange(ctx0, 0, seq_len, 1), QUANT_TENSOR_TYPE_I32);

        auto add_rope = [&](quant_tensor_tensor * x, const fusion_mtmd_layer &) {
            return quant_tensor_rope_ext(ctx0, x, inp_pos, nullptr, d_head,
                                 QUANT_TENSOR_ROPE_TYPE_NEOX, 131072, 1000000, 1, 0, 1, 0, 0);
        };

        build_vit_opts vit_opts;
        vit_opts.attn_mask_for_layer = [attn_mask](int) { return attn_mask; };

        // build_vit applies model.post_ln_w internally; do not re-apply
        quant_tensor_tensor * cur = build_vit(inp, seq_len, NORM_TYPE_RMS, FFN_SILU,
                                      /* learned_pos_embd */ nullptr, add_rope, vit_opts);

        cur = quant_tensor_cont(ctx0,
                        quant_tensor_view_3d(ctx0, cur, cur->ne[0], num_queries, cur->ne[2], cur->nb[1], cur->nb[2],
                                     cur->nb[1] * (cur->ne[1] - num_queries))); // only take query tokens for output

        quant_tensor_build_forward_expand(gf, cur);
        qwen2_out = cur;
    }

    quant_tensor_tensor * cur;

    cur = quant_tensor_mul_mat(ctx0, model.mm_fc_w, qwen2_out);
    cur = quant_tensor_add(ctx0, cur, model.mm_fc_b);

    // view_seperator only after the global view
    if (img.add_viewsep) {
        quant_tensor_tensor * vs = quant_tensor_repeat_4d(ctx0, model.view_seperator, model.view_seperator->ne[0], 1, cur->ne[2], 1);
        cur = quant_tensor_concat(ctx0, cur, vs, 1); // (n_dim, 257, n_batch)
    }

    cb(cur, "dsocr2_output", -1);

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}
