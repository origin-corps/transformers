/*
 * Ported from tools/mtmd/models/kimivl.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_kimivl::build() {
    // 2D input positions
    quant_tensor_tensor * pos_h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_h, "pos_h");
    quant_tensor_set_input(pos_h);

    quant_tensor_tensor * pos_w = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_w, "pos_w");
    quant_tensor_set_input(pos_w);

    quant_tensor_tensor * learned_pos_embd = resize_position_embeddings();

    // build ViT with 2D position embeddings
    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        // first half is X axis and second half is Y axis
        return build_rope_2d(ctx0, cur, pos_w, pos_h, hparams.rope_theta, false);
    };

    quant_tensor_tensor * inp = build_inp();
    quant_tensor_tensor * cur = build_vit(
                            inp, n_patches,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            learned_pos_embd,
                            add_pos);

    cb(cur, "vit_out", -1);

    {
        // patch_merger
        const int scale_factor = model.hparams.n_merge;
        cur = build_patch_merge_permute(cur, scale_factor);

        // projection norm
        int proj_inp_dim = cur->ne[0];
        cur = quant_tensor_view_2d(ctx0, cur,
            n_embd, cur->ne[1] * scale_factor * scale_factor,
            quant_tensor_row_size(cur->type, n_embd), 0);
        cur = quant_tensor_norm(ctx0, cur, 1e-5); // default nn.LayerNorm
        cur = quant_tensor_mul(ctx0, cur, model.mm_input_norm_w);
        cur = quant_tensor_add(ctx0, cur, model.mm_input_norm_b);
        cur = quant_tensor_view_2d(ctx0, cur,
            proj_inp_dim, cur->ne[1] / scale_factor / scale_factor,
            quant_tensor_row_size(cur->type, proj_inp_dim), 0);
        cb(cur, "proj_inp_normed", -1);

        // projection mlp
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU,
            -1);
        cb(cur, "proj_out", -1);
    }

    // build the graph
    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
