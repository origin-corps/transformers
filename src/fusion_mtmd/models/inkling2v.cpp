/*
 * Ported from tools/mtmd/models/inkling2v.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// ViT with a CLS token, learned position embeddings and 2D RoPE; the patches are merged before the projector
quant_tensor_cgraph * fusion_mtmd_graph_inkling2v::build() {
    const int n_pos = n_patches + 1;
    auto * pos_w = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(pos_w, "pos_w");
    quant_tensor_set_input(pos_w);
    auto * pos_h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(pos_h, "pos_h");
    quant_tensor_set_input(pos_h);

    auto * cur = build_inp();
    cb(cur, "patch_embd", -1);
    cur = quant_tensor_add(ctx0, cur, resize_position_embeddings(QUANT_TENSOR_SCALE_MODE_BILINEAR));
    auto * cls = quant_tensor_add(ctx0, model.class_embedding, model.class_position_embedding);
    cur = quant_tensor_concat(ctx0, cls, cur, 1);
    cb(cur, "embeddings", -1);

    auto add_pos = [&](quant_tensor_tensor * x, const fusion_mtmd_layer &) {
        return build_rope_2d(ctx0, x, pos_w, pos_h, hparams.rope_theta, false);
    };
    cur = build_vit(cur, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos);
    cb(cur, "encoder_out", -1);

    // remove CLS token
    cur = quant_tensor_view_2d(ctx0, cur, n_embd, n_patches, cur->nb[1], cur->nb[1]);
    cur = build_patch_merge_permute(cur, hparams.n_merge);
    cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_2_w, model.mm_2_b, FFN_GELU_ERF, -1);
    cb(cur, "projected", -1);
    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}
