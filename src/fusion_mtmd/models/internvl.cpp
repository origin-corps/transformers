/*
 * Ported from tools/mtmd/models/internvl.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_internvl::build() {
    QUANT_TENSOR_ASSERT(model.class_embedding != nullptr);
    QUANT_TENSOR_ASSERT(model.position_embeddings != nullptr);

    const int n_pos = n_patches + 1;
    quant_tensor_tensor * inp = build_inp();

    // add CLS token
    quant_tensor_tensor * cls_repeated = quant_tensor_repeat_4d(ctx0, model.class_embedding,
            model.class_embedding->ne[0], 1, n_batch, 1);
    inp = quant_tensor_concat(ctx0, cls_repeated, inp, 1);

    // The larger models use a different ViT, which uses RMS norm instead of layer norm
    // ref: upstream/pull/13443#issuecomment-2869786188
    norm_type norm_t = (hparams.n_embd == 3200 && hparams.n_layer == 45)
        ? NORM_TYPE_RMS // 6B ViT (Used by InternVL 2.5/3 - 26B, 38B, 78B)
        : NORM_TYPE_NORMAL; // 300M ViT (Used by all smaller InternVL models)

    quant_tensor_tensor * cur = build_vit(
                            inp, n_pos,
                            norm_t,
                            hparams.ffn_op,
                            model.position_embeddings,
                            nullptr);

    // remove CLS token
    cur = quant_tensor_view_3d(ctx0, cur,
        n_embd, n_patches, n_batch,
        cur->nb[1], cur->nb[2], cur->nb[1]);
    cur = quant_tensor_cont(ctx0, cur);

    // pixel shuffle
    {
        const int scale_factor = model.hparams.n_merge;
        const int bsz    = n_batch;
        const int height = n_patches_y;
        const int width  = n_patches_x;
        QUANT_TENSOR_ASSERT(scale_factor > 0);
        cur = quant_tensor_reshape_4d(ctx0, cur, n_embd * scale_factor, height / scale_factor, width, bsz);
        cur = quant_tensor_permute(ctx0, cur, 0, 2, 1, 3);
        cur = quant_tensor_cont_4d(ctx0, cur,
            n_embd * scale_factor * scale_factor,
            height / scale_factor,
            width / scale_factor,
            bsz);
        cur = quant_tensor_permute(ctx0, cur, 0, 2, 1, 3);
        // flatten to 2D
        cur = quant_tensor_cont_3d(ctx0, cur,
            n_embd * scale_factor * scale_factor,
            cur->ne[1] * cur->ne[2],
            cur->ne[3]);
    }

    // projector (always using GELU activation)
    {
        // projector LayerNorm uses pytorch's default eps = 1e-5
        // ref: https://huggingface.co/OpenGVLab/InternVL3-8B-Instruct/blob/a34d3e4e129a5856abfd6aa6de79776484caa14e/modeling_internvl_chat.py#L79
        cur = build_norm(cur, model.mm_0_w, model.mm_0_b, NORM_TYPE_NORMAL, 1e-5, -1);
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_3_w, model.mm_3_b,
            FFN_GELU,
            -1);
    }

    // build the graph
    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
