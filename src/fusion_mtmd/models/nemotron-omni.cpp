/*
 * Ported from tools/mtmd/models/nemotron-omni.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_tensor * fusion_mtmd_graph_nemotron_omni::build_inp_with_temporal_merge() {
    if (n_batch == 1 && !img_batch->is_video) {
        return build_inp();
    }

    QUANT_TENSOR_ASSERT(n_batch == 1 || n_batch == 2);
    QUANT_TENSOR_ASSERT(model.patch_embeddings_1 != nullptr);
    QUANT_TENSOR_ASSERT(model.patch_embeddings_1->ne[2] == 6);

    quant_tensor_tensor * inp_raw = build_inp_raw();
    if (n_batch == 1) {
        // pad the last video frame inside the graph
        inp_raw = quant_tensor_concat(ctx0, inp_raw, inp_raw, 2);
    } else {
        inp_raw = quant_tensor_reshape_4d(ctx0, inp_raw, img.nx(), img.ny(), 6, 1);
    }

    quant_tensor_tensor * inp = quant_tensor_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = quant_tensor_reshape_3d(ctx0, inp, n_patches, n_embd, 1);
    return quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp));
}

quant_tensor_cgraph * fusion_mtmd_graph_nemotron_omni::build() {
    QUANT_TENSOR_ASSERT(model.class_embedding != nullptr);
    QUANT_TENSOR_ASSERT(model.position_embeddings != nullptr);

    const int n_registers = model.class_embedding->ne[1];
    const int n_pos = n_patches + n_registers;

    quant_tensor_tensor * inp = build_inp_with_temporal_merge();

    inp = quant_tensor_add(ctx0, inp, resize_position_embeddings(QUANT_TENSOR_SCALE_MODE_BILINEAR));
    cb(inp, "inp_pos", -1);

    inp = quant_tensor_concat(ctx0, model.class_embedding, inp, 1);

    quant_tensor_tensor * cur = build_vit(inp, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, nullptr);

    cur = quant_tensor_view_2d(ctx0, cur,
        n_embd, n_patches,
        quant_tensor_row_size(cur->type, n_embd),
        n_registers * quant_tensor_row_size(cur->type, n_embd));

    cur = build_patch_merge_permute(cur, model.hparams.n_merge);

    {
        cur = build_norm(cur, model.mm_0_w, nullptr, NORM_TYPE_RMS, 1e-5, -1);
        cur = build_ffn(cur, model.mm_1_w, nullptr, nullptr, nullptr, model.mm_3_w, nullptr, FFN_RELU_SQR, -1);
    }

    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
