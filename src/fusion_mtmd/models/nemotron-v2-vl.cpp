/*
 * Ported from tools/mtmd/models/nemotron-v2-vl.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_nemotron_v2_vl::build() {
    QUANT_TENSOR_ASSERT(model.class_embedding != nullptr);
    QUANT_TENSOR_ASSERT(model.position_embeddings != nullptr);

    const int n_registers = model.class_embedding->ne[1];
    const int n_pos = n_patches + n_registers;

    quant_tensor_tensor * inp = build_inp();

    // add position embeddings (pre-downsampled during GGUF conversion for fixed 512x512 input)
    inp = quant_tensor_add(ctx0, inp, model.position_embeddings);
    cb(inp, "inp_pos", -1);

    inp = quant_tensor_concat(ctx0, model.class_embedding, inp, 1);

    quant_tensor_tensor * cur = build_vit(inp, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, nullptr);

    cur = quant_tensor_view_2d(ctx0, cur,
        n_embd, n_patches,
        quant_tensor_row_size(cur->type, n_embd),
        n_registers * quant_tensor_row_size(cur->type, n_embd));

    cur = build_patch_merge_permute(cur, model.hparams.n_merge);

    {
        cur = build_norm(cur, model.mm_0_w, nullptr, NORM_TYPE_RMS, 1e-6, -1);
        cur = build_ffn(cur, model.mm_1_w, nullptr, nullptr, nullptr, model.mm_3_w, nullptr, FFN_RELU_SQR, -1);
    }

    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
