/*
 * Ported from tools/mtmd/models/sensenova-u1.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_sensenova_u1::build() {
    QUANT_TENSOR_ASSERT(model.patch_embeddings_0 != nullptr);
    QUANT_TENSOR_ASSERT(model.patch_bias != nullptr);
    QUANT_TENSOR_ASSERT(model.mm_0_w != nullptr);
    QUANT_TENSOR_ASSERT(model.mm_0_b != nullptr);
    QUANT_TENSOR_ASSERT(hparams.n_merge == 2);

    quant_tensor_tensor * pos_x = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_x, "pos_x");
    quant_tensor_set_input(pos_x);

    quant_tensor_tensor * pos_y = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_y, "pos_y");
    quant_tensor_set_input(pos_y);

    quant_tensor_tensor * inp = build_inp();
    inp = quant_tensor_gelu(ctx0, inp);

    // Apply adjacent-pair 2D RoPE to patch embeddings before downsampling.
    inp = quant_tensor_reshape_4d(ctx0, inp, n_embd, 1, n_patches, n_batch);
    inp = build_rope_2d(ctx0, inp, pos_x, pos_y, hparams.rope_theta, false);
    inp = quant_tensor_reshape_3d(ctx0, inp, n_embd, n_patches, n_batch);
    cb(inp, "patch_embd_rope", -1);

    inp = quant_tensor_reshape_4d(ctx0, inp, n_embd, n_patches_x, n_patches_y, n_batch);
    inp = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, inp, 2, 0, 1, 3));
    inp = quant_tensor_conv_2d(ctx0, model.mm_0_w, inp,
            hparams.n_merge, hparams.n_merge, 0, 0, 1, 1);

    const int n_output_patches = n_patches / (hparams.n_merge * hparams.n_merge);
    inp = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, inp, 1, 2, 0, 3));
    inp = quant_tensor_reshape_3d(ctx0, inp, n_mmproj_embd, n_output_patches, n_batch);
    inp = quant_tensor_add(ctx0, inp, model.mm_0_b);
    cb(inp, "proj_out", -1);

    quant_tensor_build_forward_expand(gf, inp);
    return gf;
}
