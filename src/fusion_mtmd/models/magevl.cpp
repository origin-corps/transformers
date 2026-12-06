/*
 * Ported from tools/mtmd/models/magevl.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_magevl::build() {
    QUANT_TENSOR_ASSERT(hparams.n_merge == 2);

    const int n_pair = d_head / 2;
    const int unit   = n_pair / 16;

    // pairs are grouped as t, h, w at conversion
    int sections[4] = {4 * unit, 6 * unit, 6 * unit, 0};

    quant_tensor_tensor * positions = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches * 4);
    quant_tensor_set_name(positions, "positions");
    quant_tensor_set_input(positions);

    // a pair uses 2 angles: even outputs come from one rope, odd outputs from the other
    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        quant_tensor_tensor * freqs_a = quant_tensor_view_1d(ctx0, model.rope_freqs, n_pair, 0);
        quant_tensor_tensor * freqs_b = quant_tensor_view_1d(ctx0, model.rope_freqs, n_pair, quant_tensor_row_size(model.rope_freqs->type, n_pair));

        quant_tensor_tensor * rope_a = quant_tensor_rope_multi(ctx0, cur, positions, freqs_a, d_head, sections,
                QUANT_TENSOR_ROPE_TYPE_MROPE, 32768, 1.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        quant_tensor_tensor * rope_b = quant_tensor_rope_multi(ctx0, cur, positions, freqs_b, d_head, sections,
                QUANT_TENSOR_ROPE_TYPE_MROPE, 32768, 1.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

        quant_tensor_tensor * even = quant_tensor_view_3d(ctx0, rope_a, n_pair, n_head, n_patches,
                rope_a->nb[1], rope_a->nb[2], 0);
        quant_tensor_tensor * odd  = quant_tensor_view_3d(ctx0, rope_b, n_pair, n_head, n_patches,
                rope_b->nb[1], rope_b->nb[2], quant_tensor_row_size(rope_b->type, n_pair));

        return quant_tensor_concat(ctx0, even, odd, 0);
    };

    // quant_tensor_conv_2d rounds patches to F16
    quant_tensor_tensor * inp_raw = build_inp_raw();
    quant_tensor_tensor * patches = quant_tensor_im2col(ctx0, model.patch_embeddings_0, inp_raw,
            patch_size, patch_size, 0, 0, 1, 1, true, QUANT_TENSOR_TYPE_F32);
    const int64_t n_patch_dim = patches->ne[0];
    quant_tensor_tensor * inp = quant_tensor_mul_mat(ctx0,
            quant_tensor_reshape_2d(ctx0, model.patch_embeddings_0, n_patch_dim, n_embd),
            quant_tensor_reshape_2d(ctx0, patches, n_patch_dim, n_patches));

    // reorder into 2x2 blocks
    inp = quant_tensor_reshape_4d(ctx0, inp, n_embd * 2, n_patches_x / 2, 2, n_patches_y / 2);
    inp = quant_tensor_permute(ctx0, inp, 0, 2, 1, 3);
    inp = quant_tensor_cont_3d(ctx0, inp, n_embd, n_patches, 1);

    quant_tensor_tensor * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos);

    // multimodal projection
    cur = quant_tensor_reshape_3d(ctx0, cur, n_embd * 4, n_patches / 4, 1);
    cur = build_ffn(cur,
            model.mm_0_w, model.mm_0_b,
            nullptr, nullptr,
            model.mm_1_w, model.mm_1_b,
            hparams.ffn_op, -1);

    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
