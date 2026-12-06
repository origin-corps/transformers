/*
 * Ported from tools/mtmd/models/minimax-m3.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_tensor * fusion_mtmd_graph_minimax_m3::apply_rope(
        quant_tensor_tensor * x, quant_tensor_tensor * pos_h, quant_tensor_tensor * pos_w) {
    const int dh  = (int) x->ne[0];
    const int axd = 2 * ((2 * (dh / 2) / 3) / 2);

    QUANT_TENSOR_ASSERT(3 * axd <= dh);

    const float th  = hparams.rope_theta;

    // layout of x is [t, h, w, pad]
    // t is unrotated, h and w are rotated, pad is unrotated
    x = quant_tensor_rope_ext(ctx0, x, pos_h, nullptr, axd, QUANT_TENSOR_ROPE_TYPE_NEOX, 0, th, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    x = quant_tensor_rope_set_offset(x, axd);

    x = quant_tensor_rope_ext(ctx0, x, pos_w, nullptr, axd, QUANT_TENSOR_ROPE_TYPE_NEOX, 0, th, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    x = quant_tensor_rope_set_offset(x, 2 * axd);

    return x;
}

quant_tensor_cgraph * fusion_mtmd_graph_minimax_m3::build() {
    QUANT_TENSOR_ASSERT(model.patch_bias     == nullptr);
    QUANT_TENSOR_ASSERT(model.class_embedding == nullptr);
    QUANT_TENSOR_ASSERT(model.patch_embeddings_0 && model.patch_embeddings_1);
    QUANT_TENSOR_ASSERT(model.mm_1_w && model.mm_2_w);
    QUANT_TENSOR_ASSERT(model.mm_merger_fc1_w && model.mm_merger_fc2_w);

    const int batch_size = 1;
    const int n_pos      = n_patches;
    const int merge      = hparams.n_merge;

    // patch embedding
    quant_tensor_tensor * inp_raw = build_inp_raw();
    quant_tensor_tensor * inp = quant_tensor_add(ctx0,
        quant_tensor_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1),
        quant_tensor_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1));

    // spatial merge
    {
        inp = quant_tensor_permute(ctx0, inp, 1, 2, 0, 3);
        inp = quant_tensor_cont_4d(ctx0, inp, n_embd * merge, n_patches_x / merge, n_patches_y, batch_size);
        inp = quant_tensor_reshape_4d(ctx0, inp, n_embd * merge, n_patches_x / merge, merge, batch_size * (n_patches_y / merge));
        inp = quant_tensor_permute(ctx0, inp, 0, 2, 1, 3);
        inp = quant_tensor_cont_3d(ctx0, inp, n_embd, n_patches_x * n_patches_y, batch_size);
    }

    // t (time axis) is always 0 for now, so we leave it unrotated
    quant_tensor_tensor * pos_h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(pos_h, "minimax_pos_h"); quant_tensor_set_input(pos_h);
    quant_tensor_tensor * pos_w = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(pos_w, "minimax_pos_w"); quant_tensor_set_input(pos_w);

    quant_tensor_tensor * inpL = build_vit(
        inp, n_pos, NORM_TYPE_NORMAL, FFN_GELU_ERF, nullptr,
        [&](quant_tensor_tensor * c, const fusion_mtmd_layer &) {
            return apply_rope(c, pos_h, pos_w);
        });

    // projector
    quant_tensor_tensor * emb = inpL;
    emb = build_ffn(emb, model.mm_1_w, model.mm_1_b,
                    nullptr, nullptr,
                    model.mm_2_w, model.mm_2_b, FFN_GELU_ERF, -1);

    const int64_t proj = emb->ne[0];
    emb = quant_tensor_reshape_2d(ctx0, emb, proj * merge * merge, n_pos / (merge * merge));

    emb = build_ffn(emb, model.mm_merger_fc1_w, model.mm_merger_fc1_b,
                    nullptr, nullptr,
                    model.mm_merger_fc2_w, model.mm_merger_fc2_b, FFN_GELU_ERF, -1);

    quant_tensor_build_forward_expand(gf, emb);
    return gf;
}
