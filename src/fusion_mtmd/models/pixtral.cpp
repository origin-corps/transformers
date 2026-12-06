/*
 * Ported from tools/mtmd/models/pixtral.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_pixtral::build() {
    const int n_merge = hparams.n_merge;

    // 2D input positions
    quant_tensor_tensor * pos_h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_h, "pos_h");
    quant_tensor_set_input(pos_h);

    quant_tensor_tensor * pos_w = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_w, "pos_w");
    quant_tensor_set_input(pos_w);

    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        return build_rope_2d(ctx0, cur, pos_h, pos_w, hparams.rope_theta, true);
    };

    quant_tensor_tensor * inp = build_inp();
    quant_tensor_tensor * cur = build_vit(
                            inp, n_patches,
                            NORM_TYPE_RMS,
                            hparams.ffn_op,
                            nullptr, // no learned pos embd
                            add_pos);

    // mistral small 3.1 patch merger
    // ref: https://github.com/huggingface/transformers/blob/7a3e208892c06a5e278144eaf38c8599a42f53e7/src/transformers/models/mistral3/modeling_mistral3.py#L67
    if (model.mm_patch_merger_w) {
        QUANT_TENSOR_ASSERT(hparams.n_merge > 0);

        cur = quant_tensor_mul(ctx0, quant_tensor_rms_norm(ctx0, cur, eps), model.mm_input_norm_w);

        // reshape image tokens to 2D grid
        cur = quant_tensor_reshape_3d(ctx0, cur, n_embd, n_patches_x, n_patches_y);
        cur = quant_tensor_permute(ctx0, cur, 2, 0, 1, 3); // [x, y, n_embd]
        cur = quant_tensor_cont(ctx0, cur);

        // torch.nn.functional.unfold is just an im2col under the hood
        // we just need a dummy kernel to make it work
        quant_tensor_tensor * kernel = quant_tensor_view_3d(ctx0, cur, n_merge, n_merge, cur->ne[2], 0, 0, 0);
        cur = quant_tensor_im2col(ctx0, kernel, cur, n_merge, n_merge, 0, 0, 1, 1, true, inp->type);

        // project to n_embd
        cur = quant_tensor_reshape_2d(ctx0, cur, cur->ne[0], cur->ne[1] * cur->ne[2]);
        cur = build_mm(model.mm_patch_merger_w, cur);
    }

    // LlavaMultiModalProjector (always using GELU activation)
    {
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU,
            -1);
    }

    // arrangement of the [IMG_BREAK] token
    if (model.token_embd_img_break) {
        // not efficient, but works
        // the trick is to view the embeddings as a 3D tensor with shape [n_embd, n_patches_per_row, n_rows]
        // and then concatenate the [IMG_BREAK] token to the end of each row, aka n_patches_per_row dimension
        // after the concatenation, we have a tensor with shape [n_embd, n_patches_per_row + 1, n_rows]

        const int p_y             = n_patches_y / n_merge;
        const int p_x             = n_patches_x / n_merge;
        const int p_total         = p_x * p_y;
        const int n_embd_text     = cur->ne[0];
        const int n_tokens_output = p_total + p_y - 1; // one [IMG_BREAK] per row, except the last row

        quant_tensor_tensor * tmp = quant_tensor_reshape_3d(ctx0, cur, n_embd_text, p_x, p_y);
        quant_tensor_tensor * tok = quant_tensor_repeat_4d(ctx0, model.token_embd_img_break, n_embd_text, 1, p_y, 1);
        tmp = quant_tensor_concat(ctx0, tmp, tok, 1);
        cur = quant_tensor_view_2d(ctx0, tmp,
            n_embd_text, n_tokens_output,
            quant_tensor_row_size(tmp->type, n_embd_text), 0);
    }

    // build the graph
    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
