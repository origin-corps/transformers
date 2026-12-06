/*
 * Ported from tools/mtmd/models/hy-v4.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_hy_v4::build() {
    const int merge = hparams.n_merge;
    const int pw    = n_patches_x;
    const int ph    = n_patches_y;

    // filled on CPU by fusion_mtmd_subcontext::encode(), same as hunyuanvl
    quant_tensor_tensor * pos_embd = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, n_embd, ph * pw);
    quant_tensor_set_name(pos_embd, "hunyuanvl_pos_embd");
    quant_tensor_set_input(pos_embd);

    quant_tensor_tensor * inp = build_inp();
    quant_tensor_tensor * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, hparams.ffn_op, pos_embd, nullptr);

    cur = build_norm(cur, model.mm_pre_norm_w, nullptr, NORM_TYPE_RMS, eps, -1);

    // [C, W*H] -> [W, H, C] for conv2d
    cur = quant_tensor_reshape_3d(ctx0, cur, n_embd, pw, ph);
    cur = quant_tensor_permute(ctx0, cur, 2, 0, 1, 3);
    cur = quant_tensor_cont(ctx0, cur);

    cur = quant_tensor_conv_2d(ctx0, model.mm_0_w, cur, merge, merge, 0, 0, 1, 1);
    cur = quant_tensor_add(ctx0, cur, quant_tensor_reshape_3d(ctx0, model.mm_0_b, 1, 1, model.mm_0_b->ne[0]));
    cur = quant_tensor_gelu_erf(ctx0, cur);
    cur = quant_tensor_conv_2d(ctx0, model.mm_1_w, cur, 1, 1, 0, 0, 1, 1);
    cur = quant_tensor_add(ctx0, cur, quant_tensor_reshape_3d(ctx0, model.mm_1_b, 1, 1, model.mm_1_b->ne[0]));

    const int ow   = pw / merge;
    const int oh   = ph / merge;
    const int idim = (int)cur->ne[2];

    quant_tensor_tensor * nl = quant_tensor_reshape_4d(ctx0, model.image_newline, 1, 1, idim, 1);
    nl = quant_tensor_repeat_4d(ctx0, nl, 1, oh, idim, 1);
    cur = quant_tensor_concat(ctx0, cur, nl, 0);

    // [OW+1, OH, OC] -> [OC, (OW+1)*OH]
    cur = quant_tensor_permute(ctx0, cur, 1, 2, 0, 3);
    cur = quant_tensor_cont_2d(ctx0, cur, idim, (ow + 1) * oh);

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}
