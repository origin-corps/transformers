/*
 * Ported from tools/mtmd/models/kimik25.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"
#include <cstring>
#include <cmath>

// note: this is similar to fusion_mtmd_graph::resize_position_embeddings, major difference is having
// the w/h in ne[1] and ne[2] instead of assuming with sqrt. Could try storing the tensor in 2D instead
// with a w*h? Also the permute is a bit different at (2, 1, 0, 3) instead of (2, 0, 1, 3).
quant_tensor_tensor * fusion_mtmd_graph_kimik25::resize_position_embeddings_3d(uint32_t interpolation_mode) {
    quant_tensor_tensor * pos_embd = model.position_embeddings;
    const int height       = img.ny() / patch_size;
    const int width        = img.nx() / patch_size;
    const uint32_t mode    = interpolation_mode;

    QUANT_TENSOR_ASSERT(pos_embd);

    const int64_t stored_c = pos_embd->ne[0];  // C = 1152
    const int64_t orig_w = pos_embd->ne[1];    // W = 64
    const int64_t orig_h = pos_embd->ne[2];    // H = 64

    QUANT_TENSOR_ASSERT(stored_c == n_embd);

    if (height == (int)orig_h && width == (int)orig_w) {
        // No interpolation needed, just flatten to [C, H*W]
        return quant_tensor_cont_2d(ctx0, pos_embd, n_embd, width * height);
    }

    pos_embd = quant_tensor_permute(ctx0, pos_embd, 2, 1, 0, 3);
    pos_embd = quant_tensor_interpolate(ctx0, pos_embd, height, width, n_embd, 1, mode);
    pos_embd = quant_tensor_permute(ctx0, pos_embd, 2, 1, 0, 3);
    pos_embd = quant_tensor_cont_2d(ctx0, pos_embd, n_embd, width * height);
    return pos_embd;
}

quant_tensor_cgraph * fusion_mtmd_graph_kimik25::build() {
    quant_tensor_tensor * pos_h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_h, "pos_h");
    quant_tensor_set_input(pos_h);

    quant_tensor_tensor * pos_w = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_w, "pos_w");
    quant_tensor_set_input(pos_w);

    const bool is_k31 = proj_type == FUSION_MTMD_PROJECTOR_TYPE_KIMIK31;

    quant_tensor_tensor * learned_pos_embd = resize_position_embeddings_3d(is_k31 ? QUANT_TENSOR_SCALE_MODE_BILINEAR : QUANT_TENSOR_SCALE_MODE_BICUBIC);

    // Kimi-K2.5 uses interleaved 2D RoPE pattern natively, but
    // Q / K are permuted during conversion to use split format.
    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        cur = build_rope_2d(ctx0, cur, pos_w, pos_h, hparams.rope_theta, false);
        return cur;
    };

    quant_tensor_tensor * inp = build_inp();

    // I don't know why, but doing this in the build_vit lead to the quant_tensor_add not occurring?
    // Doing it manually here does work.
    inp = quant_tensor_add(ctx0, inp, learned_pos_embd);

    quant_tensor_tensor * cur = build_vit(
                            inp, n_patches,
                            is_k31 ? NORM_TYPE_RMS : NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            nullptr,
                            add_pos);

    cb(cur, "vit_out", -1);

    if (is_k31) {
        // patchmergerv2: no pre-norm, RMS norm after the MLP
        cur = build_patch_merge_permute(cur, hparams.n_merge);
        cur = build_ffn(cur,
            model.mm_1_w, nullptr,
            nullptr, nullptr,
            model.mm_2_w, nullptr,
            FFN_GELU_ERF,
            -1);
        cur = build_norm(cur, model.mm_post_norm_w, nullptr, NORM_TYPE_RMS, 1e-5f, -1);
        cb(cur, "proj_out", -1);
    } else {
        // patch_merger
        const int scale_factor = model.hparams.n_merge;
        cur = build_patch_merge_permute(cur, scale_factor);

        // projection norm
        int proj_inp_dim = cur->ne[0];
        int n_merged_patches = cur->ne[1];
        cur = quant_tensor_view_2d(ctx0, cur,
            n_embd, n_merged_patches * scale_factor * scale_factor,
            quant_tensor_row_size(cur->type, n_embd), 0);
        cur = quant_tensor_norm(ctx0, cur, hparams.eps);
        cur = quant_tensor_mul(ctx0, cur, model.mm_input_norm_w);
        cur = quant_tensor_add(ctx0, cur, model.mm_input_norm_b);
        cur = quant_tensor_view_2d(ctx0, cur,
            proj_inp_dim, n_merged_patches,
            quant_tensor_row_size(cur->type, proj_inp_dim), 0);
        cb(cur, "proj_inp_normed", -1);

        // projection mlp
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF,
            -1);

        cb(cur, "proj_out", -1);
    }

    // build the graph
    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
