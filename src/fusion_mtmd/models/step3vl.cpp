/*
 * Ported from tools/mtmd/models/step3vl.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_step3vl::build() {
    QUANT_TENSOR_ASSERT(model.class_embedding == nullptr);
    QUANT_TENSOR_ASSERT(model.patch_embeddings_0 != nullptr);
    QUANT_TENSOR_ASSERT(model.position_embeddings != nullptr);

    norm_type norm_t = NORM_TYPE_NORMAL;

    quant_tensor_tensor * pos_h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_h, "pos_h");
    quant_tensor_set_input(pos_h);

    quant_tensor_tensor * pos_w = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_w, "pos_w");
    quant_tensor_set_input(pos_w);

    quant_tensor_tensor * inp = build_inp();
    quant_tensor_tensor * learned_pos_embd = resize_position_embeddings();

    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        return build_rope_2d(ctx0, cur, pos_w, pos_h, hparams.rope_theta, false);
    };

    auto add_spatial_bias = [&](quant_tensor_tensor * cur, quant_tensor_tensor * bias) {
        if (bias == nullptr) {
            return cur;
        }

        const int64_t width    = cur->ne[0];
        const int64_t height   = cur->ne[1];
        const int64_t channels = cur->ne[2];

        cur = quant_tensor_reshape_2d(ctx0, cur, width * height, channels);
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cur = quant_tensor_add(ctx0, cur, bias);
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cur = quant_tensor_reshape_3d(ctx0, cur, width, height, channels);

        return cur;
    };

    quant_tensor_tensor * cur = build_vit(
        inp,
        n_patches,
        norm_t,
        hparams.ffn_op,
        learned_pos_embd,
        add_pos);
    cb(cur, "vit_out", -1);

    // [n_embd, n_patches] -> [w, h, n_embd] for spatial downsampling convolutions.
    cur = quant_tensor_permute(ctx0, cur, 1, 0, 2, 3);
    cur = quant_tensor_cont_3d(ctx0, cur, n_patches_x, n_patches_y, n_embd);

    // First downsampler: Conv2d(1536 -> 3072, k=3, s=2, p=1)
    cur = quant_tensor_conv_2d(ctx0, model.mm_0_w, cur, 2, 2, 1, 1, 1, 1);
    cur = add_spatial_bias(cur, model.mm_0_b);
    cb(cur, "downsample_0", -1);

    // Second downsampler: Conv2d(3072 -> 6144, k=3, s=2, p=1)
    cur = quant_tensor_conv_2d(ctx0, model.mm_1_w, cur, 2, 2, 1, 1, 1, 1);
    cur = add_spatial_bias(cur, model.mm_1_b);
    cb(cur, "downsample_1", -1);

    // [w, h, c] -> [c, w*h]
    {
        const int64_t w = cur->ne[0];
        const int64_t h = cur->ne[1];
        cur = quant_tensor_reshape_3d(ctx0, cur, w * h, cur->ne[2], cur->ne[3]);
        cur = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, cur, 1, 0, 2, 3));
    }
    cb(cur, "downsample_flatten", -1);

    // Final projector: Linear(6144 -> projection_dim)
    cur = quant_tensor_mul_mat(ctx0, model.mm_model_proj, cur);
    cb(cur, "projector_out", -1);

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}
