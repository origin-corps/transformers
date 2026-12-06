/*
 * Ported from tools/mtmd/models/llama4.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_meta4::build() {
    QUANT_TENSOR_ASSERT(model.class_embedding != nullptr);
    QUANT_TENSOR_ASSERT(model.position_embeddings != nullptr);

    const int n_pos = n_patches + 1; // +1 for [CLS]

    // 2D input positions
    quant_tensor_tensor * pos_h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(pos_h, "pos_h");
    quant_tensor_set_input(pos_h);

    quant_tensor_tensor * pos_w = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(pos_w, "pos_w");
    quant_tensor_set_input(pos_w);

    quant_tensor_tensor * inp = build_inp_raw();

    // Meta4UnfoldConvolution
    {
        quant_tensor_tensor * kernel = quant_tensor_reshape_4d(ctx0, model.patch_embeddings_0,
                                                patch_size, patch_size, 3, n_embd);
        inp = quant_tensor_im2col(ctx0, kernel, inp, patch_size, patch_size, 0, 0, 1, 1, true, inp->type);
        inp = build_mm(model.patch_embeddings_0, inp);
        inp = quant_tensor_reshape_2d(ctx0, inp, n_embd, n_patches);
        cb(inp, "patch_conv", -1);
    }

    // add CLS token
    inp = quant_tensor_concat(ctx0, inp, model.class_embedding, 1);

    // build ViT with 2D position embeddings
    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        // first half is X axis and second half is Y axis
        // ref: https://github.com/huggingface/transformers/blob/40a493c7ed4f19f08eadb0639cf26d49bfa5e180/src/transformers/models/meta4/modeling_meta4.py#L1312
        // ref: https://github.com/Blaizzy/mlx-vlm/blob/a57156aa87b33cca6e5ee6cfc14dd4ef8f611be6/mlx_vlm/models/meta4/vision.py#L441
        return build_rope_2d(ctx0, cur, pos_w, pos_h, hparams.rope_theta, false);
    };
    quant_tensor_tensor * cur = build_vit(
                            inp, n_pos,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            model.position_embeddings,
                            add_pos);

    // remove CLS token
    cur = quant_tensor_view_2d(ctx0, cur,
        n_embd, n_patches,
        quant_tensor_row_size(cur->type, n_embd), 0);

    // pixel shuffle
    // based on Meta4VisionPixelShuffleMLP
    // https://github.com/huggingface/transformers/blob/2932f318a20d9e54cc7aea052e040164d85de7d6/src/transformers/models/meta4/modeling_meta4.py#L1151
    {
        const int scale_factor = model.hparams.n_merge;
        const int bsz = 1; // batch size, always 1 for now since we don't support batching
        QUANT_TENSOR_ASSERT(scale_factor > 0);
        QUANT_TENSOR_ASSERT(n_patches_x == n_patches_y); // meta4 only supports square images
        cur = quant_tensor_reshape_4d(ctx0, cur,
            n_embd * scale_factor,
            n_patches_x / scale_factor,
            n_patches_y,
            bsz);
        cur = quant_tensor_permute(ctx0, cur, 0, 2, 1, 3);
        cur = quant_tensor_cont_4d(ctx0, cur,
            n_embd * scale_factor * scale_factor,
            n_patches_x / scale_factor,
            n_patches_y / scale_factor,
            bsz);
        //cur = quant_tensor_permute(ctx0, cur, 0, 2, 1, 3);
        // flatten to 2D
        cur = quant_tensor_cont_2d(ctx0, cur,
            n_embd * scale_factor * scale_factor,
            n_patches / scale_factor / scale_factor);
        cb(cur, "pixel_shuffle", -1);
    }

    // based on Meta4VisionMLP2 (always uses GELU activation, no bias)
    {
        cur = build_mm(model.mm_model_mlp_1_w, cur);
        cur = quant_tensor_gelu(ctx0, cur);
        cur = build_mm(model.mm_model_mlp_2_w, cur);
        cur = quant_tensor_gelu(ctx0, cur);
        cb(cur, "adapter_mlp", -1);
    }

    // Meta4MultiModalProjector
    cur = build_mm(model.mm_model_proj, cur);
    cb(cur, "projected", -1);

    // build the graph
    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
