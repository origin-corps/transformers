/*
 * Ported from tools/mtmd/models/siglip.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_siglip::build() {
    quant_tensor_tensor * inp = build_inp();

    quant_tensor_tensor * learned_pos_embd = model.position_embeddings;
    if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_LFM2 || proj_type == FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_V || proj_type == FUSION_MTMD_PROJECTOR_TYPE_PHI4) {
        learned_pos_embd = resize_position_embeddings();
    }

    quant_tensor_tensor * cur = build_vit(
                            inp, n_patches,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            learned_pos_embd,
                            nullptr);

    if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_GEMMA3) {
        const int batch_size = 1;
        QUANT_TENSOR_ASSERT(n_patches_x == n_patches_y);
        const int patches_per_image = n_patches_x;
        const int kernel_size = hparams.n_merge;

        cur = quant_tensor_transpose(ctx0, cur);
        cur = quant_tensor_cont_4d(ctx0, cur, patches_per_image, patches_per_image, n_embd, batch_size);

        // doing a pool2d to reduce the number of output tokens
        cur = quant_tensor_pool_2d(ctx0, cur, QUANT_TENSOR_OP_POOL_AVG, kernel_size, kernel_size, kernel_size, kernel_size, 0, 0);
        cur = quant_tensor_reshape_3d(ctx0, cur, cur->ne[0] * cur->ne[0], n_embd, batch_size);
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));

        // apply norm before projection
        cur = quant_tensor_rms_norm(ctx0, cur, eps);
        cur = quant_tensor_mul(ctx0, cur, model.mm_soft_emb_norm_w);

        // apply projection
        cur = quant_tensor_mul_mat(ctx0,
            quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, model.mm_input_proj_w)),
            cur);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_IDEFICS3) {
        // pixel_shuffle
        // https://github.com/huggingface/transformers/blob/0a950e0bbe1ed58d5401a6b547af19f15f0c195e/src/transformers/models/idefics3/modeling_idefics3.py#L578
        const int scale_factor = model.hparams.n_merge;
        cur = build_patch_merge_permute(cur, scale_factor);
        cur = build_mm(model.mm_fc_w, cur);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_COHERE2V) {
        // tiles are square, so the pixel shuffle is the same as Idefics3
        cur = build_patch_merge_permute(cur, model.hparams.n_merge);
        cur = build_mm(model.mm_1_w, cur);
        cur = quant_tensor_add(ctx0, cur, model.mm_1_b);
        // linear_1 output is [x, gate], HF computes silu(gate) * x
        cur = quant_tensor_swiglu_swapped(ctx0, cur);
        cur = build_mm(model.mm_2_w, cur);
        cur = quant_tensor_add(ctx0, cur, model.mm_2_b);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_LFM2 || proj_type == FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_V) {
        // pixel unshuffle block
        const int scale_factor = model.hparams.n_merge;
        cur = build_patch_merge_permute(cur, scale_factor);

        // projection, in LFM2-VL input norm is optional
        if (model.mm_input_norm_w) {
            cur = quant_tensor_norm(ctx0, cur, 1e-5); // default nn.LayerNorm
            cur = quant_tensor_mul(ctx0, cur, model.mm_input_norm_w);
        }

        if (model.mm_input_norm_b) {
            cur = quant_tensor_add(ctx0, cur, model.mm_input_norm_b);
        }

        // d1-omni uses the exact gelu in the projector
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            proj_type == FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_V ? FFN_GELU_ERF : FFN_GELU,
            -1);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_JANUS_PRO) {
        cur = build_ffn(cur,
            model.mm_0_w, model.mm_0_b,
            nullptr, nullptr,
            model.mm_1_w, model.mm_1_b,
            hparams.ffn_op,
            -1);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_PHI4) {
        cur = build_ffn(cur,
            model.mm_0_w, model.mm_0_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU,
            -1);

    } else {
        QUANT_TENSOR_ABORT("SigLIP: Unsupported projector type");
    }

    // build the graph
    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
