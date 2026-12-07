/*
 * Ported from tools/mtmd/models/ling3vl.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_ling3vl::build() {
    // same vision tower as qwen3vl, but the merger is norm-only (no fc1/fc2) and
    // the projector MLP lives at the top level (mm.0 / mm.2)
    QUANT_TENSOR_ASSERT(model.class_embedding == nullptr);
    QUANT_TENSOR_ASSERT(model.mm_input_norm_w != nullptr); // merger norm (pre spatial merge)

    const int batch_size = 1;
    const int n_pos      = n_patches;

    norm_type norm_t = NORM_TYPE_NORMAL;

    // vision M-RoPE, same layout as qwen3vl: [row, col, row, col] quarters
    int mrope_sections[4] = {d_head/4, d_head/4, d_head/4, d_head/4};

    quant_tensor_tensor * inp = build_inp_temporal_merge();

    // spatial merge
    {
        inp = quant_tensor_permute(ctx0, inp, 1, 2, 0, 3);  // [w, h, c, b] -> [c, w, h, b]
        inp = quant_tensor_cont_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, n_patches_y, batch_size);
        inp = quant_tensor_reshape_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, 2, batch_size * (n_patches_y / 2));
        inp = quant_tensor_permute(ctx0, inp, 0, 2, 1, 3);
        inp = quant_tensor_cont_3d(
            ctx0, inp,
            n_embd, n_patches_x * n_patches_y, batch_size);
    }

    // add patch bias
    if (model.patch_bias != nullptr) {
        inp = quant_tensor_add(ctx0, inp, model.patch_bias);
        cb(inp, "patch_bias", -1);
    }

    // calculate absolute position embedding and apply
    quant_tensor_tensor * learned_pos_embd = resize_position_embeddings(static_cast<uint32_t>(QUANT_TENSOR_SCALE_MODE_BILINEAR) | static_cast<uint32_t>(QUANT_TENSOR_SCALE_FLAG_ALIGN_CORNERS));
    learned_pos_embd = quant_tensor_cont_4d(
        ctx0, learned_pos_embd,
        n_embd * 2, n_patches_x / 2, n_patches_y, batch_size);
    learned_pos_embd = quant_tensor_reshape_4d(
        ctx0, learned_pos_embd,
        n_embd * 2, n_patches_x / 2, 2, batch_size * (n_patches_y / 2));
    learned_pos_embd = quant_tensor_permute(ctx0, learned_pos_embd, 0, 2, 1, 3);
    learned_pos_embd = quant_tensor_cont_3d(
        ctx0, learned_pos_embd,
        n_embd, n_patches_x * n_patches_y, batch_size);

    const int num_position_ids = n_pos * 4; // m-rope requires 4 dim per position
    quant_tensor_tensor * positions = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, num_position_ids);
    quant_tensor_set_name(positions, "positions");
    quant_tensor_set_input(positions);

    quant_tensor_tensor * inpL = build_vit(
        inp, n_pos, norm_t, hparams.ffn_op, learned_pos_embd,
        [&](quant_tensor_tensor * c, const fusion_mtmd_layer &) {
            return quant_tensor_rope_multi(
                ctx0, c, positions, nullptr,
                d_head/2, mrope_sections, QUANT_TENSOR_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        });

    // multimodal projection (linear_proj MLP over the merged patches)
    quant_tensor_tensor * embeddings = inpL;

    // per-patch merger norm, applied post-blocks before the 2x2 merge
    // (merger.norm, LayerNorm over n_embd)
    embeddings = build_norm(embeddings, model.mm_input_norm_w, model.mm_input_norm_b, norm_t, eps, -1);
    cb(embeddings, "merger_norm", -1);

    embeddings = quant_tensor_reshape_3d(ctx0, embeddings, n_embd * 4, n_pos / 4, batch_size);

    embeddings = build_ffn(embeddings,
        model.mm_0_w, model.mm_0_b,
        nullptr, nullptr,
        model.mm_1_w, model.mm_1_b,
        ffn_op_type::FFN_GELU, -1);

    // build the graph
    quant_tensor_build_forward_expand(gf, embeddings);

    return gf;
}
