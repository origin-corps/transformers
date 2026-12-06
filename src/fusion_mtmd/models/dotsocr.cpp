/*
 * Ported from tools/mtmd/models/dotsocr.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_dotsocr::build() {
    const int n_pos            = n_patches;
    const int num_position_ids = n_pos * 4; // m-rope requires 4 dim per position

    // note: similar to PaddleOCR
    int mrope_sections[4] = {d_head/4, d_head/4, d_head/4, d_head/4};

    quant_tensor_tensor * positions = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, num_position_ids);
    quant_tensor_set_name(positions, "positions");
    quant_tensor_set_input(positions);

    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        return quant_tensor_rope_multi(
                    ctx0, cur, positions, nullptr,
                    d_head/2, mrope_sections, QUANT_TENSOR_ROPE_TYPE_VISION,
                    32768, 10000, 1, 0, 1, 32, 1);
    };

    quant_tensor_tensor * inp = build_inp();
    quant_tensor_tensor * cur = build_vit(
                            inp, n_patches,
                            NORM_TYPE_RMS,
                            hparams.ffn_op,
                            nullptr,
                            add_pos);

    cb(cur, "vit_out", -1);

    // dots.ocr patch merger + projector
    {
        QUANT_TENSOR_ASSERT(hparams.n_merge > 0);
        cur = build_norm(cur, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, 1e-6, -1);
        cur = build_patch_merge_permute(cur, hparams.n_merge);
        cb(cur, "after_patch_merger", -1);
        cur = build_ffn(cur,
            model.mm_0_w, model.mm_0_b,
            nullptr, nullptr, // no gate
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF, -1); // nn.GELU() defaults to exact erf-based GELU
        cb(cur, "after_projector", -1);
    }

    // build the graph
    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
