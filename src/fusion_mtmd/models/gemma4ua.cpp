/*
 * Ported from tools/mtmd/models/gemma4ua.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"
#include <cmath>

quant_tensor_cgraph * fusion_mtmd_graph_gemma4ua::build() {
    quant_tensor_tensor * inp = build_inp_raw(1);

    auto cur = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, inp, 1, 0, 2, 3));

    // Gemma4UnifiedMultimodalEmbedder
    {
        // embedding_pre_projection_norm
        cur = quant_tensor_rms_norm(ctx0, cur, hparams.eps);
        cur = build_mm(model.mm_input_proj_w, cur);
        cb(cur, "projected", -1);
    }

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}
