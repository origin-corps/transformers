/*
 * Ported from tools/mtmd/models/yue2-gen.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_yue2_gen::build() {
    const auto & y = model.yue2;

    if (gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN || gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT) {
        const bool is_in = gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN;
        quant_tensor_tensor * w = is_in ? y.inp_w : y.out_w;
        quant_tensor_tensor * b = is_in ? y.inp_b : y.out_b;
        quant_tensor_tensor * cur = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, w->ne[0], n_rows);
        quant_tensor_set_name(cur, "inp_feats");
        quant_tensor_set_input(cur);
        cur = quant_tensor_add(ctx0, build_mm(w, cur), b);
        quant_tensor_set_name(cur, "out_feats");
        quant_tensor_set_output(cur);
        quant_tensor_build_forward_expand(gf, cur);
        return gf;
    }

    QUANT_TENSOR_ASSERT(gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV);

    quant_tensor_tensor * inp = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, n_latent, n_rows);
    quant_tensor_set_name(inp, "inp_feats");
    quant_tensor_set_input(inp);

    quant_tensor_tensor * x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp)); // [T, n_latent]
    x = build_snake_vae(x, model.snake_vae); // [T, n_channels]

    x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x)); // interleaved
    quant_tensor_set_name(x, "out_audio");
    quant_tensor_set_output(x);
    quant_tensor_build_forward_expand(gf, x);
    return gf;
}
