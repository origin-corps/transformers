/*
 * Ported from tools/mtmd/models/cogvlm.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_cogvlm::build() {
    QUANT_TENSOR_ASSERT(model.class_embedding != nullptr);
    QUANT_TENSOR_ASSERT(model.position_embeddings != nullptr);

    const int n_pos = n_patches + 1; // +1 for [CLS]

    // build input and concatenate class embedding
    quant_tensor_tensor * inp = build_inp();
    inp = quant_tensor_concat(ctx0, inp, model.class_embedding, 1);

    inp = quant_tensor_add(ctx0, inp, model.position_embeddings);
    cb(inp, "inp_pos", -1);

    quant_tensor_tensor * inpL = inp;

    for (int il = 0; il < n_layer; il++) {
        auto & layer = model.layers[il];
        quant_tensor_tensor * cur = inpL;

        cur = build_mm(layer.qkv_w, cur);

        cur = quant_tensor_add(ctx0, cur, layer.qkv_b);

        quant_tensor_tensor * Qcur = quant_tensor_view_3d(ctx0, cur, d_head, n_head, n_pos, d_head*sizeof(float),
            cur->nb[1], 0);
        quant_tensor_tensor * Kcur = quant_tensor_view_3d(ctx0, cur, d_head, n_head, n_pos, d_head*sizeof(float),
            cur->nb[1], n_embd * sizeof(float));
        quant_tensor_tensor * Vcur = quant_tensor_view_3d(ctx0, cur, d_head, n_head, n_pos, d_head*sizeof(float),
            cur->nb[1], 2 * n_embd * sizeof(float));

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        cur = build_attn(layer.o_w, layer.o_b,
            Qcur, Kcur, Vcur, nullptr, kq_scale, il);
        cb(cur, "attn_out", il);

        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);
        cb(cur, "attn_post_norm", il);

        cur = quant_tensor_add(ctx0, cur, inpL);
        inpL = cur;

        cur = build_ffn(cur,
            layer.ff_up_w, layer.ff_up_b,
            layer.ff_gate_w, layer.ff_gate_b,
            layer.ff_down_w, layer.ff_down_b,
            hparams.ffn_op, il);

        cb(cur, "ffn_out", il);

        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
        cb(cur, "ffn_post_norm", il);

        cur = quant_tensor_add(ctx0, cur, inpL);
        cb(cur, "layer_out", il);
        inpL = cur;

    }

    // remove CLS token (like build_meta4 does)
    quant_tensor_tensor * cur = quant_tensor_view_2d(ctx0, inpL,
        n_embd, n_patches,
        quant_tensor_row_size(inpL->type, n_embd), 0);

    // Multiply with mm_model_proj
    cur = build_mm(model.mm_model_proj, cur);

    // Apply layernorm, weight, bias
    cur = build_norm(cur, model.mm_post_fc_norm_w, model.mm_post_fc_norm_b, NORM_TYPE_NORMAL, 1e-5, -1);

    // Apply GELU
    cur = quant_tensor_gelu(ctx0, cur);

    // Branch 1: multiply with mm_h_to_4h_w
    quant_tensor_tensor * h_to_4h = build_mm(model.mm_h_to_4h_w, cur);

    // Branch 2: multiply with mm_gate_w
    quant_tensor_tensor * gate = build_mm(model.mm_gate_w, cur);

    // Apply silu
    gate = quant_tensor_swiglu_split(ctx0, gate, h_to_4h);

    // Apply mm_4h_to_h_w
    cur = build_mm(model.mm_4h_to_h_w, gate);

    // Concatenate with boi and eoi
    cur = quant_tensor_concat(ctx0, model.mm_boi, cur, 1);
    cur = quant_tensor_concat(ctx0, cur, model.mm_eoi, 1);

    // build the graph
    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
