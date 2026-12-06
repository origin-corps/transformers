/*
 * Ported from tools/mtmd/models/fish-s2-gen.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

#include <cmath>
#include <vector>

// one frame: backbone hidden + semantic code -> the codes of this frame + next backbone input
// fast AR row 0 is the backbone hidden, row p > 0 is the embedding of code p - 1 and picks code p (greedy, as the reference)
quant_tensor_cgraph * fusion_mtmd_graph_fish_s2_gen::build_fast_ar() {
    const int64_t n_cb      = model.gen_code_embd_w->ne[2];
    const int64_t n_embd_cb = model.gen_code_embd_w->ne[0];
    const int64_t n_embd    = model.gen_code_tok_embd_w->ne[0];
    const int64_t n_kv      = model.layers[0].k_w->ne[1];
    const int     n_layer   = (int) model.layers.size();

    quant_tensor_tensor * h = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_F32, n_mmproj_embd);
    quant_tensor_set_name(h, "inp_raw");
    quant_tensor_set_input(h);

    quant_tensor_tensor * inp_code0 = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, 1);
    quant_tensor_set_name(inp_code0, "inp_code0");
    quant_tensor_set_input(inp_code0);

    fusion_mtmd_graph_qwen3tts_gen::code_gen cg(*this, top_k, top_p);

    std::vector<quant_tensor_tensor *> k_cache(n_layer), v_cache(n_layer);
    for (int il = 0; il < n_layer; il++) {
        k_cache[il] = quant_tensor_fill(ctx0, quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, n_kv, n_cb), 0.0f);
        v_cache[il] = quant_tensor_fill(ctx0, quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, n_kv, n_cb), 0.0f);
    }

    quant_tensor_tensor * out_codes = cg.cache_set(quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_I32, 1, n_cb), 0, inp_code0);

    for (int p = 0; p < n_cb; p++) {
        quant_tensor_tensor * cur = h;
        if (p > 0) {
            quant_tensor_tensor * code = quant_tensor_view_1d(ctx0, out_codes, 1, (size_t) (p - 1) * out_codes->nb[1]);
            cur = quant_tensor_reshape_1d(ctx0, quant_tensor_get_rows(ctx0, model.gen_code_tok_embd_w, code), n_embd);
        }
        quant_tensor_tensor * kq_mask = cg.causal_mask_row(n_cb, p);
        quant_tensor_tensor * inp_pos = cg.const_i32(k_cache[0], (float) p);
        for (int il = 0; il < n_layer; il++) {
            cur = cg.layer_forward(cur, model.layers[il], inp_pos, kq_mask, k_cache[il], v_cache[il], n_cb, p, il);
        }
        if (p == 0) {
            continue; // only fills the KV
        }
        cur = quant_tensor_mul(ctx0, quant_tensor_rms_norm(ctx0, cur, hparams.eps), model.gen_code_norm_w);
        quant_tensor_tensor * logits = quant_tensor_mul_mat(ctx0, model.gen_code_head_w, cur);
        out_codes = cg.cache_set(out_codes, p, quant_tensor_argmax(ctx0, logits));
    }

    out_codes = quant_tensor_cont(ctx0, out_codes);
    quant_tensor_set_name(out_codes, "out_codes");
    quant_tensor_set_output(out_codes);
    quant_tensor_build_forward_expand(gf, out_codes);

    // backbone input of the next row: (E_lm[semantic] + sum of E_cb[g][code g]) / sqrt(n_cb + 1)
    quant_tensor_tensor * out_embd = quant_tensor_get_rows(ctx0, model.gen_code_out_embd_w, inp_code0);
    for (int64_t g = 0; g < n_cb; g++) {
        quant_tensor_tensor * table = quant_tensor_view_2d(ctx0, model.gen_code_embd_w, n_embd_cb, model.gen_code_embd_w->ne[1],
                                           model.gen_code_embd_w->nb[1], (size_t) g * model.gen_code_embd_w->nb[2]);
        quant_tensor_tensor * code  = quant_tensor_view_1d(ctx0, out_codes, 1, (size_t) g * out_codes->nb[1]);
        out_embd = quant_tensor_add(ctx0, out_embd, quant_tensor_get_rows(ctx0, table, code));
    }
    out_embd = quant_tensor_scale(ctx0, out_embd, 1.0f / sqrtf((float) (n_cb + 1)));
    cb(out_embd, "gen_audio_out", -1);
    quant_tensor_build_forward_expand(gf, out_embd);

    return gf;
}

quant_tensor_cgraph * fusion_mtmd_graph_fish_s2_gen::build() {
    return gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV ? build_codec() : build_fast_ar();
}
