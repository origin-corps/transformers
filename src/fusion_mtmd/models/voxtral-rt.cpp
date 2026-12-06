/*
 * Ported from tools/mtmd/models/voxtral-rt.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// the input holds 2 context mel frames followed by the new frames, so the causal conv stem
// sees the same left context as on the full spectrogram
quant_tensor_cgraph * fusion_mtmd_graph_voxtral_rt::build() {
    const int n_frames_in = img.nx();
    const int n_new       = (n_frames_in - 2) / 2; // encoder frames, the conv stem has stride 2
    const int n_window    = hparams.attn_window_size;
    const int stack       = hparams.proj_stack_factor;
    const int n_embd_kv   = n_head_kv * d_head;
    const int n_ctx       = state ? state->n_ctx : n_window + n_new;

    QUANT_TENSOR_ASSERT(n_window > 0 && stack > 0);
    QUANT_TENSOR_ASSERT(n_new > 0 && n_new % stack == 0);
    QUANT_TENSOR_ASSERT(n_new <= n_ctx - n_window);

    quant_tensor_tensor * inp = build_inp_raw(1); // [n_frames_in, n_mel]

    quant_tensor_tensor * stem_tail = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 1, n_embd);
    quant_tensor_set_name(stem_tail, "inp_stem_tail");
    quant_tensor_set_input(stem_tail);

    quant_tensor_tensor * pos = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_new);
    quant_tensor_set_name(pos, "inp_pos");
    quant_tensor_set_input(pos);

    quant_tensor_tensor * kv_idx = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I64, n_new);
    quant_tensor_set_name(kv_idx, "inp_kv_idx");
    quant_tensor_set_input(kv_idx);

    quant_tensor_tensor * kq_mask = build_inp_attn_mask(n_ctx, n_new);

    // causal conv stem
    quant_tensor_tensor * cur = quant_tensor_conv_1d(ctx0, model.conv1d_1_w, inp, 1, 0, 1);
    cur = quant_tensor_add(ctx0, cur, model.conv1d_1_b);
    cur = quant_tensor_gelu_erf(ctx0, cur); // [2*n_new, n_embd]

    // the last frame is the left context of the second conv on the next call
    quant_tensor_tensor * tail = quant_tensor_view_2d(ctx0, cur, 1, n_embd, cur->nb[1], (2*n_new - 1) * quant_tensor_element_size(cur));
    tail = quant_tensor_cont(ctx0, tail);
    quant_tensor_set_name(tail, "out_stem_tail");
    quant_tensor_set_output(tail);
    quant_tensor_build_forward_expand(gf, tail);

    cur = quant_tensor_concat(ctx0, stem_tail, cur, 0); // [2*n_new + 1, n_embd]
    cur = quant_tensor_conv_1d(ctx0, model.conv1d_2_w, cur, 2, 0, 1);
    cur = quant_tensor_add(ctx0, cur, model.conv1d_2_b);
    cur = quant_tensor_gelu_erf(ctx0, cur); // [n_new, n_embd]
    cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur)); // [n_embd, n_new]
    cb(cur, "after_conv1d", -1);

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];

        quant_tensor_tensor * x = build_norm(cur, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);

        quant_tensor_tensor * q = quant_tensor_add(ctx0, build_mm(layer.q_w, x), layer.q_b);
        quant_tensor_tensor * k = build_mm(layer.k_w, x);
        quant_tensor_tensor * v = quant_tensor_add(ctx0, build_mm(layer.v_w, x), layer.v_b);

        q = quant_tensor_reshape_3d(ctx0, q, d_head, n_head,    n_new);
        k = quant_tensor_reshape_3d(ctx0, k, d_head, n_head_kv, n_new);

        // interleaved rope on absolute frame positions
        q = quant_tensor_rope_ext(ctx0, q, pos, nullptr, d_head, QUANT_TENSOR_ROPE_TYPE_NORMAL, 0, hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = quant_tensor_rope_ext(ctx0, k, pos, nullptr, d_head, QUANT_TENSOR_ROPE_TYPE_NORMAL, 0, hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        cb(q, "q", il);
        cb(k, "k", il);
        cb(v, "v", il);

        quant_tensor_tensor * k_cache;
        quant_tensor_tensor * v_cache;
        if (state) {
            k_cache = state->k[il];
            v_cache = state->v[il];
        } else {
            k_cache = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F16, n_embd_kv, n_ctx);
            v_cache = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F16, n_embd_kv, n_ctx);
            quant_tensor_set_input(k_cache);
            quant_tensor_set_input(v_cache);
        }

        // write the new frames into the ring, the mask selects the window out of the whole ring
        quant_tensor_build_forward_expand(gf, quant_tensor_set_rows(ctx0, k_cache, quant_tensor_reshape_2d(ctx0, k, n_embd_kv, n_new), kv_idx));
        quant_tensor_build_forward_expand(gf, quant_tensor_set_rows(ctx0, v_cache, v, kv_idx));

        quant_tensor_tensor * k_all = quant_tensor_reshape_3d(ctx0, k_cache, d_head, n_head_kv, n_ctx);
        quant_tensor_tensor * v_all = quant_tensor_reshape_3d(ctx0, v_cache, d_head, n_head_kv, n_ctx);

        x = build_attn(layer.o_w, layer.o_b, q, k_all, v_all, kq_mask, kq_scale, il);
        cur = quant_tensor_add(ctx0, cur, x);

        x = build_norm(cur, layer.ln_2_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = build_ffn(x, layer.ff_up_w, nullptr, layer.ff_gate_w, nullptr, layer.ff_down_w, layer.ff_down_b, hparams.ffn_op, il);
        cur = quant_tensor_add(ctx0, cur, x);
        cb(cur, "layer_out", il);
    }

    cur = build_norm(cur, model.post_ln_w, nullptr, NORM_TYPE_RMS, eps, -1);
    cb(cur, "after_transformer", -1);

    cur = build_stack(cur, stack, n_embd);
    cur = build_mm(model.mm_1_w, cur);
    cur = quant_tensor_gelu_erf(ctx0, cur);
    cur = build_mm(model.mm_2_w, cur);
    cb(cur, "projected", -1);

    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
