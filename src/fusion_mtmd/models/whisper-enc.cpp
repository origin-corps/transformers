/*
 * Ported from tools/mtmd/models/whisper-enc.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_whisper_enc::build() {
    const int n_frames = img.nx();
    const int n_pos    = (n_frames + 1) / 2; // stride-2 conv1d with padding 1
    QUANT_TENSOR_ASSERT(model.position_embeddings->ne[1] >= n_pos);

    quant_tensor_tensor * inp = build_inp_raw(1);

    // conv1d block
    {
        // convolution + gelu
        quant_tensor_tensor * cur = quant_tensor_conv_1d_ph(ctx0, model.conv1d_1_w, inp, 1, 1);
        cur = quant_tensor_add(ctx0, cur, model.conv1d_1_b);

        cur = quant_tensor_gelu_erf(ctx0, cur);

        cur = quant_tensor_conv_1d_ph(ctx0, model.conv1d_2_w, cur, 2, 1);
        cur = quant_tensor_add(ctx0, cur, model.conv1d_2_b);

        cur = quant_tensor_gelu_erf(ctx0, cur);
        // transpose
        inp = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cb(inp, "after_conv1d", -1);
    }

    // sanity check (only check one layer, but it should be the same for all)
    QUANT_TENSOR_ASSERT(model.layers[0].ln_1_w && model.layers[0].ln_1_b);
    QUANT_TENSOR_ASSERT(model.layers[0].ln_2_w && model.layers[0].ln_2_b);
    QUANT_TENSOR_ASSERT(model.layers[0].q_b);
    QUANT_TENSOR_ASSERT(model.layers[0].v_b);
    QUANT_TENSOR_ASSERT(!model.layers[0].k_b); // no bias for k

    quant_tensor_tensor * pos_embd_selected = quant_tensor_view_2d(
        ctx0, model.position_embeddings,
        model.position_embeddings->ne[0], n_pos,
        model.position_embeddings->nb[1], 0
    );
    quant_tensor_tensor * cur = build_vit(
                            inp, n_pos,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            pos_embd_selected,
                            nullptr);

    cb(cur, "after_transformer", -1);

    if (model.audio_has_stack_frames()) {
        // StackAudioFrames
        // https://huggingface.co/fixie-ai/ultravox-v0_5-fusion_mtmd_text-3_2-1b/blob/main/ultravox_model.py
        cur = build_stack(cur, hparams.proj_stack_factor, n_embd);
        cb(cur, "after_stacked", -1);
    }

    if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_ULTRAVOX) {
        // UltravoxProjector
        // pre-norm
        cur = quant_tensor_rms_norm(ctx0, cur, 1e-6);
        cur = quant_tensor_mul(ctx0, cur, model.mm_norm_pre_w);

        // ffn in
        cur = build_mm(model.mm_1_w, cur);

        // swiglu
        // see SwiGLU in ultravox_model.py, the second half passed through is silu, not the first half
        cur = quant_tensor_swiglu_swapped(ctx0, cur);

        // mid-norm
        cur = quant_tensor_rms_norm(ctx0, cur, 1e-6);
        cur = quant_tensor_mul(ctx0, cur, model.mm_norm_mid_w);

        // ffn out
        cur = build_mm(model.mm_2_w, cur);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_QWEN2A) {
        // projector
        cur = build_mm(model.mm_fc_w, cur);
        cur = quant_tensor_add(ctx0, cur, model.mm_fc_b);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_HIGGS_AUDIO) {
        // depthwise conv (k=3, s=2, p=1) over time, then linear-relu-linear
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cur = quant_tensor_conv_1d_dw(ctx0, model.downsample_conv_w, cur, 2, 1, 1);
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cur = quant_tensor_add(ctx0, cur, model.downsample_conv_b);

        cur = build_mm(model.mm_1_w, cur);
        cur = quant_tensor_add(ctx0, cur, model.mm_1_b);
        cur = quant_tensor_relu(ctx0, cur);
        cur = build_mm(model.mm_2_w, cur);
        cur = quant_tensor_add(ctx0, cur, model.mm_2_b);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL) {
        // projector
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF,
            -1);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_MUSIC_FLAMINGO) {
        // projector
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF,
            -1);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_MERALION) {
        // stack (above) -> ln -> linear0+silu -> GLU -> out
        cur = quant_tensor_norm(ctx0, cur, hparams.eps);
        cur = quant_tensor_mul(ctx0, cur, model.mm_norm_pre_w);
        cur = quant_tensor_add(ctx0, cur, model.mm_norm_pre_b);

        cur = quant_tensor_mul_mat(ctx0, model.mm_0_w, cur);
        cur = quant_tensor_add(ctx0, cur, model.mm_0_b);
        cur = quant_tensor_silu(ctx0, cur);

        quant_tensor_tensor * gate = quant_tensor_mul_mat(ctx0, model.mm_1_w, cur);
        gate = quant_tensor_add(ctx0, gate, model.mm_1_b);
        gate = quant_tensor_silu(ctx0, gate);

        quant_tensor_tensor * pool = quant_tensor_mul_mat(ctx0, model.mm_2_w, cur);
        pool = quant_tensor_add(ctx0, pool, model.mm_2_b);

        cur = quant_tensor_mul(ctx0, gate, pool);

        cur = quant_tensor_mul_mat(ctx0, model.mm_3_w, cur);
        cur = quant_tensor_add(ctx0, cur, model.mm_3_b);

    } else if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_GLMA) {
            cur = quant_tensor_norm(ctx0, cur, hparams.eps);
            cur = quant_tensor_mul(ctx0, cur, model.mm_norm_pre_w);
            cur = quant_tensor_add(ctx0, cur, model.mm_norm_pre_b);
            cur = build_stack(cur, hparams.proj_stack_factor, n_embd);
            cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_2_w, model.mm_2_b, hparams.ffn_op, 0);
            cur = quant_tensor_concat(ctx0, model.mm_boi, cur, 1);
            cur = quant_tensor_concat(ctx0, cur, model.mm_eoi, 1);
    } else {
        QUANT_TENSOR_ABORT("%s: unknown projector type", __func__);
    }

    cb(cur, "projected", -1);

    quant_tensor_build_forward_expand(gf, cur);

    return gf;
}
