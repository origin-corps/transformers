/*
 * Ported from tools/mtmd/models/qwen3a.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_qwen3a::build() {
    // Ref implementation: https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py

    // inp_raw: [n_frames, n_mel, 1]  (nx=n_frames, ny=n_mel)
    quant_tensor_tensor * inp = build_inp_raw(1);

    const int64_t n_mel      = inp->ne[1]; // 128
    const int64_t chunk_size = 100;        // n_window * 2 (n_window=50 from model config)
    const int64_t n_chunks   = (inp->ne[0] + chunk_size - 1) / chunk_size;
    const int64_t n_pre_pad  = inp->ne[0];

    QUANT_TENSOR_ASSERT(inp->type == QUANT_TENSOR_TYPE_F32);

    // zero-pad the last chunk to chunk_size, as the reference pads all chunks to the longest one
    if (n_pre_pad % chunk_size > 0) {
        inp = quant_tensor_pad(ctx0, inp, n_chunks * chunk_size - n_pre_pad, 0, 0, 0);
    }
    const int64_t n_frames = inp->ne[0];

    // View mel spectrogram as batched 100-frame chunks: [chunk_size, n_mel, 1, n_chunks]
    inp = quant_tensor_view_4d(ctx0, inp,
        chunk_size, n_mel, 1, n_chunks,
        n_frames   * (int64_t)sizeof(float), // nb[1]: stride over mel bins
        chunk_size * (int64_t)sizeof(float), // nb[2]: stride for C=1 (unused)
        chunk_size * (int64_t)sizeof(float), // nb[3]: stride over chunks
        0);
    inp = quant_tensor_cont(ctx0, inp);
    cb(inp, "inp_chunks", -1);

    // 3 x conv2d + gelu
    {
        // conv output [OW, OH, C_out, n_chunks]
        auto conv_block = [&](quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b) {
            x = quant_tensor_conv_2d(ctx0, w, x, 2, 2, 1, 1, 1, 1);
            if (b) {
                x = quant_tensor_add(ctx0, x, quant_tensor_reshape_4d(ctx0, b, 1, 1, x->ne[2], 1));
            }
            return quant_tensor_gelu_erf(ctx0, x);
        };

        inp = conv_block(inp, model.conv2d_1_w, model.conv2d_1_b);
        inp = conv_block(inp, model.conv2d_2_w, model.conv2d_2_b);
        inp = conv_block(inp, model.conv2d_3_w, model.conv2d_3_b);
        // inp: [OW=13, OH=16, OC=480, n_chunks]
        cb(inp, "after_conv_blocks", -1);
    }

    // permute [OW=25, OH=16, OC=480, n_chunks] -> [OH=16, OC=480, OW=25, n_chunks]
    // reshape to [OH*OC=7680, OW*n_chunks]
    // feature index h+16*c = c*16+f (matches python code)
    inp = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, inp, 2, 0, 1, 3));
    inp = quant_tensor_reshape_2d(ctx0, inp, inp->ne[0] * inp->ne[1], inp->ne[2] * inp->ne[3]);

    // Project to d_model: [d_model, 25*n_chunks]
    inp = quant_tensor_mul_mat(ctx0, model.conv_out_w, inp);
    if (model.conv_out_b) {
        inp = quant_tensor_add(ctx0, inp, model.conv_out_b);
    }
    cb(inp, "after_conv_out", -1);

    const int64_t n_pos = inp->ne[1]; // 25 * n_chunks

    // Per-chunk positional embeddings: repeat pos[0:13] for each chunk
    // (position indices reset 0..12 per chunk, not sequential across chunks)
    {
        const int64_t tokens_per_chunk = n_pos / n_chunks; // 13
        quant_tensor_tensor * pos_tmp = quant_tensor_view_2d(ctx0, model.position_embeddings,
            model.position_embeddings->ne[0], tokens_per_chunk,
            model.position_embeddings->nb[1], 0);
        quant_tensor_tensor * tgt = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32,
            model.position_embeddings->ne[0], n_pos);
        inp = quant_tensor_add(ctx0, inp, quant_tensor_repeat(ctx0, pos_tmp, tgt));
    }

    // drop the outputs of the padding in the last chunk
    const int64_t n_out = qwen3a_tokens_for_frames(n_pre_pad);
    inp = quant_tensor_view_2d(ctx0, inp, inp->ne[0], n_out, inp->nb[1], 0);

    quant_tensor_tensor * cur = build_vit(inp, n_out,
        NORM_TYPE_NORMAL, hparams.ffn_op,
        nullptr,  // pos embd already added above
        nullptr);
    cb(cur, "after_transformer", -1);

    // MLP projector
    cur = build_ffn(cur,
        model.mm_1_w, model.mm_1_b,
        nullptr, nullptr,
        model.mm_2_w, model.mm_2_b,
        FFN_GELU_ERF, -1);
    cb(cur, "projected", -1);

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}
