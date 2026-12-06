/*
 * Ported from tools/mtmd/models/gemma4v.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"
#include <cmath>

quant_tensor_cgraph * fusion_mtmd_graph_gemma4v::build() {
    quant_tensor_tensor * inp_raw = build_inp_raw();

    // patches = 2 * (patches - 0.5)
    // equivalent to: patches * 2 - 1
    inp_raw = quant_tensor_scale_bias(ctx0, inp_raw, 2.0f, -1.0f);
    quant_tensor_set_name(inp_raw, "inp_raw_scaled");

    quant_tensor_tensor * inp = quant_tensor_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = quant_tensor_reshape_3d(ctx0, inp, n_patches, n_embd, n_batch);
    inp = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp));
    quant_tensor_set_name(inp, "inp");
    // note: no patch bias

    quant_tensor_tensor * pos_x = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_x, "pos_x");
    quant_tensor_set_input(pos_x);

    quant_tensor_tensor * pos_y = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_patches);
    quant_tensor_set_name(pos_y, "pos_y");
    quant_tensor_set_input(pos_y);

    {
        const int64_t pos_size = model.position_embeddings->ne[1];
        const size_t  nb1      = quant_tensor_row_size(model.position_embeddings->type, n_embd);

        // positional embeddings are stored as lookup tables (one for x, one for y)
        quant_tensor_tensor * tbl_x = quant_tensor_view_2d(ctx0, model.position_embeddings,
                                             n_embd, pos_size, nb1, 0);
        quant_tensor_tensor * tbl_y = quant_tensor_view_2d(ctx0, model.position_embeddings,
                                             n_embd, pos_size, nb1, pos_size * nb1);

        // quant_tensor_get_rows: [n_embd, n_patches]
        quant_tensor_tensor * emb_x = quant_tensor_get_rows(ctx0, tbl_x, pos_x);
        quant_tensor_tensor * emb_y = quant_tensor_get_rows(ctx0, tbl_y, pos_y);

        inp = quant_tensor_add(ctx0, inp, emb_x);
        inp = quant_tensor_add(ctx0, inp, emb_y);
        cb(inp, "pos_embd", -1);
    }

    // similar to build_rope_2d, but use neox ordering
    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        const int64_t n_dim = cur->ne[0];

        // first half, dims [0, n_dim/2)
        cur = quant_tensor_rope_ext(
            ctx0,
            cur,
            pos_x,      // positions
            nullptr,    // freq factors
            n_dim/2,    // n_dims
            QUANT_TENSOR_ROPE_TYPE_NEOX, 0, hparams.rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f
        );

        // second half, dims [n_dim/2, n_dim)
        cur = quant_tensor_rope_ext(
            ctx0,
            cur,
            pos_y,      // positions
            nullptr,    // freq factors
            n_dim/2,    // n_dims
            QUANT_TENSOR_ROPE_TYPE_NEOX, 0, hparams.rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f
        );
        cur = quant_tensor_rope_set_offset(cur, n_dim/2);

        return cur;
    };

    kq_scale = 1.0f;
    quant_tensor_tensor * cur = build_vit(
                        inp, n_patches,
                        NORM_TYPE_RMS,
                        hparams.ffn_op,
                        nullptr, // pos embd is already handled above
                        add_pos);

    // Gemma4VisionPooler
    {
        const int kernel_size = hparams.n_merge;
        QUANT_TENSOR_ASSERT(kernel_size > 0);

        // [n_embd, n_patches] -> [n_patches_x, n_patches_y, n_embd, n_batch]
        cur = quant_tensor_cont_4d(ctx0, quant_tensor_transpose(ctx0, cur), n_patches_x, n_patches_y, n_embd, n_batch);
        cur = quant_tensor_pool_2d(ctx0, cur, QUANT_TENSOR_OP_POOL_AVG,
                           kernel_size, kernel_size, kernel_size, kernel_size, 0, 0);
        const int out_x = n_patches_x / kernel_size;
        const int out_y = n_patches_y / kernel_size;
        // [out_x, out_y, n_embd, n_batch] -> [n_embd, out_x * out_y, n_batch]
        cur = quant_tensor_reshape_3d(ctx0, cur, out_x * out_y, n_embd, n_batch);
        cur = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, cur));
        cur = quant_tensor_scale(ctx0, cur, sqrtf((float)n_embd));
        cb(cur, "pooled", -1);
    }

    // hidden_states = (hidden_states - self.std_bias) * self.std_scale
    if (model.std_bias && model.std_scale) {
        cur = quant_tensor_sub(ctx0, cur, model.std_bias);
        cur = quant_tensor_mul(ctx0, cur, model.std_scale);
        cb(cur, "std_scaled", -1);
    }

    // Gemma4MultimodalEmbedder
    {
        // embedding_pre_projection_norm
        cur = quant_tensor_rms_norm(ctx0, cur, hparams.eps);
        cur = build_mm(model.mm_input_proj_w, cur);
        cb(cur, "projected", -1);
    }

    quant_tensor_build_forward_expand(gf, cur);
    return gf;
}

quant_tensor_tensor * fusion_mtmd_graph_gemma4v::build_mm(quant_tensor_tensor * w, quant_tensor_tensor * x) const {
    // Gemma4ClippableLinear

    auto it = model.clamp_info_map.find(w->name);
    if (it == model.clamp_info_map.end()) {
        return quant_tensor_mul_mat(ctx0, w, x);
    } else {
        const auto & clamp_info = it->second;
        quant_tensor_tensor * clamped = quant_tensor_clamp(ctx0, x, clamp_info.inp_min, clamp_info.inp_max);
        quant_tensor_tensor * out = quant_tensor_mul_mat(ctx0, w, clamped);
        out = quant_tensor_clamp(ctx0, out, clamp_info.out_min, clamp_info.out_max);
        return out;
    }
}
