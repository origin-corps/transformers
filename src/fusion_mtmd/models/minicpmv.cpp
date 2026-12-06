/*
 * Ported from tools/mtmd/models/minicpmv.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

quant_tensor_cgraph * fusion_mtmd_graph_minicpmv::build() {
    QUANT_TENSOR_ASSERT(model.class_embedding == nullptr);
    const int n_pos       = n_patches;
    const int n_embd_proj = n_mmproj_embd;

    // position embeddings for the projector (not for ViT)
    // see: https://huggingface.co/openbmb/MiniCPM-o-2_6/blob/main/resampler.py#L70
    // base frequency omega
    quant_tensor_tensor * omega = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_F32, n_embd_proj / 4);
    quant_tensor_set_name(omega, "omega");
    quant_tensor_set_input(omega);

    // 2D input positions (using float for sinusoidal embeddings)
    quant_tensor_tensor * pos_h = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 1, n_pos);
    quant_tensor_set_name(pos_h, "pos_h");
    quant_tensor_set_input(pos_h);
    quant_tensor_tensor * pos_w = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 1, n_pos);
    quant_tensor_set_name(pos_w, "pos_w");
    quant_tensor_set_input(pos_w);

    // for selecting learned pos embd, used by ViT
    struct quant_tensor_tensor * positions = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n_pos);
    quant_tensor_set_name(positions, "positions");
    quant_tensor_set_input(positions);

    quant_tensor_tensor * learned_pos_embd = quant_tensor_get_rows(ctx0, model.position_embeddings, positions);

    quant_tensor_tensor * inp = build_inp();
    quant_tensor_tensor * embeddings = build_vit(
                            inp, n_pos,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            learned_pos_embd,
                            nullptr);

    // resampler projector (it is just another transformer)

    quant_tensor_tensor * q = model.mm_model_query;
    quant_tensor_tensor * v = build_mm(model.mm_model_kv_proj, embeddings);

    // norm
    q = build_norm(q, model.mm_model_ln_q_w,  model.mm_model_ln_q_b,  NORM_TYPE_NORMAL, eps, -1);
    v = build_norm(v, model.mm_model_ln_kv_w, model.mm_model_ln_kv_b, NORM_TYPE_NORMAL, eps, -1);

    // calculate sinusoidal pos embd
    quant_tensor_tensor * pos_embed = nullptr;
    {
        // outer product
        quant_tensor_tensor * omega_b = quant_tensor_repeat_4d(ctx0, omega, omega->ne[0], n_pos, 1, 1); // n_pos rows
        quant_tensor_tensor * theta_x = quant_tensor_mul(ctx0, omega_b, pos_w);
        quant_tensor_tensor * theta_y = quant_tensor_mul(ctx0, omega_b, pos_h);
        // sin and cos
        quant_tensor_tensor * pos_embd_x = quant_tensor_concat(
            ctx0,
            quant_tensor_sin(ctx0, theta_x),
            quant_tensor_cos(ctx0, theta_x),
            0 // concat on first dim
        );
        quant_tensor_tensor * pos_embd_y = quant_tensor_concat(
            ctx0,
            quant_tensor_sin(ctx0, theta_y),
            quant_tensor_cos(ctx0, theta_y),
            0 // concat on first dim
        );
        pos_embed = quant_tensor_concat(ctx0, pos_embd_x, pos_embd_y, 0);
    }

    // k = v + pos_embed
    quant_tensor_tensor * k = quant_tensor_add(ctx0, v, pos_embed);

    // attention
    {
        const int d_head = 128;
        int n_head = n_embd_proj/d_head;
        // Use actual config value if available, otherwise fall back to hardcoded values
        int num_query = hparams.minicpmv_query_num;
        quant_tensor_tensor * Q = quant_tensor_add(ctx0,
            build_mm(model.mm_model_attn_q_w, q),
            model.mm_model_attn_q_b);
        quant_tensor_tensor * K = quant_tensor_add(ctx0,
            build_mm(model.mm_model_attn_k_w, k),
            model.mm_model_attn_k_b);
        quant_tensor_tensor * V = quant_tensor_add(ctx0,
            build_mm(model.mm_model_attn_v_w, v),
            model.mm_model_attn_v_b);

        Q = quant_tensor_reshape_3d(ctx0, Q, d_head, n_head, num_query);
        K = quant_tensor_reshape_3d(ctx0, K, d_head, n_head, n_pos);
        V = quant_tensor_reshape_3d(ctx0, V, d_head, n_head, n_pos);

        cb(Q, "resampler_Q", -1);
        cb(K, "resampler_K", -1);
        cb(V, "resampler_V", -1);

        float resampler_kq_scale = 1.0f/ sqrtf(float(d_head));
        embeddings = build_attn(
            model.mm_model_attn_o_w,
            model.mm_model_attn_o_b,
            Q, K, V, nullptr, resampler_kq_scale, -1);
        cb(embeddings, "resampler_attn_out", -1);
    }
    // layernorm
    embeddings = build_norm(embeddings, model.mm_model_ln_post_w, model.mm_model_ln_post_b, NORM_TYPE_NORMAL, eps, -1);

    // projection
    embeddings = build_mm(model.mm_model_proj, embeddings);

    // build the graph
    quant_tensor_build_forward_expand(gf, embeddings);

    return gf;
}

quant_tensor_cgraph * fusion_mtmd_graph_minicpmv4_6::build() {
    const bool is_4x = hparams.n_merge == 2;
    const int n_pos  = n_patches;
    const int half_h = n_patches_y / 2;
    const int half_w = n_patches_x / 2;
    const int n_ds   = half_h * half_w;
    const int n_out  = is_4x ? n_ds : (half_h / 2) * (half_w / 2);

    auto add_i32_input = [&](const char * name, int n) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n);
        quant_tensor_set_name(t, name);
        quant_tensor_set_input(t);
        return t;
    };

    // position indices for ViT learned positional embeddings
    quant_tensor_tensor * positions = add_i32_input("positions", n_pos);
    quant_tensor_tensor * learned_pos_embd = quant_tensor_get_rows(ctx0, model.position_embeddings, positions);

    quant_tensor_tensor * vit_merger_window_idx     = nullptr;
    quant_tensor_tensor * vit_merger_inv_window_idx = nullptr;
    quant_tensor_tensor * vit_merger_window_mask    = nullptr;
    quant_tensor_tensor * vit_merger_ds_idx_0       = nullptr;
    quant_tensor_tensor * vit_merger_ds_idx_1       = nullptr;
    quant_tensor_tensor * vit_merger_ds_idx_2       = nullptr;
    quant_tensor_tensor * vit_merger_ds_idx_3       = nullptr;

    if (!is_4x) {
        // ViT merger window reorder indices + block-diagonal mask
        // (mask layout follows qwen2vl: -inf except for 4x4 blocks on the diagonal,
        // so each window-major group of 4 tokens only attends to itself)
        vit_merger_window_idx     = add_i32_input("vit_merger_window_idx", n_pos);
        vit_merger_inv_window_idx = add_i32_input("vit_merger_inv_window_idx", n_pos);
        vit_merger_window_mask    = build_inp_attn_mask(n_pos, n_pos);

        // ViT merger 2x2 downsample gather indices
        vit_merger_ds_idx_0 = add_i32_input("vit_merger_ds_idx_0", n_ds);
        vit_merger_ds_idx_1 = add_i32_input("vit_merger_ds_idx_1", n_ds);
        vit_merger_ds_idx_2 = add_i32_input("vit_merger_ds_idx_2", n_ds);
        vit_merger_ds_idx_3 = add_i32_input("vit_merger_ds_idx_3", n_ds);
    }

    // final merger 2x2 downsample gather indices
    quant_tensor_tensor * merger_ds_idx_0 = add_i32_input("merger_ds_idx_0", n_out);
    quant_tensor_tensor * merger_ds_idx_1 = add_i32_input("merger_ds_idx_1", n_out);
    quant_tensor_tensor * merger_ds_idx_2 = add_i32_input("merger_ds_idx_2", n_out);
    quant_tensor_tensor * merger_ds_idx_3 = add_i32_input("merger_ds_idx_3", n_out);

    // patch embedding + positional embedding
    quant_tensor_tensor * inp = build_inp();
    inp = quant_tensor_add(ctx0, inp, learned_pos_embd);
    cb(inp, "pos_embed", -1);

    quant_tensor_tensor * inpL = inp;
    if (model.pre_ln_w) {
        inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, NORM_TYPE_NORMAL, eps, -1);
        cb(inpL, "pre_ln", -1);
    }

    auto build_vit_layers = [&](quant_tensor_tensor * input, int il_begin, int il_end, int64_t n_pos_layer) {
        for (int il = il_begin; il < il_end; il++) {
            auto & layer = model.layers[il];
            quant_tensor_tensor * cur = input;

            cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);
            cb(cur, "layer_inp_normed", il);

            {
                quant_tensor_tensor * Qcur = build_mm(layer.q_w, cur);
                if (layer.q_b) {
                    Qcur = quant_tensor_add(ctx0, Qcur, layer.q_b);
                }
                quant_tensor_tensor * Kcur = build_mm(layer.k_w, cur);
                if (layer.k_b) {
                    Kcur = quant_tensor_add(ctx0, Kcur, layer.k_b);
                }
                quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);
                if (layer.v_b) {
                    Vcur = quant_tensor_add(ctx0, Vcur, layer.v_b);
                }

                Qcur = quant_tensor_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos_layer);
                Kcur = quant_tensor_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos_layer);
                Vcur = quant_tensor_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos_layer);
                cb(Qcur, "Qcur", il);
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, nullptr, kq_scale, il);
                cb(cur, "attn_out", il);
            }

            if (layer.ls_1_w) {
                cur = quant_tensor_mul(ctx0, cur, layer.ls_1_w);
                cb(cur, "attn_out_scaled", il);
            }
            cur = quant_tensor_add(ctx0, cur, input);
            input = cur;
            cb(cur, "ffn_inp", il);

            cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
            cb(cur, "ffn_inp_normed", il);

            cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b,
                            layer.ff_down_w, layer.ff_down_b, hparams.ffn_op, il);
            cb(cur, "ffn_out", il);

            if (layer.ls_2_w) {
                cur = quant_tensor_mul(ctx0, cur, layer.ls_2_w);
                cb(cur, "ffn_out_scaled", il);
            }
            input = quant_tensor_add(ctx0, input, cur);
            cb(input, "layer_out", il);
        }
        return input;
    };

    if (!is_4x) {
        const int insert_lid = hparams.insert_layer_id;

        inpL = build_vit_layers(inpL, 0, insert_lid + 1, n_pos);

        // ViT merger: window self-attention
        // Tokens are reordered to window-major (4 tokens per window are contiguous),
        // and a block-diagonal mask restricts attention to within each window. This
        // mirrors the qwen2vl windowed-attention pattern so build_attn() can pick the
        // flash-attention path when available.
        {
            quant_tensor_tensor * residual = inpL;
            quant_tensor_tensor * cur = build_norm(inpL,
                model.vit_merger_ln1_w, model.vit_merger_ln1_b,
                NORM_TYPE_NORMAL, eps, -1);
            cb(cur, "vit_merger_attn_inp_normed", -1);

            cur = quant_tensor_get_rows(ctx0, cur, vit_merger_window_idx);
            cb(cur, "vit_merger_window_reorder", -1);

            quant_tensor_tensor * Qcur = build_mm(model.vit_merger_attn_q_w, cur);
            if (model.vit_merger_attn_q_b) {
                Qcur = quant_tensor_add(ctx0, Qcur, model.vit_merger_attn_q_b);
            }
            quant_tensor_tensor * Kcur = build_mm(model.vit_merger_attn_k_w, cur);
            if (model.vit_merger_attn_k_b) {
                Kcur = quant_tensor_add(ctx0, Kcur, model.vit_merger_attn_k_b);
            }
            quant_tensor_tensor * Vcur = build_mm(model.vit_merger_attn_v_w, cur);
            if (model.vit_merger_attn_v_b) {
                Vcur = quant_tensor_add(ctx0, Vcur, model.vit_merger_attn_v_b);
            }

            Qcur = quant_tensor_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
            Kcur = quant_tensor_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
            Vcur = quant_tensor_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);
            cb(Qcur, "vit_merger_Qcur", -1);
            cb(Kcur, "vit_merger_Kcur", -1);
            cb(Vcur, "vit_merger_Vcur", -1);

            cur = build_attn(model.vit_merger_attn_o_w, model.vit_merger_attn_o_b,
                             Qcur, Kcur, Vcur, vit_merger_window_mask, kq_scale, -1);
            cb(cur, "vit_merger_attn_out", -1);

            cur = quant_tensor_get_rows(ctx0, cur, vit_merger_inv_window_idx);
            inpL = quant_tensor_add(ctx0, cur, residual);
            cb(inpL, "vit_merger_attn_residual", -1);
        }

        // ViT merger: 2x2 spatial downsample + MLP (4 tokens -> 1)
        {
            quant_tensor_tensor * p0 = quant_tensor_get_rows(ctx0, inpL, vit_merger_ds_idx_0);
            quant_tensor_tensor * p1 = quant_tensor_get_rows(ctx0, inpL, vit_merger_ds_idx_1);
            quant_tensor_tensor * p2 = quant_tensor_get_rows(ctx0, inpL, vit_merger_ds_idx_2);
            quant_tensor_tensor * p3 = quant_tensor_get_rows(ctx0, inpL, vit_merger_ds_idx_3);

            quant_tensor_tensor * mean_res = quant_tensor_add(ctx0, p0, p1);
            mean_res = quant_tensor_add(ctx0, mean_res, p2);
            mean_res = quant_tensor_add(ctx0, mean_res, p3);
            mean_res = quant_tensor_scale(ctx0, mean_res, 0.25f);
            cb(mean_res, "vit_merger_ds_mean_res", -1);

            quant_tensor_tensor * cat = quant_tensor_concat(ctx0, p0, p1, 0);
            cat = quant_tensor_concat(ctx0, cat, p2, 0);
            cat = quant_tensor_concat(ctx0, cat, p3, 0);

            quant_tensor_tensor * cur = build_norm(cat,
                model.vit_merger_ds_ln_w, model.vit_merger_ds_ln_b,
                NORM_TYPE_NORMAL, eps, -1);
            cb(cur, "vit_merger_ds_normed", -1);

            // ViTWindowAttentionMerger downsample MLP uses gelu_pytorch_tanh (FFN_GELU)
            cur = build_ffn(cur,
                model.vit_merger_ds_up_w,   model.vit_merger_ds_up_b,
                nullptr, nullptr,
                model.vit_merger_ds_down_w, model.vit_merger_ds_down_b,
                FFN_GELU, -1);
            cb(cur, "vit_merger_ds_mlp_out", -1);

            inpL = quant_tensor_add(ctx0, cur, mean_res);
            cb(inpL, "vit_merger_ds_out", -1);
        }

        inpL = build_vit_layers(inpL, insert_lid + 1, n_layer, n_ds);
    } else {
        inpL = build_vit_layers(inpL, 0, n_layer, n_pos);
    }

    if (model.post_ln_w) {
        inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, NORM_TYPE_NORMAL, eps, -1);
        cb(inpL, "post_ln", -1);
    }

    // Final Merger (DownsampleMLP): another 2x2 spatial merge -> projector embedding
    {
        quant_tensor_tensor * p0 = quant_tensor_get_rows(ctx0, inpL, merger_ds_idx_0);
        quant_tensor_tensor * p1 = quant_tensor_get_rows(ctx0, inpL, merger_ds_idx_1);
        quant_tensor_tensor * p2 = quant_tensor_get_rows(ctx0, inpL, merger_ds_idx_2);
        quant_tensor_tensor * p3 = quant_tensor_get_rows(ctx0, inpL, merger_ds_idx_3);

        quant_tensor_tensor * cat = quant_tensor_concat(ctx0, p0, p1, 0);
        cat = quant_tensor_concat(ctx0, cat, p2, 0);
        cat = quant_tensor_concat(ctx0, cat, p3, 0);

        quant_tensor_tensor * cur = build_norm(cat,
            model.mm_input_norm_w, model.mm_input_norm_b,
            NORM_TYPE_NORMAL, eps, -1);
        cb(cur, "merger_normed", -1);

        // MiniCPMV4_6DownsampleMLP uses nn.GELU() (erf-based, FFN_GELU_ERF)
        cur = build_ffn(cur,
            model.mm_ffn_up_w,   model.mm_ffn_up_b,
            nullptr, nullptr,
            model.mm_ffn_down_w, model.mm_ffn_down_b,
            FFN_GELU_ERF, -1);
        cb(cur, "merger_out", -1);

        inpL = cur;
    }

    inpL = build_suffix(inpL);

    quant_tensor_build_forward_expand(gf, inpL);
    return gf;
}
