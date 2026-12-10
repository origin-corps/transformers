/*
 * Ported from tools/mtmd/mtmd-graph.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_graph.h"
#include "models/fusion_mtmd_models.h"

#include "quant_tensor.h"
#include "quant_tensor_cpp.h"
#include "quant_tensor_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

//
// fusion_mtmd_graph
//

fusion_mtmd_graph::fusion_mtmd_graph(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) :
        model(ctx->model),
        hparams(model.hparams),
        proj_type(ctx->model.proj_type),
        img(img),
        patch_size(hparams.patch_size),
        n_patches_x(img.nx() / patch_size),
        n_patches_y(img.ny() / patch_size),
        n_patches(n_patches_x * n_patches_y),
        n_embd(hparams.n_embd),
        n_head(hparams.n_head),
        n_head_kv(hparams.n_head_kv),
        d_head(hparams.n_embd_head > 0 ? hparams.n_embd_head : (n_head > 0 ? n_embd / n_head : 0)),
        n_layer(hparams.n_layer),
        n_mmproj_embd(ctx->model.n_mmproj_embd()),
        eps(hparams.eps),
        kq_scale(hparams.kq_scale > 0.0f ? hparams.kq_scale
                                         : (d_head > 0 ? 1.0f / sqrtf((float)d_head) : 0.0f)),
        flash_attn_type(ctx->flash_attn_type) {
    struct quant_tensor_init_params params = {
        /*.mem_size   =*/ ctx->buf_compute_meta.size(),
        /*.mem_buffer =*/ ctx->buf_compute_meta.data(),
        /*.no_alloc   =*/ true,
    };
    ctx0_ptr.reset(quant_tensor_init(params));
    ctx0 = ctx0_ptr.get();
    gf = quant_tensor_new_graph_custom(ctx0, ctx->max_nodes, false);
}

fusion_mtmd_graph::fusion_mtmd_graph(const fusion_mtmd_graph & parent) :
        model(parent.model),
        hparams(parent.hparams),
        proj_type(parent.proj_type),
        img(parent.img),
        patch_size(parent.patch_size),
        n_patches_x(parent.n_patches_x),
        n_patches_y(parent.n_patches_y),
        n_patches(parent.n_patches),
        n_embd(parent.n_embd),
        n_head(parent.n_head),
        n_head_kv(parent.n_head_kv),
        d_head(parent.d_head),
        n_layer(parent.n_layer),
        n_mmproj_embd(parent.n_mmproj_embd),
        eps(parent.eps),
        kq_scale(parent.kq_scale),
        flash_attn_type(parent.flash_attn_type) {
    // reuse from parent
    ctx0 = parent.ctx0;
    gf   = parent.gf;
}

quant_tensor_tensor * fusion_mtmd_graph::build_mm(quant_tensor_tensor * w, quant_tensor_tensor * x) const {
    return quant_tensor_mul_mat(ctx0, w, x);
}

quant_tensor_tensor * fusion_mtmd_graph::build_mm(quant_tensor_tensor * w, quant_tensor_tensor * b, quant_tensor_tensor * x) const {
    quant_tensor_tensor * cur = build_mm(w, x);
    return b ? quant_tensor_add(ctx0, cur, b) : cur;
}

void fusion_mtmd_graph::cb(quant_tensor_tensor * cur, const char * name, int il) const {
    if (il >= 0) {
        quant_tensor_format_name(cur, "%s-%d", name, il);
    } else {
        quant_tensor_set_name(cur, name);
    }
}

// siglip2 naflex
quant_tensor_tensor * fusion_mtmd_graph::resize_position_embeddings(uint32_t interpolation_mode) {
    quant_tensor_tensor * pos_embd = model.position_embeddings;
    const int height       = img.ny() / patch_size;
    const int width        = img.nx() / patch_size;
    const uint32_t mode    = interpolation_mode;
    const int n_per_side   = (int)std::sqrt(pos_embd->ne[1]);

    QUANT_TENSOR_ASSERT(pos_embd);

    if (height == n_per_side && width == n_per_side) {
        return pos_embd;
    }

    pos_embd = quant_tensor_reshape_3d(ctx0, pos_embd, n_embd, n_per_side, n_per_side);  // -> (n_embd, n_per_side, n_per_side)
    pos_embd = quant_tensor_permute(ctx0, pos_embd, 2, 0, 1, 3);                         // -> (n_per_side, n_per_side, n_embd)
    pos_embd = quant_tensor_interpolate(ctx0, pos_embd, width, height, n_embd, 1, mode); // -> (width, height, n_embd)
    pos_embd = quant_tensor_permute(ctx0, pos_embd, 1, 2, 0, 3);                         // -> (n_embd, width, height)
    pos_embd = quant_tensor_cont_2d(ctx0, pos_embd, n_embd, width * height);             // -> (n_embd, width * height)

    return pos_embd;
}

// build vision transformer (ViT) cgraph
// this function should cover most of the models
// if your model has specific features, you should probably duplicate this function
quant_tensor_tensor * fusion_mtmd_graph::build_vit(
            quant_tensor_tensor * inp,
            int64_t n_pos,
            norm_type norm_t,
            ffn_op_type ffn_t,
            quant_tensor_tensor * learned_pos_embd,
            std::function<quant_tensor_tensor *(quant_tensor_tensor *, const fusion_mtmd_layer &)> add_pos,
            const build_vit_opts & opts
        ) {
    // batch dim: inp is [n_embd, n_pos, B]
    const int64_t B = inp->ne[2];

    if (learned_pos_embd) {
        inp = quant_tensor_add(ctx0, inp, learned_pos_embd);
        cb(inp, "pos_embed", -1);
    }

    // flatten batch; unflatten again in attention
    inp = quant_tensor_reshape_2d(ctx0, inp, n_embd, n_pos * B);

    quant_tensor_tensor * inpL = inp;

    // pre-layernorm
    if (model.pre_ln_w) {
        inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, norm_t, eps, -1);
        cb(inpL, "pre_ln", -1);
    }

    // loop over layers
    for (int il = 0; il < n_layer; il++) {
        auto & layer = model.layers[il];
        quant_tensor_tensor * cur = inpL; // inpL = residual, cur = hidden_states

        quant_tensor_tensor * attn_mask = opts.attn_mask_for_layer ? opts.attn_mask_for_layer(il) : nullptr;

        // layernorm1
        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "layer_inp_normed", il);

        // self-attention
        {
            quant_tensor_tensor * Qcur = nullptr;
            quant_tensor_tensor * Kcur = nullptr;
            quant_tensor_tensor * Vcur = nullptr;
            if (layer.qkv_w != nullptr) {
                // fused qkv
                cur = build_mm(layer.qkv_w, cur);
                if (layer.qkv_b != nullptr) {
                    cur = quant_tensor_add(ctx0, cur, layer.qkv_b);
                }

                // Q/K/V as [d_head, n_head, n_pos, B], the batch stride is cur->nb[1]*n_pos.
                Qcur = quant_tensor_view_4d(ctx0, cur, d_head, n_head, n_pos, B,
                /* nb1    */ quant_tensor_row_size(cur->type, d_head),
                /* nb2    */ cur->nb[1],
                /* nb3    */ cur->nb[1] * n_pos,
                /* offset */ 0);

                Kcur = quant_tensor_view_4d(ctx0, cur, d_head, n_head, n_pos, B,
                /* nb1    */ quant_tensor_row_size(cur->type, d_head),
                /* nb2    */ cur->nb[1],
                /* nb3    */ cur->nb[1] * n_pos,
                /* offset */ quant_tensor_row_size(cur->type, n_head * d_head));

                Vcur = quant_tensor_view_4d(ctx0, cur, d_head, n_head, n_pos, B,
                /* nb1    */ quant_tensor_row_size(cur->type, d_head),
                /* nb2    */ cur->nb[1],
                /* nb3    */ cur->nb[1] * n_pos,
                /* offset */ quant_tensor_row_size(cur->type, 2 * n_head * d_head));

                if (layer.q_norm) {
                    QUANT_TENSOR_ASSERT(layer.q_norm->ne[0] == Qcur->ne[0]);
                    Qcur = build_norm(Qcur, layer.q_norm, layer.q_norm_b, norm_t, eps, il);
                    cb(Qcur, "Qcur_norm", il);
                }

                if (layer.k_norm) {
                    QUANT_TENSOR_ASSERT(layer.k_norm->ne[0] == Kcur->ne[0]);
                    Kcur = build_norm(Kcur, layer.k_norm, layer.k_norm_b, norm_t, eps, il);
                    cb(Kcur, "Kcur_norm", il);
                }

            } else {
                // separate q, k, v
                Qcur = build_mm(layer.q_w, cur);
                if (layer.q_b) {
                    Qcur = quant_tensor_add(ctx0, Qcur, layer.q_b);
                }

                Kcur = build_mm(layer.k_w, cur);
                if (layer.k_b) {
                    Kcur = quant_tensor_add(ctx0, Kcur, layer.k_b);
                }

                Vcur = build_mm(layer.v_w, cur);
                if (layer.v_b) {
                    Vcur = quant_tensor_add(ctx0, Vcur, layer.v_b);
                }

                // if true, norm must be applied after reshaping to (d_head, n_head, n_pos)
                bool norm_per_head = layer.q_norm && layer.q_norm->ne[0] == d_head;

                if (!norm_per_head) {
                    if (layer.q_norm) {
                        Qcur = build_norm(Qcur, layer.q_norm, layer.q_norm_b, norm_t, eps, il);
                        cb(Qcur, "Qcur_norm", il);
                    }
                    if (layer.k_norm) {
                        Kcur = build_norm(Kcur, layer.k_norm, layer.k_norm_b, norm_t, eps, il);
                        cb(Kcur, "Kcur_norm", il);
                    }
                }

                Qcur = quant_tensor_reshape_4d(ctx0, Qcur, d_head, n_head,    n_pos, B);
                Kcur = quant_tensor_reshape_4d(ctx0, Kcur, d_head, n_head_kv, n_pos, B);
                Vcur = quant_tensor_reshape_4d(ctx0, Vcur, d_head, n_head_kv, n_pos, B);

                if (norm_per_head) {
                    if (layer.q_norm) {
                        Qcur = build_norm(Qcur, layer.q_norm, layer.q_norm_b, norm_t, eps, il);
                        cb(Qcur, "Qcur_norm_per_head", il);
                    }
                    if (layer.k_norm) {
                        Kcur = build_norm(Kcur, layer.k_norm, layer.k_norm_b, norm_t, eps, il);
                        cb(Kcur, "Kcur_norm_per_head", il);
                    }
                }
            }

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            if (add_pos) {
                Qcur = add_pos(Qcur, layer);
                Kcur = add_pos(Kcur, layer);
                cb(Qcur, "Qcur_pos", il);
                cb(Kcur, "Kcur_pos", il);
            }

            if (proj_type == FUSION_MTMD_PROJECTOR_TYPE_GEMMA4V) {
                Vcur = quant_tensor_rms_norm(ctx0, Vcur, eps);
                cb(Vcur, "Vcur_normed", il);
            }

            // build_attn returns a flat 2D [n_embd, n_pos*B]
            cur = build_attn(layer.o_w, layer.o_b,
                Qcur, Kcur, Vcur, attn_mask, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        if (layer.ls_1_w) {
            cur = quant_tensor_mul(ctx0, cur, layer.ls_1_w);
            cb(cur, "attn_out_scaled", il);
        }

        if (layer.attn_post_norm_w) {
            cur = build_norm(cur, layer.attn_post_norm_w, nullptr, norm_t, eps, il);
            cb(cur, "attn_post_normed", il);
        }

        // re-add the layer input, e.g., residual
        cur = quant_tensor_add(ctx0, cur, inpL);

        inpL = cur; // inpL = residual, cur = hidden_states

        if (opts.callback_layer_out) {
            opts.callback_layer_out(cur, il);
        }

        cb(cur, "ffn_inp", il);

        // layernorm2 (pre-ffn norm)
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cb(cur, "ffn_inp_normed", il);

        // ffn
        cur = layer.ff_gate_exps_w
            ? build_moe_ffn(cur, layer, ffn_t, il)
            : build_ffn(cur,
                layer.ff_up_w, layer.ff_up_b,
                layer.ff_gate_w, layer.ff_gate_b,
                layer.ff_down_w, layer.ff_down_b,
                ffn_t, il);

        cb(cur, "ffn_out", il);

        if (layer.ff_post_norm_w) {
            cur = build_norm(cur, layer.ff_post_norm_w, nullptr, norm_t, eps, il);
            cb(cur, "ffn_post_normed", il);
        }

        if (layer.ls_2_w) {
            cur = quant_tensor_mul(ctx0, cur, layer.ls_2_w);
            cb(cur, "ffn_out_scaled", il);
        }

        // residual 2
        cur = quant_tensor_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);

        if (layer.ls_out_w) {
            cur = quant_tensor_mul(ctx0, cur, layer.ls_out_w);
            cb(cur, "layer_out_scaled", il);
        }

        inpL = cur;
    }

    if (model.audio_has_avgpool()) {
        quant_tensor_tensor * cur = inpL;
        cur = quant_tensor_transpose(ctx0, cur);
        cur = quant_tensor_cont(ctx0, cur);
        cur = quant_tensor_pool_1d(ctx0, cur, QUANT_TENSOR_OP_POOL_AVG, 2, 2, 0);
        cur = quant_tensor_transpose(ctx0, cur);
        cur = quant_tensor_cont(ctx0, cur);
        inpL = cur;
    }

    // post-layernorm
    if (model.post_ln_w && !opts.skip_post_ln) {
        inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, norm_t, eps, -1);
    }

    // restore the batch dim
    QUANT_TENSOR_ASSERT(inpL->ne[1] % B == 0);
    inpL = quant_tensor_reshape_3d(ctx0, inpL, n_embd, inpL->ne[1] / B, B);
    return inpL;
}

// build the input after conv2d (inp_raw --> patches)
// returns tensor with shape [n_embd, n_patches]
quant_tensor_tensor * fusion_mtmd_graph::build_inp() {
    quant_tensor_tensor * inp_raw = build_inp_raw();
    quant_tensor_tensor * inp = quant_tensor_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = quant_tensor_reshape_3d(ctx0, inp, n_patches, n_embd, n_batch);
    inp = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp));
    if (model.patch_bias) {
        inp = quant_tensor_add(ctx0, inp, model.patch_bias);
        cb(inp, "patch_bias", -1);
    }
    return inp;
}

quant_tensor_tensor * fusion_mtmd_graph::build_inp_raw(int channels) {
    quant_tensor_tensor * inp_raw = quant_tensor_new_tensor_4d(ctx0, QUANT_TENSOR_TYPE_F32, img.nx(), img.ny(), channels, n_batch);
    quant_tensor_set_name(inp_raw, "inp_raw");
    quant_tensor_set_input(inp_raw);
    return inp_raw;
}

// qwen-vl style temporal merge: Conv3D(kt=2) split into 2 Conv2D
quant_tensor_tensor * fusion_mtmd_graph::build_inp_temporal_merge() {
    quant_tensor_tensor * inp_raw = build_inp_raw();

    QUANT_TENSOR_ASSERT(img.nx() % (patch_size * 2) == 0);
    QUANT_TENSOR_ASSERT(img.ny() % (patch_size * 2) == 0);

    const size_t nb1 = quant_tensor_row_size(inp_raw->type, img.nx());
    const size_t nb2 = quant_tensor_row_size(inp_raw->type, img.nx() * img.ny());

    if (n_batch == 1) {
        // still image input
        return quant_tensor_add(ctx0,
            quant_tensor_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1),
            quant_tensor_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1));
    } else if (n_batch == 2) {
        // 2 frames input (video input)
        quant_tensor_tensor * inp_0 = quant_tensor_view_3d(ctx0, inp_raw,
                                    img.nx(), img.ny(), 3, nb1, nb2, 0);
        quant_tensor_tensor * inp_1 = quant_tensor_view_3d(ctx0, inp_raw,
                                    img.nx(), img.ny(), 3, nb1, nb2,
                                    nb2 * 3); // move to the second frame
        return quant_tensor_add(ctx0,
            quant_tensor_conv_2d(ctx0, model.patch_embeddings_0, inp_0, patch_size, patch_size, 0, 0, 1, 1),
            quant_tensor_conv_2d(ctx0, model.patch_embeddings_1, inp_1, patch_size, patch_size, 0, 0, 1, 1));
    } else {
        QUANT_TENSOR_ASSERT(false && "n_batch > 2 is not supported");
    }
}

quant_tensor_tensor * fusion_mtmd_graph::build_inp_attn_mask(int64_t n_kv, int64_t n_q, int idx) {
    const quant_tensor_type type = flash_attn_type == FUSION_MTMD_FLASH_ATTN_TYPE_ENABLED ? QUANT_TENSOR_TYPE_F16 : QUANT_TENSOR_TYPE_F32;
    quant_tensor_tensor * mask = quant_tensor_new_tensor_2d(ctx0, type, n_kv, n_q);
    quant_tensor_set_name(mask, get_attn_mask_name(idx).c_str());
    quant_tensor_set_input(mask);
    return mask;
}

quant_tensor_tensor * fusion_mtmd_graph::build_norm(
        quant_tensor_tensor * cur,
        quant_tensor_tensor * mw,
        quant_tensor_tensor * mb,
        norm_type type,
        float norm_eps,
        int il) const {

    cur = type == NORM_TYPE_RMS
        ? quant_tensor_rms_norm(ctx0, cur, norm_eps)
        : quant_tensor_norm(ctx0, cur, norm_eps);

    if (mw) {
        cur = quant_tensor_mul(ctx0, cur, mw);
        cb(cur, "norm_w", il);
    }

    if (mb) {
        cur = quant_tensor_add(ctx0, cur, mb);
        cb(cur, "norm_b", il);
    }

    return cur;
}

quant_tensor_tensor * fusion_mtmd_graph::build_ffn(
        quant_tensor_tensor * cur,
        quant_tensor_tensor * up,
        quant_tensor_tensor * up_b,
        quant_tensor_tensor * gate,
        quant_tensor_tensor * gate_b,
        quant_tensor_tensor * down,
        quant_tensor_tensor * down_b,
        ffn_op_type type_op,
        int il) const {

    quant_tensor_tensor * tmp = up ? build_mm(up, up_b, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        cb(tmp, "ffn_up_b", il);
    }

    if (gate) {
        cur = build_mm(gate, gate_b, cur);
        cb(cur, "ffn_gate", il);

        if (gate_b) {
            cb(cur, "ffn_gate_b", il);
        }
    } else {
        cur = tmp;
    }

    // we only support parallel ffn for now
    switch (type_op) {
        case FFN_SILU:
            if (gate) {
                cur = hparams.swiglu_clamp > 0.0f
                    ? quant_tensor_swiglu_clamp(ctx0, cur, tmp, hparams.swiglu_clamp)
                    : quant_tensor_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
            } else {
                cur = quant_tensor_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case FFN_GELU:
            if (gate) {
                cur = quant_tensor_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
            } else {
                cur = quant_tensor_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
            } break;
        case FFN_GELU_ERF:
            if (gate) {
                cur = quant_tensor_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
            } else {
                cur = quant_tensor_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
            } break;
        case FFN_GELU_QUICK:
            if (gate) {
                cur = quant_tensor_geglu_quick_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_quick", il);
            } else {
                cur = quant_tensor_gelu_quick(ctx0, cur);
                cb(cur, "ffn_gelu_quick", il);
            } break;
        case FFN_RELU_SQR:
            {
                cur = quant_tensor_relu(ctx0, cur);
                cur = quant_tensor_sqr(ctx0, cur);
                cb(cur, "ffn_relu_sqr", il);
            } break;
    }

    if (down) {
        cur = build_mm(down, down_b, cur);
        if (down_b) {
            cb(cur, "ffn_down", il);
        }
    } else if (down_b) {
        cb(cur, "ffn_down", il);
        cur = quant_tensor_add(ctx0, cur, down_b);
    }

    return cur;
}

// MoE FFN with sigmoid router and normalized top-k weights (dots3note vision)
// the router runs in fp32; exp_probs_b only affects expert selection, not the weights
quant_tensor_tensor * fusion_mtmd_graph::build_moe_ffn(quant_tensor_tensor * cur, const fusion_mtmd_layer & layer, ffn_op_type type_op, int il) const {
    const int64_t n_tokens      = cur->ne[1];
    const int64_t n_expert      = layer.ff_gate_exps_w->ne[2];
    const int64_t n_expert_used = std::min((int64_t) hparams.n_expert_used, n_expert);
    QUANT_TENSOR_ASSERT(n_expert_used > 0);
    QUANT_TENSOR_ASSERT(type_op == FFN_SILU);

    quant_tensor_tensor * probs = quant_tensor_sigmoid(ctx0, build_mm(layer.ff_gate_inp_w, cur)); // [n_expert, n_tokens]
    cb(probs, "ffn_moe_probs", il);

    quant_tensor_tensor * sel = layer.ff_exp_probs_b
        ? quant_tensor_add(ctx0, probs, layer.ff_exp_probs_b)
        : probs;
    quant_tensor_tensor * selected = quant_tensor_top_k(ctx0, sel, n_expert_used); // [n_expert_used, n_tokens]

    quant_tensor_tensor * weights = quant_tensor_get_rows(ctx0,
        quant_tensor_reshape_3d(ctx0, probs, 1, n_expert, n_tokens), selected);
    weights = quant_tensor_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
    weights = quant_tensor_div(ctx0, weights, quant_tensor_sum_rows(ctx0, weights));
    weights = quant_tensor_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    cb(weights, "ffn_moe_weights", il);

    cur = quant_tensor_reshape_3d(ctx0, cur, cur->ne[0], 1, n_tokens);
    quant_tensor_tensor * gate = quant_tensor_mul_mat_id(ctx0, layer.ff_gate_exps_w, cur, selected); // [n_ff, n_expert_used, n_tokens]
    quant_tensor_tensor * up   = quant_tensor_mul_mat_id(ctx0, layer.ff_up_exps_w,   cur, selected);
    cur = quant_tensor_mul(ctx0, quant_tensor_silu(ctx0, gate), up);
    cur = quant_tensor_mul_mat_id(ctx0, layer.ff_down_exps_w, cur, selected); // [n_embd, n_expert_used, n_tokens]
    cur = quant_tensor_mul(ctx0, cur, weights);

    // sum over the selected experts
    quant_tensor_tensor * out = nullptr;
    for (int64_t i = 0; i < n_expert_used; i++) {
        quant_tensor_tensor * v = quant_tensor_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[2], i * cur->nb[1]);
        out = out ? quant_tensor_add(ctx0, out, v) : v;
    }
    if (n_expert_used == 1) {
        out = quant_tensor_cont(ctx0, out);
    }
    cb(out, "ffn_moe_out", il);
    return out;
}

quant_tensor_tensor * fusion_mtmd_graph::build_attn(
        quant_tensor_tensor * wo,
        quant_tensor_tensor * wo_b,
        quant_tensor_tensor * q_cur,
        quant_tensor_tensor * k_cur,
        quant_tensor_tensor * v_cur,
        quant_tensor_tensor * kq_mask,
        float kq_scale,
        int il,
        quant_tensor_tensor * sinks) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // the order is fixed without the compute flag, so an unselected branch stays out of the compute set
    quant_tensor_build_forward_order(gf, q_cur);
    quant_tensor_build_forward_order(gf, k_cur);
    quant_tensor_build_forward_order(gf, v_cur);

    quant_tensor_tensor * q = quant_tensor_permute(ctx0, q_cur, 0, 2, 1, 3);
    //cb(q, "q", il);

    quant_tensor_tensor * k = quant_tensor_permute(ctx0, k_cur, 0, 2, 1, 3);
    //cb(k, "k", il);

    quant_tensor_tensor * cur;

    if (flash_attn_type == FUSION_MTMD_FLASH_ATTN_TYPE_ENABLED) {
        quant_tensor_tensor * v = quant_tensor_permute(ctx0, v_cur, 0, 2, 1, 3);

        k = quant_tensor_cast(ctx0, k, QUANT_TENSOR_TYPE_F16);
        v = quant_tensor_cast(ctx0, v, QUANT_TENSOR_TYPE_F16);
        // mask must be f16 here, use build_inp_attn_mask()
        QUANT_TENSOR_ASSERT(!kq_mask || kq_mask->type == QUANT_TENSOR_TYPE_F16);

        cur = quant_tensor_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, 0.0f, 0.0f);
        quant_tensor_prec_set_acc(cur, QUANT_TENSOR_PREC_F32);
        if (sinks != nullptr) {
            quant_tensor_flash_attn_ext_set_sinks(cur, sinks);
        }

        cur = quant_tensor_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

    } else {
        quant_tensor_tensor * v = quant_tensor_permute(ctx0, v_cur, 1, 2, 0, 3);
        v = quant_tensor_cont(ctx0, v);

        quant_tensor_tensor * kq = quant_tensor_mul_mat(ctx0, k, q);
        // Allow BF16 accumulation where the backend supports it (permission
        // only; F32 remains acceptable everywhere).
        quant_tensor_prec_set_acc(kq, QUANT_TENSOR_PREC_BF16);

        kq = quant_tensor_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0f);
        if (sinks != nullptr) {
            quant_tensor_soft_max_add_sinks(kq, sinks);
        }

        quant_tensor_tensor * kqv = quant_tensor_mul_mat(ctx0, v, kq);
        cur = quant_tensor_permute(ctx0, kqv, 0, 2, 1, 3);
        cur = quant_tensor_cont_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    }

    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_mm(wo, cur);
    }

    if (wo_b) {
        cur = quant_tensor_add(ctx0, cur, wo_b);
    }

    return cur;
}

// implementation of the 2D RoPE without adding a new op in quant_tensor
quant_tensor_tensor * fusion_mtmd_graph::build_rope_2d(
    quant_tensor_context * ctx0,
    quant_tensor_tensor * cur,
    quant_tensor_tensor * pos_a, // first half
    quant_tensor_tensor * pos_b, // second half
    const float freq_base,
    const bool interleave_freq
) {
    const int64_t n_dim = cur->ne[0];

    // for example, if we have cur tensor of shape (n_dim=8, n_head, n_pos)
    // we will have a list of 4 inv_freq: 1e-0, 1e-1, 1e-2, 1e-3
    // first half of cur will use 1e-0, 1e-2 (even)
    // second half of cur will use 1e-1, 1e-3 (odd)
    // the trick here is to rotate just half of n_dim, so inv_freq will automatically be even
    //  ^ don't ask me why, it's math! -2(2i) / n_dim == -2i / (n_dim/2)
    // then for the second half, we use freq_scale to shift the inv_freq
    //  ^ why? replace (2i) with (2i+1) in the above equation
    const float freq_scale_odd = interleave_freq
                                ? std::pow(freq_base, (float)-2/n_dim)
                                : 1.0;

    // first half, dims [0, n_dim/2)
    cur = quant_tensor_rope_ext(
        ctx0,
        cur,
        pos_a,      // positions
        nullptr,    // freq factors
        n_dim/2,    // n_dims
        0, 0, freq_base,
        1.0f, 0.0f, 1.0f, 0.0f, 0.0f
    );

    // second half, dims [n_dim/2, n_dim)
    cur = quant_tensor_rope_ext(
        ctx0,
        cur,
        pos_b,      // positions
        nullptr,    // freq factors
        n_dim/2,    // n_dims
        0, 0, freq_base,
        freq_scale_odd,
        0.0f, 1.0f, 0.0f, 0.0f
    );
    cur = quant_tensor_rope_set_offset(cur, n_dim/2);

    return cur;
}

// Generic function to stack frames for audio processing
// Abstracts out the StackAudioFrames logic used by ultravox
quant_tensor_tensor * fusion_mtmd_graph::build_stack(quant_tensor_tensor * cur, int32_t stack_factor, int32_t n_embed) {
    if (stack_factor <= 1) {
        return cur;
    }

    int64_t total_elements = quant_tensor_nelements(cur);
    int64_t stride = n_embed * stack_factor;

    // Calculate padded length
    int64_t padded_len = QUANT_TENSOR_PAD(total_elements, stride);
    int64_t pad = padded_len - total_elements;

    if (pad > 0) {
        // Pad the tensor to make it divisible by stride
        cur = quant_tensor_view_1d(ctx0, cur, total_elements, 0);
        cur = quant_tensor_pad(ctx0, cur, pad, 0, 0, 0);
    }

    // Reshape to [stride, padded_len / stride]
    cur = quant_tensor_view_2d(ctx0, cur, stride, padded_len / stride,
                        quant_tensor_row_size(cur->type, stride), 0);
    return cur;
}

// aka pixel_shuffle / pixel_unshuffle / patch_merger (Kimi-VL)
// support dynamic resolution
quant_tensor_tensor * fusion_mtmd_graph::build_suffix(quant_tensor_tensor * cur) {
    for (int idx : fusion_mtmd_suffix_rows(img.suffix_type)) {
        QUANT_TENSOR_ASSERT(model.tok_embd_sep && idx < model.tok_embd_sep->ne[1]);
        quant_tensor_tensor * row = quant_tensor_view_2d(ctx0, model.tok_embd_sep, model.tok_embd_sep->ne[0], 1,
                                         model.tok_embd_sep->nb[1], idx * model.tok_embd_sep->nb[1]);
        cur = quant_tensor_concat(ctx0, cur, quant_tensor_cast(ctx0, row, cur->type), 1);
    }
    return cur;
}

quant_tensor_tensor * fusion_mtmd_graph::build_patch_merge_permute(quant_tensor_tensor * cur, int scale_factor) {
    QUANT_TENSOR_ASSERT(scale_factor > 1);

    const int n_embd = cur->ne[0];
    int width  = img.nx() / patch_size;
    int height = img.ny() / patch_size;

    // pad width and height to factor
    const int64_t pad_width  = FUSION_MTMD_ALIGN(width,  scale_factor) - width;
    const int64_t pad_height = FUSION_MTMD_ALIGN(height, scale_factor) - height;
    cur = quant_tensor_reshape_3d(ctx0, cur, n_embd, width, height);
    if (pad_width || pad_height) {
        cur     = quant_tensor_pad(ctx0, cur, 0, pad_width, pad_height, 0);
        width  += pad_width;
        height += pad_height;
    }

    // unshuffle h
    cur = quant_tensor_reshape_3d(ctx0, cur, n_embd * scale_factor, width / scale_factor, height);
    cur = quant_tensor_permute(ctx0, cur, 0, 2, 1, 3);

    // unshuffle w
    cur = quant_tensor_cont_3d(ctx0, cur, n_embd * scale_factor * scale_factor, height / scale_factor, width / scale_factor);
    cur = quant_tensor_permute(ctx0, cur, 0, 2, 1, 3);

    cur = quant_tensor_cont_2d(ctx0, cur, cur->ne[0], cur->ne[1] * cur->ne[2]);
    cb(cur, "pixel_shuffle", -1);

    return cur;
}

std::unique_ptr<fusion_mtmd_graph> fusion_mtmd_get_graph_builder(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32_batch & imgs,
                                                   const fusion_mtmd_subctx_encode_params * params) {
    const fusion_mtmd_image_f32 & img = imgs.entries[0];
    std::unique_ptr<fusion_mtmd_graph> builder;

    switch (ctx->model.proj_type) {
        case FUSION_MTMD_PROJECTOR_TYPE_GEMMA3:
        case FUSION_MTMD_PROJECTOR_TYPE_IDEFICS3:
        case FUSION_MTMD_PROJECTOR_TYPE_COHERE2V:
        case FUSION_MTMD_PROJECTOR_TYPE_LFM2:
        case FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_V:
        case FUSION_MTMD_PROJECTOR_TYPE_JANUS_PRO:
        case FUSION_MTMD_PROJECTOR_TYPE_PHI4:
            {
                builder = std::make_unique<fusion_mtmd_graph_siglip>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_GEMMA3NV:
            {
                builder = std::make_unique<fusion_mtmd_graph_mobilenetv5>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_GEMMA4V:
            {
                builder = std::make_unique<fusion_mtmd_graph_gemma4v>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UV:
            {
                builder = std::make_unique<fusion_mtmd_graph_gemma4uv>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_PIXTRAL:
        case FUSION_MTMD_PROJECTOR_TYPE_LIGHTONOCR:
            {
                builder = std::make_unique<fusion_mtmd_graph_pixtral>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_DOTS_OCR:
        case FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_V: // same ViT + merger; pyramid MoE is handled by build_vit
            {
                builder = std::make_unique<fusion_mtmd_graph_dotsocr>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_A:
            {
                builder = std::make_unique<fusion_mtmd_graph_dots3note_a>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_QWEN2VL:
        case FUSION_MTMD_PROJECTOR_TYPE_QWEN25VL:
            {
                builder = std::make_unique<fusion_mtmd_graph_qwen2vl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_QWEN3VL:
            {
                builder = std::make_unique<fusion_mtmd_graph_qwen3vl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MAGEVL:
            {
                builder = std::make_unique<fusion_mtmd_graph_magevl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_SENSENOVA_U1:
            {
                builder = std::make_unique<fusion_mtmd_graph_sensenova_u1>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_LFM3VL:
            {
                builder = std::make_unique<fusion_mtmd_graph_lfm3vl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_LING3VL:
            {
                builder = std::make_unique<fusion_mtmd_graph_ling3vl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_EXAONE4_5:
            {
                builder = std::make_unique<fusion_mtmd_graph_exaone4_5>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MIMOVL:
            {
                builder = std::make_unique<fusion_mtmd_graph_mimovl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_M3:
            {
                builder = std::make_unique<fusion_mtmd_graph_minimax_m3>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_INKLING2V:
            {
                builder = std::make_unique<fusion_mtmd_graph_inkling2v>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MUSE_GLIMMER:
            {
                builder = std::make_unique<fusion_mtmd_graph_muse_glimmer>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_STEP3VL:
            {
                builder = std::make_unique<fusion_mtmd_graph_step3vl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MINICPMV:
            {
                builder = std::make_unique<fusion_mtmd_graph_minicpmv>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_6:
        case FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_7:
        case FUSION_MTMD_PROJECTOR_TYPE_MINICPM_OCR_1_0:
            {
                builder = std::make_unique<fusion_mtmd_graph_minicpmv4_6>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_INTERNVL:
            {
                builder = std::make_unique<fusion_mtmd_graph_internvl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_V2_VL:
            {
                builder = std::make_unique<fusion_mtmd_graph_nemotron_v2_vl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_OMNI:
            {
                builder = std::make_unique<fusion_mtmd_graph_nemotron_omni>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_META4:
            {
                builder = std::make_unique<fusion_mtmd_graph_meta4>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL_RT:
            {
                builder = std::make_unique<fusion_mtmd_graph_voxtral_rt>(ctx, img, params ? params->enc_state : nullptr);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_ULTRAVOX:
        case FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL:
        case FUSION_MTMD_PROJECTOR_TYPE_QWEN2A:
        case FUSION_MTMD_PROJECTOR_TYPE_HIGGS_AUDIO:
        case FUSION_MTMD_PROJECTOR_TYPE_GLMA:
        case FUSION_MTMD_PROJECTOR_TYPE_MERALION:
        case FUSION_MTMD_PROJECTOR_TYPE_MUSIC_FLAMINGO:
            {
                builder = std::make_unique<fusion_mtmd_graph_whisper_enc>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
            {
                builder = std::make_unique<fusion_mtmd_graph_muse_spark_audio>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_VIBEVOICE_ASR:
            {
                builder = std::make_unique<fusion_mtmd_graph_vibevoice_asr>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_KIMIVL:
            {
                builder = std::make_unique<fusion_mtmd_graph_kimivl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_PADDLEOCR:
            {
                builder = std::make_unique<fusion_mtmd_graph_paddleocr>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_KIMIK25:
        case FUSION_MTMD_PROJECTOR_TYPE_KIMIK31:
            {
                builder = std::make_unique<fusion_mtmd_graph_kimik25>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEK4V:
        case FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEK41V:
            {
                builder = std::make_unique<fusion_mtmd_graph_deepseek4v>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_COGVLM:
            {
                builder = std::make_unique<fusion_mtmd_graph_cogvlm>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_HUNYUANVL:
            {
                builder = std::make_unique<fusion_mtmd_graph_hunyuanvl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_HY_V4_FLASH:
            {
                builder = std::make_unique<fusion_mtmd_graph_hy_v4>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MLP:
        case FUSION_MTMD_PROJECTOR_TYPE_MLP_NORM:
        case FUSION_MTMD_PROJECTOR_TYPE_LDP:
        case FUSION_MTMD_PROJECTOR_TYPE_LDPV2:
        case FUSION_MTMD_PROJECTOR_TYPE_GLM_EDGE:
            {
                builder = std::make_unique<fusion_mtmd_graph_llava>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR:
            {
                builder = std::make_unique<fusion_mtmd_graph_deepseekocr>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR2:
             {
                builder = std::make_unique<fusion_mtmd_graph_deepseekocr2>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_LFM2A:
        case FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_A:
            {
                builder = std::make_unique<fusion_mtmd_graph_conformer>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_LFM3A:
            {
                builder = std::make_unique<fusion_mtmd_graph_lfm3a>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_GEMMA4A:
            {
                builder = std::make_unique<fusion_mtmd_graph_gemma4a>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UA:
            {
                builder = std::make_unique<fusion_mtmd_graph_gemma4ua>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH:
            {
                builder = std::make_unique<fusion_mtmd_graph_granite_speech>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_GLM4V:
        case FUSION_MTMD_PROJECTOR_TYPE_GLM5V:
            {
                builder = std::make_unique<fusion_mtmd_graph_glm4v>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_QWEN3A:
            {
                builder = std::make_unique<fusion_mtmd_graph_qwen3a>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MIMO_AUDIO:
            {
                builder = std::make_unique<fusion_mtmd_graph_mimo_audio>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_QWEN3TTS_SPKENC:
            {
                builder = std::make_unique<fusion_mtmd_graph_qwen3tts_spkenc>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_ZONOS3_SPKENC:
            {
                builder = std::make_unique<fusion_mtmd_graph_zonos3_spkenc>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_POCKETTTS_SPKENC:
            {
                builder = std::make_unique<fusion_mtmd_graph_pockettts_spkenc>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_SPKENC:
            {
                builder = std::make_unique<fusion_mtmd_graph_fish_s2_spkenc>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_SPKENC:
            {
                builder = std::make_unique<fusion_mtmd_graph_voxcpm2_spkenc>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_POCKETTTS_GEN:
            {
                const auto gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                const int  n_step = ctx->model.hparams.flow_n_step;
                const int64_t n_latent = ctx->model.gen_input_lin_w->ne[0];
                QUANT_TENSOR_ASSERT(n_step > 0);
                QUANT_TENSOR_ASSERT(n_latent > 0);
                // "inp_feats" takes the caller's buffer as-is, the graph must consume all of it
                if (params && params->feats) {
                    QUANT_TENSOR_ASSERT(params->feats->size() % (size_t) n_latent == 0);
                    QUANT_TENSOR_ASSERT(params->feats->size() >= (size_t) n_latent);
                }
                const int  n_frames = params && params->feats ? (int) (params->feats->size() / n_latent) : 1;
                builder = std::make_unique<fusion_mtmd_graph_pockettts_gen>(ctx, img, gen_process, n_step, n_frames);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_CHATTERBOX_SPKENC:
            {
                builder = std::make_unique<fusion_mtmd_graph_chatterbox_spkenc>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MOSHI:
            {
                builder = std::make_unique<fusion_mtmd_graph_moshi>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MOSHI_GEN:
            {
                const auto    gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                const int64_t n_q         = ctx->model.gen_code_head_w->ne[2];
                const bool    has_codes   = params && params->codes;
                if (has_codes) {
                    QUANT_TENSOR_ASSERT(params->codes->size() % (size_t) n_q == 0);
                }
                const int   n_frames = has_codes ? (int) (params->codes->size() / n_q) : 1;
                const int   top_k    = params ? params->top_k : 250;
                const float temp     = params ? params->temp  : 0.8f;
                const bool  fb_only  = gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE && has_codes;
                builder = std::make_unique<fusion_mtmd_graph_moshi_gen>(ctx, img, gen_process, fb_only, n_frames, top_k, temp);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_CHATTERBOX:
            {
                const auto gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                int n_tokens = params && params->codes ? (int) params->codes->size() : 0;
                int n_prompt_mel = 0;
                if (n_tokens > 0) {
                    QUANT_TENSOR_ASSERT(params->ref);
                    n_tokens += (int) params->ref->tokens.size();
                    n_prompt_mel = (int) (params->ref->feat.size() / 80);
                }
                const int vnm = params ? params->vocode_n_mel  : 0;
                const int vns = params ? params->vocode_n_stft : 0;
                builder = std::make_unique<fusion_mtmd_graph_chatterbox>(ctx, img, gen_process, n_tokens, n_prompt_mel, vnm, vns);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_LFM3A_GEN:
            {
                const auto    gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                const int64_t n_cb        = ctx->model.gen_code_embd_w->ne[2];
                bool all_known = false;
                int  n_frames  = 1;
                if (params && params->codes) {
                    QUANT_TENSOR_ASSERT(params->codes->size() % (size_t) n_cb == 0);
                    if (gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV) {
                        n_frames = (int) (params->codes->size() / n_cb);
                        QUANT_TENSOR_ASSERT(n_frames > 0);
                    } else {
                        // -1 marks a masked codebook, none masked means only the feedback embedding is needed
                        all_known = std::all_of(params->codes->begin(), params->codes->end(), [](int32_t c) { return c >= 0; });
                    }
                }
                builder = std::make_unique<fusion_mtmd_graph_lfm3a_gen>(ctx, img, gen_process, all_known, n_frames);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_ZONOS3_GEN:
            {
                const auto gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                const int64_t n_cb = fusion_mtmd_graph_zonos3_gen::n_codebooks;
                // GEN_CODE with codes: only the backbone row of that frame is needed
                const bool all_known = params && params->codes && gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                const int  n_frames  = params && params->codes && gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV
                                     ? (int) (params->codes->size() / n_cb) : 1;
                builder = std::make_unique<fusion_mtmd_graph_zonos3_gen>(ctx, img, gen_process, all_known, n_frames);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_GEN:
            {
                using g = fusion_mtmd_graph_voxcpm2_gen;
                // the default (warmup) graph is one frame of the flow
                const auto gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                int n_rows = 1;
                if (gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_RES_INP) {
                    // hidden states in img, the input rows of audio rows in feats
                    n_rows = img.ny();
                } else if (params && params->feats && gen_process != FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE) {
                    QUANT_TENSOR_ASSERT(!params->feats->empty() && params->feats->size() % (g::n_latent * g::n_patch) == 0);
                    n_rows = (int) (params->feats->size() / (g::n_latent * g::n_patch));
                }
                const bool  audio_row = gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_RES_INP && params->feats != nullptr;
                const int   n_steps   = params && params->n_steps > 0 ? params->n_steps : g::n_steps_default;
                const float cfg_scale = params && params->cfg_scale > 0.0f ? params->cfg_scale : g::cfg_default;
                builder = std::make_unique<fusion_mtmd_graph_voxcpm2_gen>(ctx, img, gen_process, n_rows, audio_row, n_steps, cfg_scale);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_YUE2_GEN:
            {
                const auto gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN;
                int n_rows = 1;
                if (params && params->feats) {
                    const size_t n_col = gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT ? ctx->model.yue2.out_w->ne[0] : fusion_mtmd_graph_yue2_gen::n_latent;
                    QUANT_TENSOR_ASSERT(!params->feats->empty() && params->feats->size() % n_col == 0);
                    n_rows = (int) (params->feats->size() / n_col);
                }
                builder = std::make_unique<fusion_mtmd_graph_yue2_gen>(ctx, img, gen_process, n_rows);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN:
            {
                using g = fusion_mtmd_graph_music3_gen;
                const auto gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                // row size of the input of each process; the reserve pass builds GEN_CODE with one row
                size_t n_col = (size_t) ctx->model.hparams.n_embd;
                if (gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_FLOW_STEP) {
                    n_col = 2 * (size_t) ctx->model.music3.pre_w->ne[0];
                } else if (gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV) {
                    n_col = g::n_latent;
                }
                int n_rows = 1;
                if (params && params->feats) {
                    QUANT_TENSOR_ASSERT(!params->feats->empty() && params->feats->size() % n_col == 0);
                    n_rows = (int) (params->feats->size() / n_col);
                }
                const int   n_out     = gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_FLOW_COND ? (int) g::latent_frames(n_rows) : 0;
                const float cfg_scale = params ? params->cfg_scale : 1.0f;
                const float temp      = params ? params->temp : 1.0f;
                builder = std::make_unique<fusion_mtmd_graph_music3_gen>(ctx, img, gen_process, n_rows, n_out, cfg_scale, temp);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_DRAMA3_GEN:
        case FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_GEN:
            {
                const auto gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                const int64_t n_cb = ctx->model.gen_code_embd_w->ne[2];
                const int n_frames = params && params->codes ? (int) (params->codes->size() / n_cb) : 1;
                const int   top_k = params ? params->top_k : 30;
                const float top_p = params ? params->top_p : 0.9f;
                const float temp  = params ? params->temp  : 1.0f;
                if (ctx->model.proj_type == FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_GEN) {
                    builder = std::make_unique<fusion_mtmd_graph_fish_s2_gen>(ctx, img, gen_process, params ? params->gen_state : nullptr, n_frames, top_k, top_p, temp);
                } else {
                    builder = std::make_unique<fusion_mtmd_graph_drama3_gen>(ctx, img, gen_process, params ? params->gen_state : nullptr, n_frames, top_k, top_p, temp);
                }
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_QWEN3TTS_GEN:
            {
                const auto  gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
                const int   top_k = params ? params->top_k : 50;
                const float top_p = params ? params->top_p : 1.0f;
                builder = std::make_unique<fusion_mtmd_graph_qwen3tts_gen>(ctx, img, gen_process, top_k, top_p);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_SOPRANO:
            {
                const int n_frames = params && params->feats ? (int) (params->feats->size() / ctx->model.hparams.projection_dim) : 2;
                builder = std::make_unique<fusion_mtmd_graph_soprano>(ctx, img, n_frames);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_KOKORO:
            {
                // without a stage (warmup), a short decoder graph: 2 frames, 600 samples each, one STFT row per 5 samples
                const auto * io = params ? params->kokoro : nullptr;
                builder = io ? std::make_unique<fusion_mtmd_graph_kokoro>(ctx, img, (fusion_mtmd_graph_kokoro::stage_type) io->stage, io->n_tok, io->n_frames, io->n_har)
                             : std::make_unique<fusion_mtmd_graph_kokoro>(ctx, img, fusion_mtmd_graph_kokoro::STAGE_DEC, 0, 2, 241);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_TINY_VOCA:
            {
                const auto gen_process = params ? params->gen_process : FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT;
                int n_rows = 1;
                if (params && params->feats) {
                    const size_t n_embd = (size_t) ctx->model.hparams.n_embd;
                    QUANT_TENSOR_ASSERT(!params->feats->empty() && params->feats->size() % n_embd == 0);
                    n_rows = (int) (params->feats->size() / n_embd);
                }
                builder = std::make_unique<fusion_mtmd_graph_tiny_voca>(ctx, img, gen_process, n_rows);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_YOUTUVL:
            {
                builder = std::make_unique<fusion_mtmd_graph_youtuvl>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_YASA2:
            {
                builder = std::make_unique<fusion_mtmd_graph_yasa2>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_PARAKEET:
            {
                builder = std::make_unique<fusion_mtmd_graph_parakeet>(ctx, img);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
            {
                builder = std::make_unique<fusion_mtmd_graph_nemotron_transcribe>(ctx, img, params ? params->enc_state : nullptr);
            } break;
        case FUSION_MTMD_PROJECTOR_TYPE_GRANITE4_VISION:
            {
                builder = std::make_unique<fusion_mtmd_graph_granite4_vision>(ctx, img);
            } break;
        default:
            QUANT_TENSOR_ABORT("missing cgraph builder");
    }

    builder->img_batch = &imgs;

    // NOT-IMPLEMENTED-TRACKED[E-031]: n_batch is derived from entry count;
    // per-entry temporal-merge shape handling (QWEN_VIDEO) still needs
    // graph-level work beyond this assignment.
    builder->n_batch = imgs.entries.size();

    return builder;
}
