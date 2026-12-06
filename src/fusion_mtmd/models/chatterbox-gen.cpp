/*
 * Ported from tools/mtmd/models/chatterbox-gen.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// Chatterbox generation graphs: flow encoder, cfm estimator, s3 tokenizer and hift vocoder

// x [C, T]: y = W x + b with torch Linear weights stored as [in, out]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox_base::cbx_linear(quant_tensor_tensor * w, quant_tensor_tensor * b, quant_tensor_tensor * x) const {
    quant_tensor_tensor * y = quant_tensor_mul_mat(ctx0, w, x);
    if (b) {
        y = quant_tensor_add(ctx0, y, b);
    }
    return y;
}

// conv1d over time with asymmetric zero padding: x [C, T] -> [OC, T_out], kernel [K, IC, OC]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox_base::cbx_conv1d(quant_tensor_tensor * k, quant_tensor_tensor * b, quant_tensor_tensor * x,
                                                     int stride, int pad_l, int pad_r) const {
    quant_tensor_tensor * xt = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x)); // [T, C]
    if (pad_l > 0 || pad_r > 0) {
        xt = quant_tensor_pad_ext(ctx0, xt, pad_l, pad_r, 0, 0, 0, 0, 0, 0);
    }
    quant_tensor_tensor * y = quant_tensor_conv_1d(ctx0, k, xt, stride, 0, 1); // [T_out, OC]
    y = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, y));              // [OC, T_out]
    if (b) {
        y = quant_tensor_add(ctx0, y, b);
    }
    return y;
}

// x [C, T] -> symmetric-padded dilated conv -> [OC, T]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox_base::cbx_conv1d_dil(quant_tensor_tensor * k, quant_tensor_tensor * b, quant_tensor_tensor * x,
                                                         int pad, int dil) const {
    quant_tensor_tensor * xt = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));
    quant_tensor_tensor * y = quant_tensor_conv_1d(ctx0, k, xt, 1, pad, dil);
    y = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, y));
    if (b) {
        y = quant_tensor_add(ctx0, y, b);
    }
    return y;
}

// Transformer-XL relative shift: bd [2T-1, T, H] -> [T, T, H] with out[j, i, h] = bd[(T-1) - i + j, i, h]
// same buffer walk as the espnet rel_shift: pad one column, drop the first row, keep the first T columns
static quant_tensor_tensor * cbx_rel_shift(quant_tensor_context * ctx0, quant_tensor_tensor * bd, int T) {
    const int H = (int) bd->ne[2];
    quant_tensor_tensor * p = quant_tensor_pad_ext(ctx0, bd, 1, 0, 0, 0, 0, 0, 0, 0);          // [2T, T, H]
    p = quant_tensor_reshape_3d(ctx0, p, T, 2 * T, H);                                // [T, 2T, H]
    p = quant_tensor_view_3d(ctx0, p, T, 2 * T - 1, H, p->nb[1], p->nb[2], p->nb[1]); // drop first row
    p = quant_tensor_cont(ctx0, p);
    p = quant_tensor_reshape_3d(ctx0, p, 2 * T - 1, T, H);                            // [2T-1, T, H]
    p = quant_tensor_view_3d(ctx0, p, T, T, H, p->nb[1], p->nb[2], 0);                // first T columns
    return quant_tensor_cont(ctx0, p);
}

// espnet rel-pos self attention block, pre-norm, x [512, T], pos [512, 2T-1]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox::enc_layer(const fusion_mtmd_chatterbox::enc_layer & l, quant_tensor_tensor * x,
                                               quant_tensor_tensor * pos, int T) {
    const int n_head = 8;
    const int d_head = 64;
    const float scale = 1.0f / sqrtf((float) d_head);

    quant_tensor_tensor * res = x;
    quant_tensor_tensor * cur = build_norm(x, l.norm_mha_w, l.norm_mha_b, NORM_TYPE_NORMAL, 1e-5f, -1);

    quant_tensor_tensor * q = cbx_linear(l.attn_q_w, l.attn_q_b, cur);
    quant_tensor_tensor * k = cbx_linear(l.attn_k_w, l.attn_k_b, cur);
    quant_tensor_tensor * v = cbx_linear(l.attn_v_w, l.attn_v_b, cur);
    quant_tensor_tensor * pe = cbx_linear(l.attn_pos_w, nullptr, pos); // [512, 2T-1]

    q = quant_tensor_reshape_3d(ctx0, q, d_head, n_head, T);
    k = quant_tensor_reshape_3d(ctx0, k, d_head, n_head, T);
    v = quant_tensor_reshape_3d(ctx0, v, d_head, n_head, T);
    pe = quant_tensor_reshape_3d(ctx0, pe, d_head, n_head, 2 * T - 1);

    quant_tensor_tensor * u = l.attn_pos_bias_u; // [64, 8]
    quant_tensor_tensor * w = l.attn_pos_bias_v;

    quant_tensor_tensor * qu = quant_tensor_add(ctx0, q, quant_tensor_reshape_3d(ctx0, u, d_head, n_head, 1));
    quant_tensor_tensor * qv = quant_tensor_add(ctx0, q, quant_tensor_reshape_3d(ctx0, w, d_head, n_head, 1));

    // per head: [64, T] tensors, scores [T(k), T(q)]
    qu = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, qu, 0, 2, 1, 3)); // [64, T, 8]
    qv = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, qv, 0, 2, 1, 3));
    k  = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, k,  0, 2, 1, 3));
    v  = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, v,  0, 2, 1, 3));
    pe = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, pe, 0, 2, 1, 3)); // [64, 2T-1, 8]

    quant_tensor_tensor * ac = quant_tensor_mul_mat(ctx0, k, qu);   // [T(k), T(q), 8]
    quant_tensor_tensor * bd = quant_tensor_mul_mat(ctx0, pe, qv);  // [2T-1, T(q), 8]
    bd = cbx_rel_shift(ctx0, bd, T);                // [T(k), T(q), 8]

    quant_tensor_tensor * scores = quant_tensor_scale(ctx0, quant_tensor_add(ctx0, ac, bd), scale);
    quant_tensor_tensor * probs = quant_tensor_soft_max(ctx0, scores);

    quant_tensor_tensor * o = quant_tensor_mul_mat(ctx0, quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, v)), probs); // [64, T, 8]
    o = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, o, 0, 2, 1, 3));                                 // [64, 8, T]
    o = quant_tensor_reshape_2d(ctx0, o, n_head * d_head, T);
    o = cbx_linear(l.attn_out_w, l.attn_out_b, o);
    x = quant_tensor_add(ctx0, res, o);

    res = x;
    cur = build_norm(x, l.norm_ff_w, l.norm_ff_b, NORM_TYPE_NORMAL, 1e-5f, -1);
    cur = cbx_linear(l.ffn_1_w, l.ffn_1_b, cur);
    cur = quant_tensor_silu(ctx0, cur); // swish
    cur = cbx_linear(l.ffn_2_w, l.ffn_2_b, cur);
    x = quant_tensor_add(ctx0, res, cur);
    return x;
}

// mish = x * tanh(softplus(x))
static quant_tensor_tensor * cbx_mish(quant_tensor_context * ctx0, quant_tensor_tensor * x) {
    return quant_tensor_mul(ctx0, x, quant_tensor_tanh(ctx0, quant_tensor_softplus(ctx0, x)));
}

// causal block: conv k3 left-padded, layer norm over channels, mish; x [C, T]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox::causal_block(const fusion_mtmd_chatterbox::causal_block & b, quant_tensor_tensor * x) {
    x = cbx_conv1d(b.conv_w, b.conv_b, x, 1, (int) b.conv_w->ne[0] - 1, 0);
    x = build_norm(x, b.norm_w, b.norm_b, NORM_TYPE_NORMAL, 1e-5f, -1);
    return cbx_mish(ctx0, x);
}

// resnet block with time conditioning; x [C, T], temb [1024]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox::resnet(const fusion_mtmd_chatterbox::resnet & r, quant_tensor_tensor * x, quant_tensor_tensor * temb) {
    quant_tensor_tensor * h = causal_block(r.block1, x);
    quant_tensor_tensor * tproj = cbx_linear(r.mlp_w, r.mlp_b, cbx_mish(ctx0, temb));
    h = quant_tensor_add(ctx0, h, tproj); // broadcast [256, 1] over T
    h = causal_block(r.block2, h);
    quant_tensor_tensor * res = cbx_conv1d(r.res_conv_w, r.res_conv_b, x, 1, 0, 0);
    return quant_tensor_add(ctx0, h, res);
}

// diffusers-style transformer block, full attention; x [256, T]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox::tfm_block(const fusion_mtmd_chatterbox::tfm_block & b, quant_tensor_tensor * x) {
    const int n_head = 8;
    const int d_head = 64;
    const int T = (int) x->ne[1];

    quant_tensor_tensor * cur = build_norm(x, b.norm1_w, b.norm1_b, NORM_TYPE_NORMAL, 1e-5f, -1);
    quant_tensor_tensor * q = quant_tensor_reshape_3d(ctx0, quant_tensor_mul_mat(ctx0, b.attn_q_w, cur), d_head, n_head, T);
    quant_tensor_tensor * k = quant_tensor_reshape_3d(ctx0, quant_tensor_mul_mat(ctx0, b.attn_k_w, cur), d_head, n_head, T);
    quant_tensor_tensor * v = quant_tensor_reshape_3d(ctx0, quant_tensor_mul_mat(ctx0, b.attn_v_w, cur), d_head, n_head, T);
    x = quant_tensor_add(ctx0, x, build_attn(b.attn_out_w, b.attn_out_b, q, k, v, nullptr, 1.0f / sqrtf((float) d_head), -1));

    cur = build_norm(x, b.norm3_w, b.norm3_b, NORM_TYPE_NORMAL, 1e-5f, -1);
    cur = cbx_linear(b.ff_in_w, b.ff_in_b, cur);
    cur = quant_tensor_gelu_erf(ctx0, cur);
    cur = cbx_linear(b.ff_out_w, b.ff_out_b, cur);
    return quant_tensor_add(ctx0, x, cur);
}

// one estimator evaluation; x_noise, mu, cond [80, T], spks [80], temb [1024]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox::estimator(quant_tensor_tensor * x_noise, quant_tensor_tensor * mu, quant_tensor_tensor * spks,
                                               quant_tensor_tensor * cond, quant_tensor_tensor * temb, int T) {
    const auto & c = model.cbx;

    // channels live on ne0, time on ne1: pack along ne0
    quant_tensor_tensor * x = quant_tensor_concat(ctx0, x_noise, mu, 0);                   // [160, T]
    quant_tensor_tensor * spks_b = quant_tensor_repeat(ctx0, quant_tensor_reshape_2d(ctx0, spks, 80, 1), quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 80, T));
    x = quant_tensor_concat(ctx0, x, spks_b, 0);                                   // [240, T]
    x = quant_tensor_concat(ctx0, x, cond, 0);                                     // [320, T]
    x = quant_tensor_cont(ctx0, x);

    // down
    quant_tensor_tensor * skip;
    x = resnet(c.est_down.res, x, temb);
    for (const auto & b : c.est_down.tfm) {
        x = tfm_block(b, x);
    }
    skip = x;
    x = cbx_conv1d(c.est_down.conv_w, c.est_down.conv_b, x, 1, (int) c.est_down.conv_w->ne[0] - 1, 0);

    // mid
    for (const auto & m : c.est_mid) {
        x = resnet(m.res, x, temb);
        for (const auto & b : m.tfm) {
            x = tfm_block(b, x);
        }
    }

    // up with skip
    x = quant_tensor_concat(ctx0, x, skip, 0);                                     // [512, T]
    x = resnet(c.est_up.res, x, temb);
    for (const auto & b : c.est_up.tfm) {
        x = tfm_block(b, x);
    }
    x = cbx_conv1d(c.est_up.conv_w, c.est_up.conv_b, x, 1, (int) c.est_up.conv_w->ne[0] - 1, 0);

    x = causal_block(c.est_final_block, x);
    x = cbx_conv1d(c.est_final_proj_w, c.est_final_proj_b, x, 1, 0, 0);    // [80, T]
    return x;
}

// s3 tokenizer encoder: log-mel [T, 128] -> fsq code [8, T / 4], rounded to base 3 tokens on the host
quant_tensor_cgraph * fusion_mtmd_graph_chatterbox::build_s3tok(int T) {
    const auto & c = model.cbx;
    const int n_head = 20;
    const int d_head = 64;
    const int T1 = (T - 1) / 2 + 1;
    const int T2 = (T1 - 1) / 2 + 1;

    quant_tensor_tensor * inp = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, T, 128);
    quant_tensor_set_name(inp, "inp_raw");
    quant_tensor_set_input(inp);

    quant_tensor_tensor * pos = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, T2);
    quant_tensor_set_name(pos, "inp_pos");
    quant_tensor_set_input(pos);

    quant_tensor_tensor * x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp)); // [128, T]
    x = cbx_conv1d(c.s3tok_conv1_w, c.s3tok_conv1_b, x, 2, 1, 1);
    x = quant_tensor_gelu_erf(ctx0, x);
    x = cbx_conv1d(c.s3tok_conv2_w, c.s3tok_conv2_b, x, 2, 1, 1);
    x = quant_tensor_gelu_erf(ctx0, x); // [1280, T2]

    for (const auto & blk : c.s3tok_blocks) {
        quant_tensor_tensor * res = x;
        quant_tensor_tensor * cur = build_norm(x, blk.attn_ln_w, blk.attn_ln_b, NORM_TYPE_NORMAL, 1e-5f, -1);
        quant_tensor_tensor * q = cbx_linear(blk.attn_q_w, blk.attn_q_b, cur);
        quant_tensor_tensor * k = quant_tensor_mul_mat(ctx0, blk.attn_k_w, cur);
        quant_tensor_tensor * v = cbx_linear(blk.attn_v_w, blk.attn_v_b, cur);

        // fsmn memory: depthwise conv over time on v plus residual, added to the attention output
        quant_tensor_tensor * fsm = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, v)); // [T2, 1280]
        {
            quant_tensor_tensor * w = blk.fsmn_w;
            quant_tensor_tensor * m = quant_tensor_conv_1d_dw(ctx0, w, fsm, 1, ((int) w->ne[0] - 1) / 2, 1);
            fsm = quant_tensor_add(ctx0, quant_tensor_reshape_2d(ctx0, m, fsm->ne[0], fsm->ne[1]), fsm);
        }
        fsm = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, fsm)); // [1280, T2]

        q = quant_tensor_reshape_3d(ctx0, q, d_head, n_head, T2);
        k = quant_tensor_reshape_3d(ctx0, k, d_head, n_head, T2);
        v = quant_tensor_reshape_3d(ctx0, v, d_head, n_head, T2);
        q = quant_tensor_rope_ext(ctx0, q, pos, nullptr, d_head, QUANT_TENSOR_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = quant_tensor_rope_ext(ctx0, k, pos, nullptr, d_head, QUANT_TENSOR_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        quant_tensor_tensor * o = build_attn(blk.attn_out_w, blk.attn_out_b, q, k, v, nullptr, 1.0f / sqrtf((float) d_head), -1);
        x = quant_tensor_add(ctx0, res, quant_tensor_add(ctx0, o, fsm));

        res = x;
        cur = build_norm(x, blk.mlp_ln_w, blk.mlp_ln_b, NORM_TYPE_NORMAL, 1e-5f, -1);
        cur = cbx_linear(blk.mlp_in_w, blk.mlp_in_b, cur);
        cur = quant_tensor_gelu_erf(ctx0, cur);
        cur = cbx_linear(blk.mlp_out_w, blk.mlp_out_b, cur);
        x = quant_tensor_add(ctx0, res, cur);
    }

    x = cbx_linear(c.s3tok_down_w, c.s3tok_down_b, x); // [8, T2]
    x = quant_tensor_tanh(ctx0, x);

    quant_tensor_set_name(x, "out_fsq");
    quant_tensor_set_output(x);
    quant_tensor_build_forward_expand(gf, x);
    return gf;
}

quant_tensor_cgraph * fusion_mtmd_graph_chatterbox::build() {
    if (gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_TTS_VOCODE) {
        return build_vocoder(vocode_n_mel, vocode_n_stft);
    }
    if (gen_process == FUSION_MTMD_SUBCTX_GEN_PROCESS_TOKENIZE) {
        return build_s3tok(img.nx());
    }
    if (gen_process != FUSION_MTMD_SUBCTX_GEN_PROCESS_TTS) {
        // load-time buffer sizing path
        quant_tensor_tensor * inp = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_F32, 1);
        quant_tensor_set_name(inp, "inp_stub");
        quant_tensor_set_input(inp);
        quant_tensor_tensor * cur = quant_tensor_dup(ctx0, inp);
        quant_tensor_set_name(cur, "out_stub");
        quant_tensor_set_output(cur);
        quant_tensor_build_forward_expand(gf, cur);
        return gf;
    }

    const auto & c = model.cbx;

    const int T1 = n_tokens;      // token-rate length (prompt + generated)
    const int T2 = 2 * n_tokens;  // mel-rate length after the x2 upsample

    quant_tensor_tensor * inp_tokens = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, T1);
    quant_tensor_set_name(inp_tokens, "inp_tokens");
    quant_tensor_set_input(inp_tokens);

    quant_tensor_tensor * pos1 = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 512, 2 * T1 - 1);
    quant_tensor_set_name(pos1, "inp_pos1");
    quant_tensor_set_input(pos1);

    quant_tensor_tensor * pos2 = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 512, 2 * T2 - 1);
    quant_tensor_set_name(pos2, "inp_pos2");
    quant_tensor_set_input(pos2);

    // token embedding
    quant_tensor_tensor * x = quant_tensor_get_rows(ctx0, c.input_embedding_w, inp_tokens); // [512, T1]

    // embed: linear + layer norm, then the espnet xscale
    x = cbx_linear(c.embed_linear_w, c.embed_linear_b, x);
    x = build_norm(x, c.embed_norm_w, c.embed_norm_b, NORM_TYPE_NORMAL, 1e-5f, -1);
    x = quant_tensor_scale(ctx0, x, sqrtf(512.0f));
    cb(x, "fenc_embd", -1);

    // pre-lookahead: conv k=4 right-padded 3, leaky 0.01, conv k=3 left-padded 2, residual
    {
        quant_tensor_tensor * res = x;
        quant_tensor_tensor * cur = cbx_conv1d(c.pre_conv1_w, c.pre_conv1_b, x, 1, 0, 3);
        cur = quant_tensor_leaky_relu(ctx0, cur, 0.01f, false);
        cur = cbx_conv1d(c.pre_conv2_w, c.pre_conv2_b, cur, 1, 2, 0);
        x = quant_tensor_add(ctx0, res, cur);
        cb(x, "fenc_pre_lookahead", -1);
    }

    for (size_t i = 0; i < c.enc.size(); i++) {
        x = enc_layer(c.enc[i], x, pos1, T1);
        cb(x, "fenc_enc", (int) i);
    }

    // upsample x2: nearest repeat, left pad 4, conv k=5
    {
        quant_tensor_tensor * xt = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));            // [T1, 512]
        xt = quant_tensor_interpolate(ctx0, xt, 2 * T1, 512, 1, 1, QUANT_TENSOR_SCALE_MODE_NEAREST);
        xt = quant_tensor_pad_ext(ctx0, xt, 4, 0, 0, 0, 0, 0, 0, 0);
        quant_tensor_tensor * y = quant_tensor_conv_1d(ctx0, c.up_conv_w, xt, 1, 0, 1);
        x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, y));                            // [512, T2]
        x = quant_tensor_add(ctx0, x, c.up_conv_b);
        cb(x, "fenc_upsample", -1);
    }

    // up embed: linear + layer norm + xscale
    x = cbx_linear(c.up_embed_linear_w, c.up_embed_linear_b, x);
    x = build_norm(x, c.up_embed_norm_w, c.up_embed_norm_b, NORM_TYPE_NORMAL, 1e-5f, -1);
    x = quant_tensor_scale(ctx0, x, sqrtf(512.0f));

    for (size_t i = 0; i < c.up_enc.size(); i++) {
        x = enc_layer(c.up_enc[i], x, pos2, T2);
        cb(x, "fenc_up_enc", (int) i);
    }

    x = build_norm(x, c.after_norm_w, c.after_norm_b, NORM_TYPE_NORMAL, 1e-5f, -1);

    // encoder projection to the mel channel count
    quant_tensor_tensor * mu = cbx_linear(c.encoder_proj_w, c.encoder_proj_b, x); // [80, T2]
    cb(mu, "flow_mu", -1);

    // cfm solver unrolled in the graph: meanflow takes 2 euler steps without cfg, its time embeds mix t and r
    // the classic solver takes 10 euler steps on the cosine schedule with cfg 0.7
    const bool meanflow = c.time_embed_mixer_w != nullptr;
    const int n_steps = meanflow ? 2 : 10;

    // span points, same schedule as the host side sinusoid fill in fusion_mtmd-subcontext.cpp
    float span[11];
    for (int i = 0; i <= n_steps; i++) {
        const float u = (float) i / n_steps;
        span[i] = meanflow ? u : 1.0f - cosf(u * (float) M_PI / 2.0f);
    }

    quant_tensor_tensor * noise = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 80, T2);
    quant_tensor_set_name(noise, "inp_noise");
    quant_tensor_set_input(noise);
    // sinusoidal time embeddings, one row per span point
    quant_tensor_tensor * temb_sin = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 320, n_steps + 1);
    quant_tensor_set_name(temb_sin, "inp_temb");
    quant_tensor_set_input(temb_sin);

    auto time_mlp = [&](quant_tensor_tensor * e) {
        e = cbx_linear(c.time_mlp_1_w, c.time_mlp_1_b, e);
        e = quant_tensor_silu(ctx0, e);
        e = cbx_linear(c.time_mlp_2_w, c.time_mlp_2_b, e);
        return e;
    };
    auto span_emb = [&](int i) {
        return quant_tensor_view_2d(ctx0, temb_sin, 320, 1, temb_sin->nb[1], (size_t) i * temb_sin->nb[1]);
    };
    auto step_temb = [&](int i) {
        if (!meanflow) {
            return time_mlp(span_emb(i));
        }
        quant_tensor_tensor * e = quant_tensor_concat(ctx0, time_mlp(span_emb(i)), time_mlp(span_emb(i + 1)), 0); // [2048, 1]
        return quant_tensor_mul_mat(ctx0, c.time_embed_mixer_w, e);                                       // [1024, 1]
    };

    // mel-rate conditions of the voice: prompt features then zeros, and the speaker vector
    quant_tensor_tensor * pf = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 80, n_prompt_mel);
    quant_tensor_set_name(pf, "inp_prompt_feat");
    quant_tensor_set_input(pf);
    quant_tensor_tensor * cond = quant_tensor_pad_ext(ctx0, pf, 0, 0, 0, T2 - n_prompt_mel, 0, 0, 0, 0); // [80, T2]
    // raw 192-dim campplus x-vector, normalized then through the flow speaker affine
    quant_tensor_tensor * xvec = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_F32, 192);
    quant_tensor_set_name(xvec, "inp_xvec");
    quant_tensor_set_input(xvec);
    quant_tensor_tensor * n2 = quant_tensor_sqrt(ctx0, quant_tensor_sum(ctx0, quant_tensor_mul(ctx0, xvec, xvec)));
    quant_tensor_tensor * unit = quant_tensor_div(ctx0, xvec, n2);
    quant_tensor_tensor * spks = cbx_linear(c.spk_affine_w, c.spk_affine_b,
                                    quant_tensor_reshape_2d(ctx0, unit, 192, 1));
    spks = quant_tensor_cont(ctx0, quant_tensor_reshape_1d(ctx0, spks, 80));

    const float cfg = 0.7f;
    quant_tensor_tensor * mu_zero   = meanflow ? nullptr : quant_tensor_scale(ctx0, mu, 0.0f);
    quant_tensor_tensor * cond_zero = meanflow ? nullptr : quant_tensor_scale(ctx0, cond, 0.0f);
    quant_tensor_tensor * spks_zero = meanflow ? nullptr : quant_tensor_scale(ctx0, spks, 0.0f);

    quant_tensor_tensor * mx = noise;
    for (int i = 0; i < n_steps; i++) {
        quant_tensor_tensor * temb = step_temb(i);
        quant_tensor_tensor * d = estimator(mx, mu, spks, cond, temb, T2);
        if (!meanflow) {
            quant_tensor_tensor * du = estimator(mx, mu_zero, spks_zero, cond_zero, temb, T2);
            d = quant_tensor_add(ctx0, quant_tensor_scale(ctx0, d, 1.0f + cfg), quant_tensor_scale(ctx0, du, -cfg));
        }
        mx = quant_tensor_add(ctx0, mx, quant_tensor_scale(ctx0, d, span[i + 1] - span[i]));
        cb(mx, "cfm_step", i);
    }
    quant_tensor_tensor * mel = mx;

    // trim the prompt frames at mel rate
    mel = quant_tensor_view_2d(ctx0, mel, 80, T2 - n_prompt_mel, mel->nb[1], (size_t) n_prompt_mel * mel->nb[1]);
    mel = quant_tensor_cont(ctx0, mel);
    quant_tensor_set_name(mel, "out_mel");
    quant_tensor_set_output(mel);
    quant_tensor_build_forward_expand(gf, mel);

    // f0 predictor on the trimmed mel: 5x (conv k3 same-pad + elu), abs(linear)
    {
        quant_tensor_tensor * fx = mel;
        for (const auto & fc : c.f0_condnet) {
            fx = cbx_conv1d(fc.w, fc.b, fx, 1, 1, 1);
            fx = quant_tensor_elu(ctx0, fx);
        }
        fx = cbx_linear(c.f0_classifier_w, c.f0_classifier_b, fx);
        fx = quant_tensor_abs(ctx0, fx); // [1, T]
        quant_tensor_set_name(fx, "out_f0");
        quant_tensor_set_output(fx);
        quant_tensor_build_forward_expand(gf, fx);
    }
    return gf;
}

// snake activation with per-channel alpha: x + sin^2(alpha x) / alpha
static quant_tensor_tensor * cbx_snake(quant_tensor_context * ctx0, quant_tensor_tensor * x, quant_tensor_tensor * alpha) {
    quant_tensor_tensor * sx = quant_tensor_sin(ctx0, quant_tensor_mul(ctx0, x, alpha));
    sx = quant_tensor_mul(ctx0, sx, sx);
    sx = quant_tensor_div(ctx0, sx, alpha);
    return quant_tensor_add(ctx0, x, sx);
}

// hifigan-snake resblock; kernels with dilations 1/3/5 on convs1, 1 on convs2
quant_tensor_tensor * fusion_mtmd_graph_chatterbox::hift_resblock(const fusion_mtmd_chatterbox::hift_res & r, quant_tensor_tensor * x) {
    static const int dil[3] = {1, 3, 5};
    for (size_t j = 0; j < r.units.size(); j++) {
        const auto & u = r.units[j];
        const int d = dil[j % 3];
        const int p1 = (int) (u.conv1_w->ne[0] - 1) / 2 * d;
        const int p2 = (int) (u.conv2_w->ne[0] - 1) / 2;
        quant_tensor_tensor * xt = cbx_snake(ctx0, x, u.act1_alpha);
        xt = cbx_conv1d_dil(u.conv1_w, u.conv1_b, xt, p1, d);
        xt = cbx_snake(ctx0, xt, u.act2_alpha);
        xt = cbx_conv1d_dil(u.conv2_w, u.conv2_b, xt, p2, 1);
        x = quant_tensor_add(ctx0, x, xt);
    }
    return x;
}

// mel [80, T] + source stft [18, T_stft] -> conv_post output [18, T_stft2]
quant_tensor_cgraph * fusion_mtmd_graph_chatterbox::build_vocoder(int n_mel, int n_stft) {
    const auto & c = model.cbx;

    quant_tensor_tensor * mel = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 80, n_mel);
    quant_tensor_set_name(mel, "inp_mel");
    quant_tensor_set_input(mel);
    quant_tensor_tensor * sstft = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_F32, 18, n_stft);
    quant_tensor_set_name(sstft, "inp_sstft");
    quant_tensor_set_input(sstft);

    quant_tensor_tensor * x = cbx_conv1d_dil(c.hift_pre_w, c.hift_pre_b, mel, 3, 1);

    for (size_t i = 0; i < c.hift_ups.size(); i++) {
        const auto & up = c.hift_ups[i];
        quant_tensor_tensor * uk = up.up_w;
        const int K = (int) uk->ne[0];
        const int S = K / 2;
        const int P = (K - S) / 2;

        x = quant_tensor_leaky_relu(ctx0, x, 0.1f, false);
        // conv transpose then trim the torch padding P on both sides
        quant_tensor_tensor * xt = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));
        xt = quant_tensor_conv_transpose_1d(ctx0, uk, xt, S, 0, 1);
        xt = quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, xt, xt->ne[0] - 2 * P, xt->ne[1], xt->nb[1], (size_t) P * quant_tensor_element_size(xt)));
        x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, xt));
        x = quant_tensor_add(ctx0, x, up.up_b);

        const bool is_last = i + 1 == c.hift_ups.size();
        if (is_last) {
            quant_tensor_tensor * xr = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));
            xr = quant_tensor_pad_reflect_1d(ctx0, xr, 1, 0);
            x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, xr));
        }

        // source injection: strided conv on the source stft, one resblock
        quant_tensor_tensor * sk = up.source_down_w;
        const int SK = (int) sk->ne[0];
        const int SS = SK > 1 ? SK / 2 : 1;
        const int SP = SK > 1 ? SS / 2 : 0;
        quant_tensor_tensor * si;
        {
            quant_tensor_tensor * st = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, sstft));
            st = quant_tensor_conv_1d(ctx0, sk, st, SS, SP, 1);
            si = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, st));
            si = quant_tensor_add(ctx0, si, up.source_down_b);
        }
        si = hift_resblock(up.source_res, si);
        // align lengths: the reflection pad on the last stage adds one step
        if ((int) si->ne[1] != (int) x->ne[1]) {
            const int n = (int) std::min(si->ne[1], x->ne[1]);
            si = quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, si, si->ne[0], n, si->nb[1], 0));
            x  = quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, x,  x->ne[0],  n, x->nb[1],  0));
        }
        x = quant_tensor_add(ctx0, x, si);

        quant_tensor_tensor * acc = hift_resblock(up.res_0, x);
        acc = quant_tensor_add(ctx0, acc, hift_resblock(up.res_1, x));
        acc = quant_tensor_add(ctx0, acc, hift_resblock(up.res_2, x));
        x = quant_tensor_scale(ctx0, acc, 1.0f / 3.0f);
    }

    x = quant_tensor_leaky_relu(ctx0, x, 0.01f, false);
    x = cbx_conv1d_dil(c.hift_post_w, c.hift_post_b, x, 3, 1);
    quant_tensor_set_name(x, "out_spec");
    quant_tensor_set_output(x);
    quant_tensor_build_forward_expand(gf, x);
    return gf;
}
