/*
 * Ported from tools/mtmd/models/zonos3-spkenc.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// zonos3 speaker encoder: MECT-B2 + ASTP pooling (ownmect_s2), then the speaker projection of the backbone
// ported from the reference quant_tensor runtime (spk-encoder.cpp)

namespace {

constexpr int kHidden   = 64;
constexpr int kFeat     = 2560;
constexpr int kHeads    = 4;
constexpr int kExperts  = 4;
constexpr int kPosK     = 113;

// per block: cnn depth, stride f, stride t
struct mect_block { int cnn, s_f, s_t; };
const std::vector<std::vector<mect_block>> & mect_b2() {
    static const std::vector<std::vector<mect_block>> cfg = {
        { {3, 1, 1}, {3, 1, 1} },
        { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
        { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
        { {3, 2, 1}, {2, 1, 2}, {2, 1, 2} },
    };
    return cfg;
}

} // namespace

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::W(const std::string & name) const {
    return model.zonos3_spk.at("a.spk." + name);
}

bool fusion_mtmd_graph_zonos3_spkenc::has(const std::string & name) const {
    return model.zonos3_spk.count("a.spk." + name) > 0;
}

// [C] as a per-channel broadcast over a [T, F, C] activation
quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::chan(quant_tensor_tensor * v) const {
    return quant_tensor_reshape_4d(ctx0, v, 1, 1, v->ne[0], 1);
}

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::bn(quant_tensor_tensor * x, const std::string & p) const {
    return quant_tensor_add(ctx0, quant_tensor_mul(ctx0, x, chan(W(p + ".scale"))), chan(W(p + ".shift")));
}

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::conv(quant_tensor_tensor * x, const std::string & p, int s_t, int s_f, bool bias, int pad) const {
    quant_tensor_tensor * y = quant_tensor_conv_2d_direct(ctx0, W(p + ".weight"), x, s_t, s_f, pad, pad, 1, 1);
    return bias ? quant_tensor_add(ctx0, y, chan(W(p + ".bias"))) : y;
}

// grouped 3x3 conv as one depthwise conv per input slot of a group
quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::grouped3x3(quant_tensor_tensor * x, const std::string & p, int s_t, int s_f) const {
    int n_slot = 0;
    while (has(p + ".w" + std::to_string(n_slot))) {
        n_slot++;
    }
    const int64_t T  = x->ne[0];
    const int64_t F  = x->ne[1];
    const int64_t IC = x->ne[2];
    const int64_t OC = W(p + ".w0")->ne[3];
    const int64_t G  = IC / n_slot;
    const int64_t B  = OC / G;
    quant_tensor_tensor * x4 = quant_tensor_reshape_4d(ctx0, x, T, F, n_slot, G);
    quant_tensor_tensor * y  = nullptr;
    for (int j = 0; j < n_slot; j++) {
        quant_tensor_tensor * xj = x;
        if (n_slot > 1 || B > 1) {
            quant_tensor_tensor * slot = quant_tensor_view_4d(ctx0, x4, T, F, 1, G, x4->nb[1], x4->nb[2], x4->nb[3], (size_t) j * x4->nb[2]);
            xj = quant_tensor_reshape_3d(ctx0, quant_tensor_repeat_4d(ctx0, slot, T, F, B, G), T, F, OC);
        }
        quant_tensor_tensor * t = quant_tensor_conv_2d_dw_direct(ctx0, W(p + ".w" + std::to_string(j)), xj, s_t, s_f, 1, 1, 1, 1);
        y = y ? quant_tensor_add(ctx0, y, t) : t;
    }
    return y;
}

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::res_block(quant_tensor_tensor * x, const std::string & q, int s_f, int s_t) const {
    quant_tensor_tensor * t = grouped3x3(x, q + "conv1", s_t, s_f);
    t = quant_tensor_relu(ctx0, bn(conv(t, q + "pw1", 1, 1, true, 0), q + "bn1"));
    t = grouped3x3(t, q + "conv2", 1, 1);
    t = quant_tensor_relu(ctx0, bn(conv(t, q + "pw2", 1, 1, true, 0), q + "bn2"));
    quant_tensor_tensor * sc = x;
    if (has(q + "sc.weight")) {
        sc = bn(conv(x, q + "sc", s_t, s_f, false, 0), q + "sc.bn");
    }
    return quant_tensor_add(ctx0, t, sc);
}

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::linear(quant_tensor_tensor * x, const std::string & p) const {
    return quant_tensor_add(ctx0, quant_tensor_mul_mat(ctx0, W(p + ".weight"), x), W(p + ".bias"));
}

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::layer_norm(quant_tensor_tensor * x, const std::string & p) const {
    return quant_tensor_add(ctx0, quant_tensor_mul(ctx0, quant_tensor_norm(ctx0, x, 1e-6f), W(p + ".weight")), W(p + ".bias"));
}

// [T, F, C] -> [F*C, T], k = f*C + c
quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::flatten(quant_tensor_tensor * x) const {
    const int64_t T = x->ne[0], F = x->ne[1], C = x->ne[2];
    return quant_tensor_reshape_2d(ctx0, quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, x, 2, 1, 0, 3)), F * C, T);
}

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::unflatten(quant_tensor_tensor * x, int64_t F, int64_t C) const {
    return quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, quant_tensor_reshape_3d(ctx0, x, C, F, x->ne[1]), 2, 1, 0, 3));
}

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::attention(quant_tensor_tensor * h, const std::string & p) const {
    const int64_t T  = h->ne[1];
    const int     hd = kHidden / kHeads;
    quant_tensor_tensor * q = quant_tensor_scale(ctx0, linear(h, p + "attn.q"), 1.0f / sqrtf((float) hd));
    quant_tensor_tensor * k = linear(h, p + "attn.k");
    quant_tensor_tensor * v = linear(h, p + "attn.v");
    auto heads = [&](quant_tensor_tensor * z) { // [64, T] -> [hd, T, n_head]
        return quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, quant_tensor_reshape_3d(ctx0, z, hd, kHeads, T), 0, 2, 1, 3));
    };
    quant_tensor_tensor * qp = heads(q);
    quant_tensor_tensor * kp = heads(k);
    quant_tensor_tensor * vt = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, heads(v), 1, 0, 2, 3)); // [T, hd, n_head]
    // queries in blocks, so long clips do not need a T x T score matrix per head
    quant_tensor_tensor * o = nullptr;
    for (int64_t a = 0; a < T; a += 512) {
        const int64_t nq = std::min<int64_t>(512, T - a);
        quant_tensor_tensor * qb    = quant_tensor_view_3d(ctx0, qp, hd, nq, kHeads, qp->nb[1], qp->nb[2], (size_t) a * qp->nb[1]);
        quant_tensor_tensor * score = quant_tensor_soft_max(ctx0, quant_tensor_mul_mat(ctx0, kp, qb)); // [T, nq, n_head]
        quant_tensor_tensor * ob    = quant_tensor_mul_mat(ctx0, vt, score);                   // [hd, nq, n_head]
        ob = quant_tensor_reshape_2d(ctx0, quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, ob, 0, 2, 1, 3)), kHidden, nq);
        o = o ? quant_tensor_concat(ctx0, o, ob, 1) : ob;
    }
    return linear(o, p + "attn.o");
}

// soft MoE: all experts run, weighted by the router
quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::moe_ffn(quant_tensor_tensor * h, const std::string & p) const {
    quant_tensor_tensor * r = quant_tensor_soft_max(ctx0, quant_tensor_mul_mat(ctx0, W(p + "moe.gate.weight"), h)); // [n_expert, T]
    quant_tensor_tensor * e = quant_tensor_gelu(ctx0, quant_tensor_mul_mat(ctx0, W(p + "moe.experts.weight"), h));  // [64 * n_expert, T]
    quant_tensor_tensor * mix = nullptr;
    for (int i = 0; i < kExperts; i++) {
        quant_tensor_tensor * ei = quant_tensor_view_2d(ctx0, e, kHidden, e->ne[1], e->nb[1], (size_t) i * kHidden * quant_tensor_element_size(e));
        quant_tensor_tensor * ri = quant_tensor_view_2d(ctx0, r, 1, r->ne[1], r->nb[1], (size_t) i * quant_tensor_element_size(r));
        quant_tensor_tensor * t  = quant_tensor_mul(ctx0, ei, ri);
        mix = mix ? quant_tensor_add(ctx0, mix, t) : t;
    }
    return linear(quant_tensor_gelu(ctx0, mix), p + "ffn_out");
}

quant_tensor_tensor * fusion_mtmd_graph_zonos3_spkenc::pos_conv(quant_tensor_tensor * h, const std::string & p) const {
    const int64_t T = h->ne[1];
    quant_tensor_tensor * ht = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, h));               // [T, 64]
    ht = quant_tensor_pad_ext(ctx0, ht, kPosK / 2, kPosK / 2, 0, 0, 0, 0, 0, 0);        // [T + K - 1, 64]
    quant_tensor_tensor * acc = quant_tensor_ssm_conv(ctx0, quant_tensor_reshape_3d(ctx0, ht, ht->ne[0], kHidden, 1), W(p + "pos.dw.weight")); // [64, T, 1]
    acc = quant_tensor_add(ctx0, quant_tensor_reshape_2d(ctx0, acc, kHidden, T), W(p + "pos.dw.bias"));
    acc = quant_tensor_add(ctx0, quant_tensor_mul(ctx0, acc, W(p + "pos.bn.scale")), W(p + "pos.bn.shift"));
    acc = quant_tensor_gelu_erf(ctx0, acc);
    return linear(acc, p + "pos.pw");
}

quant_tensor_cgraph * fusion_mtmd_graph_zonos3_spkenc::build() {
    const int64_t T = img.nx();
    const int64_t n_mel = img.ny();

    quant_tensor_tensor * inp = quant_tensor_new_tensor_4d(ctx0, QUANT_TENSOR_TYPE_F32, T, n_mel, 1, 1);
    quant_tensor_set_name(inp, "inp_raw");
    quant_tensor_set_input(inp);

    quant_tensor_tensor * x  = bn(conv(inp, "fe.head.conv", 1, 1, true, 1), "fe.head.bn"); // [T, F, C]
    quant_tensor_tensor * xf = flatten(x);
    std::vector<quant_tensor_tensor *> feats;
    const auto & stages = mect_b2();
    for (size_t s = 0; s < stages.size(); s++) {
        for (size_t k = 0; k < stages[s].size(); k++) {
            const auto & b = stages[s][k];
            const std::string p = "fe.b" + std::to_string(s + 1) + "." + std::to_string(k) + ".";
            quant_tensor_tensor * y = x;
            for (int r = 0; r < b.cnn; r++) {
                y = res_block(y, p + "cnn." + std::to_string(r) + ".", r == 0 ? b.s_f : 1, r == 0 ? b.s_t : 1);
            }
            if (has(p + "reduce.weight")) {
                y = bn(conv(y, p + "reduce", 1, 1, true, 0), p + "reduce.bn");
            }
            const int64_t F2 = y->ne[1], C2 = y->ne[2];
            quant_tensor_tensor * x2 = flatten(y); // [2560, T']
            quant_tensor_tensor * h  = layer_norm(linear(x2, p + "rproj"), p + "rproj.ln");
            h = quant_tensor_add(ctx0, h, pos_conv(h, p));
            h = layer_norm(quant_tensor_add(ctx0, h, attention(h, p)), p + "ln1");
            h = layer_norm(quant_tensor_add(ctx0, h, moe_ffn(h, p)), p + "ln2");
            quant_tensor_tensor * e = quant_tensor_add(ctx0, linear(h, p + "eproj"), x2);
            if (b.s_t > 1) {
                // nearest upsampling back to the input frames
                const int64_t Tp = e->ne[1];
                e = quant_tensor_repeat_4d(ctx0, quant_tensor_reshape_3d(ctx0, e, kFeat, 1, Tp), kFeat, b.s_t, Tp, 1);
                e = quant_tensor_view_2d(ctx0, quant_tensor_reshape_2d(ctx0, e, kFeat, (int64_t) b.s_t * Tp), kFeat, T, e->nb[1], 0);
            }
            xf = quant_tensor_add(ctx0, e, xf);
            x  = unflatten(xf, F2, C2);
        }
        feats.push_back(xf);
    }

    quant_tensor_tensor * dense = W("fe.dense_w"); // [2560, n_stage]
    quant_tensor_tensor * fused = nullptr;
    for (size_t s = 0; s < feats.size(); s++) {
        quant_tensor_tensor * t = quant_tensor_mul(ctx0, feats[s], quant_tensor_view_2d(ctx0, dense, kFeat, 1, dense->nb[1], s * dense->nb[1]));
        fused = fused ? quant_tensor_add(ctx0, fused, t) : t;
    }

    // ASTP: attention-weighted mean and std over time
    quant_tensor_tensor * att   = linear(quant_tensor_tanh(ctx0, linear(fused, "pool.l1")), "pool.l2");   // [2560, T]
    quant_tensor_tensor * alpha = quant_tensor_soft_max(ctx0, quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, att))); // [T, 2560]
    quant_tensor_tensor * xt    = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, fused));                    // [T, 2560]
    quant_tensor_tensor * mean  = quant_tensor_sum_rows(ctx0, quant_tensor_mul(ctx0, alpha, xt));                  // [1, 2560]
    quant_tensor_tensor * sq    = quant_tensor_sum_rows(ctx0, quant_tensor_mul(ctx0, alpha, quant_tensor_mul(ctx0, xt, xt)));
    quant_tensor_tensor * var   = quant_tensor_sub(ctx0, sq, quant_tensor_mul(ctx0, mean, mean));
    quant_tensor_tensor * stdv  = quant_tensor_sqrt(ctx0, quant_tensor_clamp(ctx0, var, 1e-7f, 3.0e38f));
    quant_tensor_tensor * pooled = quant_tensor_concat(ctx0, quant_tensor_reshape_2d(ctx0, mean, kFeat, 1), quant_tensor_reshape_2d(ctx0, stdv, kFeat, 1), 0);
    pooled = quant_tensor_add(ctx0, quant_tensor_mul(ctx0, pooled, W("bn.scale")), W("bn.shift"));
    quant_tensor_tensor * spk = quant_tensor_mul_mat(ctx0, W("linear.weight"), pooled); // [192, 1], not normalized
    cb(spk, "spk_embd", -1);

    quant_tensor_tensor * out = linear(spk, "proj"); // speaker row of the prompt
    quant_tensor_build_forward_expand(gf, out);
    return gf;
}
