// limite.cpp - Limite decoder (value embeddings, XSA, MUDD taps).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, limite). Changed:
// Fusion naming (FusionLimiteModel); loaders over FusionArchLoader;
// graph recorded on FusionArchGraphContext IR: weightless RMS norms
// everywhere (incl. Q/K and the final norm), per-token value
// embeddings gated into V, exclusive self-attention (XSA) projection
// removal, per-head output gate, learned residual scales, dense
// MUDD cross-layer taps mixing recorded layer inputs (the upstream
// fused dsv4_hc_pre tap mix is recorded as the equivalent explicit
// mul/permute/sum_rows form), SWA pattern 4 with RoPE only on SWA
// layers, and final logit sigmoid capping. MUDD gelu_erf uses the
// shared gelu op. C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionLimiteModelGraph final : public FusionArchGraphContext {
public:
    FusionLimiteModelGraph(const FusionLimiteModel& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams), limite_(model) { build(); }

private:
    const FusionLimiteModel& limite_;

    FusionTensor weightless_norm(FusionTensor x, int il) {
        return build_norm(std::move(x), FusionTensor::absent(), FusionTensor::absent(), FusionNormType::kRms, il);
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd = hp.n_embd;
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t head_dim = hp.n_embd_head_v();
        const int64_t n_taps = hp.n_mudd_taps;
        const int64_t nt = n_tokens();

        if (head_dim != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("limite graph: head k/v mismatch");
        }

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        // Value embeddings looked up by token id (upstream inp_ve).
        FusionTensor inp_ve = get_rows(limite_.value_embd(), input_tensor("inp_tokens", nt));
        inp_ve = reshape_3d(std::move(inp_ve), head_dim, n_head_kv, nt);
        cb(inp_ve, "inp_ve", -1);

        inpL = weightless_norm(std::move(inpL), -1);
        cb(inpL, "inp_norm", -1);

        // hist[il] is the input of layer il, read by the MUDD taps of
        // later layers (recorded graph tensors, no runtime input).
        std::vector<FusionTensor> hist;
        hist.reserve(static_cast<size_t>(n_layer));

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            const uint32_t ilu = static_cast<uint32_t>(il);
            hist.push_back(inpL);

            FusionTensor resid = inpL;
            FusionTensor cur = inpL;

            if (layer.t("mudd_up").present) {
                FusionTensor w = weightless_norm(inpL, il);
                w = gelu(build_lora_mm(layer.t("mudd_down"), w));
                w = add(build_lora_mm(layer.t("mudd_up"), w), layer.t("mudd_up_b"));
                cb(w, "mudd_w", il);

                FusionTensor stack;
                for (int64_t j = 0; j < n_taps; ++j) {
                    const int32_t tap = hp.mudd_tap_idx.at(static_cast<size_t>(il) * static_cast<size_t>(n_taps) +
                                                           static_cast<size_t>(j));
                    if (tap < 0 || tap > il) {
                        throw std::runtime_error("limite graph: mudd tap index out of range");
                    }
                    FusionTensor h = reshape_3d(hist.at(static_cast<size_t>(tap)), n_embd, 1, nt);
                    stack = stack.present ? concat(stack, h, 1) : h;
                }
                auto mix = [&](int64_t offset) {
                    FusionTensor wj = view_3d(w, 1, n_taps, nt, w.nb_dim(0), w.nb_dim(1), offset);
                    FusionTensor m = cont(permute(mul(stack, wj), 1, 0, 2, 3));
                    return reshape_2d(sum_rows(m), n_embd, nt);
                };
                cur = mix(0);
                resid = mix(n_taps * w.nb_dim(0));
                cb(cur, "mudd_attn", il);
                cb(resid, "mudd_resid", il);
            }

            FusionTensor attn_in = weightless_norm(cur, il);
            cb(attn_in, "attn_norm", il);

            {
                auto qkv = build_qkv(layer, attn_in, head_dim, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                if (layer.t("attn_ve_gate").present) {
                    FusionTensor gate = sigmoid(build_lora_mm(layer.t("attn_ve_gate"), attn_in));
                    gate = reshape_3d(gate, 1, n_head_kv, nt);
                    v = add(v, mul(inp_ve, gate));
                    cb(v, "Vcur_ve", il);
                }

                q = weightless_norm(q, il);
                k = weightless_norm(k, il);
                cb(q, "Qcur_normed", il);
                cb(k, "Kcur_normed", il);

                // Only the SWA layers carry RoPE (rope_pattern = SWA mask).
                if (hp.has_rope(ilu)) {
                    q = build_rope(q, inp_pos, il);
                    k = build_rope(k, inp_pos, il);
                }
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);

                cur = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v,
                                 hp.f_attention_scale, il, true, FusionTensor::absent(),
                                 static_cast<int64_t>(hp.swa_window(ilu)));
                cb(cur, "attn_raw", il);

                if (layer.t("attn_xsa_alpha").present) {
                    const int64_t n_group = n_head / n_head_kv;
                    FusionTensor y = reshape_4d(cur, head_dim, n_group, n_head_kv, nt);
                    FusionTensor vn = l2_norm(v, hp.f_xsa_eps);
                    vn = reshape_4d(vn, head_dim, 1, n_head_kv, nt);
                    vn = repeat(vn, y);
                    FusionTensor proj = sum_rows(mul(y, vn));
                    proj = mul(proj, reshape_4d(layer.t("attn_xsa_alpha"), 1, n_group, n_head_kv, 1));
                    cur = sub(y, mul(vn, proj));
                    cb(cur, "attn_xsa", il);
                }

                cur = reshape_3d(cur, head_dim, n_head, nt);

                if (layer.t("attn_gate").present) {
                    FusionTensor gate = sigmoid(build_lora_mm(layer.t("attn_gate"), attn_in));
                    cur = mul(cur, reshape_3d(gate, 1, n_head, nt));
                    cb(cur, "attn_gated", il);
                }

                cur = reshape_2d(cur, head_dim * n_head, nt);
                cur = build_lora_mm(layer.t("wo"), cur);
                cb(cur, "attn_out", il);
            }

            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                resid = get_rows(resid, inp_out_ids);
            }

            cur = add(mul(resid, layer.t("attn_resid_scale")), cur);
            cb(cur, "attn_resid", il);

            FusionTensor ffn_inp = cur;
            cur = weightless_norm(cur, il);
            cb(cur, "ffn_norm", il);
            cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                            FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                            FusionFfnAct::kSilu, il);
            cb(cur, "ffn_out", il);
            cur = add(mul(ffn_inp, layer.t("ffn_resid_scale")), cur);
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = weightless_norm(inpL, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;

        cur = build_lora_mm(model().output(), cur);

        // scale * sigmoid((x + shift) / temperature)
        const auto& cap = hp.final_logit_sigmoid_capping;
        if (cap[0] != 0.0f && cap[2] != 0.0f) {
            cur = scale_bias(cur, 1.0f / cap[2], cap[1] / cap[2]);
            cur = sigmoid(cur);
            cur = scale(cur, cap[0]);
        }

        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionLimiteModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("attention.scale", hp.f_attention_scale, true);
    ml.get_f32("attention.xsa_epsilon", hp.f_xsa_eps, false);

    std::vector<float> cap;
    if (ml.get_f32_arr("final_logit_sigmoid_capping", cap, false) && cap.size() == 3) {
        hp.final_logit_sigmoid_capping = {cap[0], cap[1], cap[2]};
    }

    hp.swa_type = FusionArchHyperparams::kSwaStandard;
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    load_swa_pattern(ml, hp, 4, false, true);
    hp.rope_pattern = hp.is_swa_impl;

    uint32_t n_taps = 0;
    ml.get_u32("mudd.tap_count", n_taps, false);
    hp.n_mudd_taps = n_taps;
    if (n_taps > 0) {
        if (n_taps > 1024 || static_cast<uint64_t>(hp.n_layer()) * n_taps > 1024) {
            throw std::runtime_error("limite: n_layer * mudd tap_count exceeds tap table bound");
        }
        ml.get_u32("mudd.feed_forward_length", hp.n_mudd_ff, true);
        ml.get_i32_arr("mudd.tap_indices", hp.mudd_tap_idx, true);
        if (hp.mudd_tap_idx.size() < static_cast<size_t>(hp.n_layer()) * n_taps) {
            throw std::runtime_error("limite: mudd tap_indices shorter than n_layer * tap_count");
        }
    }

    switch (hp.n_layer()) {
        case 48: set_size_label("1B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionLimiteModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv(0);
    const int64_t n_ff = hp.n_ff;
    const int64_t n_taps = hp.n_mudd_taps;
    const int64_t n_mudd = hp.n_mudd_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    value_embd_ = create_tensor("value_embd", {static_cast<int64_t>(hp.n_embd_v_gqa(0)), n_vocab},
                                kTensorRequired);

    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);

        create_qkv_tensors(layer, i, n_embd, static_cast<int64_t>(hp.n_embd_head_k()) * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(il)), static_cast<int64_t>(hp.n_embd_v_gqa(il)),
                           kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i),
                                      {static_cast<int64_t>(hp.n_embd_head_k()) * n_head, n_embd}, kTensorRequired));

        layer.set("attn_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_head}, kTensorNotRequired));
        layer.set("attn_ve_gate", create_tensor(tn("attn_ve_gate", "weight", i), {n_embd, n_head_kv},
                                                kTensorNotRequired));
        layer.set("attn_xsa_alpha", create_tensor(tn("attn_xsa_alpha", "weight", i), {n_head}, kTensorNotRequired));

        layer.set("attn_resid_scale", create_tensor(tn("attn_resid_scale", "weight", i), {1}, kTensorRequired));
        layer.set("ffn_resid_scale", create_tensor(tn("ffn_resid_scale", "weight", i), {1}, kTensorRequired));

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));

        if (n_taps > 0 && hp.mudd_tap_idx.at(static_cast<size_t>(i) * static_cast<size_t>(n_taps)) >= 0) {
            layer.set("mudd_down", create_tensor(tn("mudd_down", "weight", i), {n_embd, n_mudd}, kTensorRequired));
            layer.set("mudd_up", create_tensor(tn("mudd_up", "weight", i), {n_mudd, 2 * n_taps}, kTensorRequired));
            layer.set("mudd_up_b", create_tensor(tn("mudd_up", "bias", i), {2 * n_taps}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionLimiteModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionLimiteModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
