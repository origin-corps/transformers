// zaya1.cpp - Zaya1 CCA (convolution-coupled attention) MoE decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, zaya1). Changed:
// Fusion naming (FusionZaya1Model); loaders over FusionArchLoader;
// graph recorded faithfully: input residual scaling, per-layer
// attn/ffn residual scales (hs*s_hs + res*s_res + b), CCA block
// (q/k mean coupling, recurrent conv state, depthwise ssm_conv,
// grouped kernel-2 conv as two tap mul_mats, L2-norm Q/K with
// per-kv-head temperature, delayed-value state feeding the second
// value head, RoPE), and the router-MLP MoE (cross-layer router
// state with per-layer EDA, two gelu_erf layers, softmax over
// n_expert+1 classes incl. a skip class, biased-score expert
// selection via explicit argsort ids, keep mask zeroing the output
// when the skip class wins). Only n_head_kv == 2, equal k/v head
// sizes, one used expert and ssm.conv_kernel == 2 are supported,
// matching upstream; anything else fails loud in the loader.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionZaya1ModelGraph final : public FusionArchGraphContext {
public:
    FusionZaya1ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        build();
    }

private:
    // hs * s_hs + res * s_res + b (upstream zaya1_residual_scale).
    FusionTensor residual_scale(FusionTensor hs, FusionTensor res, FusionTensor s_hs, FusionTensor s_res,
                                FusionTensor b) {
        return add(mul(hs, s_hs), add(mul(res, s_res), b));
    }

    // Grouped causal conv1d, kernel 2, one mul_mat per tap broadcast
    // over groups (upstream zaya1_conv_grouped).
    // x: [n_qk, n_t + 1, n_seqs], w: [head, head, n_group, 2], b: [n_qk]
    // -> [n_qk, n_t, n_seqs].
    FusionTensor conv_grouped(FusionTensor x, FusionTensor w, FusionTensor b) {
        const int64_t head = w.ne_dim(0);
        const int64_t group = w.ne_dim(2);
        const int64_t n_t1 = x.ne_dim(1);
        const int64_t n_t = n_t1 - 1;
        const int64_t n_seqs = x.ne_dim(2);
        if (w.ne_dim(3) != 2 || n_t <= 0) {
            throw std::runtime_error("zaya1 graph: grouped conv needs kernel 2 and >= 2 time steps");
        }
        FusionTensor x4 = reshape_4d(x, head, group, n_t1, n_seqs);
        FusionTensor xp = permute(x4, 0, 2, 1, 3); // [head, time, group, seqs]
        FusionTensor x_prev = view_4d(xp, head, n_t, group, n_seqs, xp.nb_dim(1), xp.nb_dim(2),
                                      xp.nb_dim(3), 0);
        FusionTensor x_cur = view_4d(xp, head, n_t, group, n_seqs, xp.nb_dim(1), xp.nb_dim(2),
                                     xp.nb_dim(3), xp.nb_dim(1));
        FusionTensor w_prev = view_3d(w, head, head, group, w.nb_dim(1), w.nb_dim(2), 0);
        FusionTensor w_cur = view_3d(w, head, head, group, w.nb_dim(1), w.nb_dim(2), w.nb_dim(3));
        FusionTensor y = add(mul_mat(w_prev, x_prev), mul_mat(w_cur, x_cur));
        y = add(permute(y, 0, 2, 1, 3), reshape_2d(b, head, group));
        return reshape_3d(y, head * group, n_t, n_seqs);
    }

    FusionTensor build_cca_block(FusionGraphInputRs* inp, FusionRecurrentState* st, FusionTensor cur,
                                 FusionTensor inp_pos, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t head = hp.n_embd_head_k();
        const int64_t n_head = hp.n_head();
        const int64_t n_kv = hp.n_head_kv(static_cast<uint32_t>(il));
        const int64_t n_rep = n_head / n_kv;
        const int64_t n_q = head * n_head;
        const int64_t n_qk = head * (n_head + n_kv);
        const int64_t n_v = head * n_kv;
        const int64_t n_v_half = n_v / 2;
        const int64_t n_hist = 2 * (static_cast<int64_t>(hp.ssm_d_conv) - 1);
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t tokens = cur.ne_dim(1);

        auto qkv = build_qkv(layer, cur, head, n_head, n_kv, il);
        FusionTensor qk_raw = concat(reshape_2d(qkv.q, n_q, tokens), reshape_2d(qkv.k, head * n_kv, tokens), 0);
        cb(qk_raw, "cca_qk_raw", il);
        FusionTensor v_raw = reshape_2d(qkv.v, n_v, tokens);
        cb(v_raw, "cca_v_raw", il);

        // q/k coupling: q_res = (q + k broadcast over GQA groups) / 2,
        // k_res = mean of q_res over the groups of each kv head.
        FusionTensor q4 = reshape_4d(qkv.q, head, n_rep, n_kv, tokens);
        FusionTensor k4 = reshape_4d(qkv.k, head, 1, n_kv, tokens);
        FusionTensor q_res = scale(add(q4, k4), 0.5f);
        FusionTensor k_res = FusionTensor::absent();
        for (int64_t r = 0; r < n_rep; ++r) {
            FusionTensor q_r = view_4d(q_res, head, 1, n_kv, tokens, q_res.nb_dim(1), q_res.nb_dim(2),
                                       q_res.nb_dim(3), r * q_res.nb_dim(1));
            k_res = k_res.present ? add(k_res, q_r) : q_r;
        }
        k_res = scale(k_res, 1.0f / static_cast<float>(n_rep));
        FusionTensor q_res3 = reshape_3d(q_res, head, n_head, tokens);
        FusionTensor k_res3 = reshape_3d(k_res, head, n_kv, tokens);

        // Recurrent conv state: last n_hist raw q/k columns per sequence.
        FusionTensor conv_rs = build_rs(inp, st->get_r_l(il), n_hist * n_qk, n_seqs);
        conv_rs = reshape_3d(conv_rs, n_hist, n_qk, n_seqs);
        FusionTensor qk3 = reshape_3d(qk_raw, n_qk, n_seq_tokens, n_seqs);
        FusionTensor qk_ext = concat(conv_rs, transpose(qk3), 0); // [hist + tokens, n_qk, seqs]
        build_conv_state_store(inp, st->get_r_l(il), qk_ext, n_hist, 0);

        // Delayed value state: previous token's v_del per sequence.
        FusionTensor v_rs = build_rs(inp, st->get_s_l(il), n_v_half, n_seqs);
        v_rs = reshape_3d(v_rs, n_v_half, 1, n_seqs);
        const int64_t v_nb1 = v_raw.row_size();
        FusionTensor v_del = view_3d(v_raw, n_v_half, n_seq_tokens, n_seqs, v_nb1, v_nb1 * n_seq_tokens,
                                     n_v_half * v_raw.element_size());
        FusionTensor v_del_ext = concat(v_rs, v_del, 1); // [n_v_half, tokens + 1, seqs]
        // State store consumes [time, channels, seqs]: transpose first so
        // the last column (current token's v_del) is what gets stored.
        build_conv_state_store(inp, st->get_s_l(il), transpose(v_del_ext), 1, 0);

        // Depthwise conv, then grouped conv.
        FusionTensor qk_conv = add(ssm_conv(qk_ext, layer.t("ssm_conv1d")), layer.t("ssm_conv1d_b"));
        qk_conv = conv_grouped(qk_conv, layer.t("cca_conv_grp"), layer.t("cca_conv_grp_b"));
        qk_conv = reshape_2d(qk_conv, n_qk, tokens);
        cb(qk_conv, "cca_qk_conv", il);

        FusionTensor Qcur = add(view_3d(qk_conv, head, n_head, tokens, qk_conv.nb_dim(1), qk_conv.nb_dim(2), 0),
                                q_res3);
        FusionTensor Kcur = add(view_3d(qk_conv, head, n_kv, tokens, qk_conv.nb_dim(1), qk_conv.nb_dim(2),
                                        arch_row_size(qk_conv.type, n_q)),
                                k_res3);

        // L2 norm to sqrt(head_dim), then per-kv-head key temperature.
        const float head_scale = std::sqrt(static_cast<float>(head));
        Qcur = scale(l2_norm(Qcur, 1e-6f), head_scale);
        Kcur = scale(l2_norm(Kcur, 1e-6f), head_scale);
        Kcur = mul(Kcur, reshape_2d(layer.t("cca_temp"), 1, n_kv));
        cb(Qcur, "cca_q", il);
        cb(Kcur, "cca_k", il);

        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);

        // Value heads: head 0 = current token, head 1 = previous token.
        FusionTensor v_prev = view_3d(v_del_ext, n_v_half, n_seq_tokens, n_seqs, v_del_ext.nb_dim(1),
                                      v_del_ext.nb_dim(2), 0);
        FusionTensor v_cur = view_3d(v_raw, n_v_half, n_seq_tokens, n_seqs, v_nb1, v_nb1 * n_seq_tokens, 0);
        FusionTensor Vcur = reshape_3d(concat(v_cur, v_prev, 0), head, n_kv, tokens);
        cb(Vcur, "cca_v", il);

        return build_attn(layer.t("wo"), FusionTensor::absent(), Qcur, Kcur, Vcur,
                          1.0f / std::sqrt(static_cast<float>(head)), il, true);
    }

    FusionTensor build_router_moe(FusionTensor cur, FusionTensor& router_state, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_expert = hp.n_expert;

        FusionTensor r = add(build_lora_mm(layer.t("ffn_gate_inp"), cur), layer.t("ffn_gate_inp_b"));
        if (router_state.present) {
            r = add(r, mul(router_state, layer.t("ffn_router_eda")));
        }
        router_state = r;

        r = build_norm(r, layer.t("ffn_router_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        r = gelu_erf(add(build_lora_mm(layer.t("ffn_router_fc1"), r), layer.t("ffn_router_fc1_b")));
        r = gelu_erf(add(build_lora_mm(layer.t("ffn_router_fc2"), r), layer.t("ffn_router_fc2_b")));
        FusionTensor logits = build_lora_mm(layer.t("ffn_router_out"), r); // [n_expert + 1, tokens]
        FusionTensor probs = softmax(logits);
        cb(probs, "router_probs", il);

        const int64_t tokens = cur.ne_dim(1);
        FusionTensor scores = add(probs, layer.t("exp_probs_b"));
        FusionTensor real = cont(view_2d(scores, n_expert, tokens, scores.nb_dim(1), 0));
        FusionTensor skip = view_2d(scores, 1, tokens, scores.nb_dim(1),
                                    n_expert * scores.element_size());
        FusionTensor expert = argsort_top_k(real, 1); // [1, tokens]
        FusionTensor best = reshape_2d(
            get_rows(reshape_3d(real, 1, n_expert, tokens), expert), 1, tokens);
        FusionTensor keep = scale_bias(step(sub(skip, best)), -1.0f, 1.0f);
        cb(keep, "router_keep", il);

        // Fused gate/up expert tensor split into gate/up halves by view.
        FusionTensor gate_up = layer.t("ffn_gate_up_exps");
        const int64_t n_ff_exp = gate_up.ne_dim(1) / 2;
        FusionTensor gate_exps = view_3d(gate_up, gate_up.ne_dim(0), n_ff_exp, n_expert,
                                         gate_up.nb_dim(1), gate_up.nb_dim(2), 0);
        FusionTensor up_exps = view_3d(gate_up, gate_up.ne_dim(0), n_ff_exp, n_expert,
                                       gate_up.nb_dim(1), gate_up.nb_dim(2),
                                       n_ff_exp * gate_up.nb_dim(1));
        const auto absent = FusionTensor::absent();
        FusionTensor moe = build_moe_ffn(cur, absent, up_exps, gate_exps, layer.t("ffn_down_exps"), absent,
                                         n_expert + 1, 1, FusionFfnAct::kSilu, false, 0.0f,
                                         FusionGatingFunc::kSoftmax, il,
                                         absent, absent, absent, logits,
                                         false, 0.0f, 0.0f, absent, 0.0f, 0.0f,
                                         0.0f, 0.0f, 0.0f, expert);
        return mul(moe, keep);
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_kv = hp.n_head_kv(0);
        const int64_t n_seqs = ubatch_.n_seqs;

        if (hp.ssm_d_conv != 2 || n_kv != 2 || hp.n_embd_head_k() != hp.n_embd_head_v() ||
            hp.n_expert_used != 1 || hp.n_router_hidden == 0 ||
            hp.n_head() % static_cast<uint32_t>(n_kv) != 0) {
            throw std::runtime_error("zaya1 graph: unsupported dims (need conv_kernel=2, 2 kv heads, "
                                     "equal k/v head sizes, 1 used expert)");
        }

        const int64_t head = hp.n_embd_head_k();
        const int64_t n_qk = head * (static_cast<int64_t>(hp.n_head()) + n_kv);
        const int64_t n_hist = 2 * (static_cast<int64_t>(hp.ssm_d_conv) - 1);
        const int64_t n_v_half = head * n_kv / 2;

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor cur = build_inp_embd(model().tok_embd());
        cur = mul(add(cur, model().res_scale_in_b()), model().res_scale_in());
        cb(cur, "inp_scaled", -1);
        FusionTensor inp_pos = build_inp_pos();

        FusionTensor router_state = FusionTensor::absent();
        for (int il = 0; il < n_layer; ++il) {
            if (il < static_cast<int>(t_layer_inp.size())) {
                t_layer_inp.at(static_cast<size_t>(il)) = cur;
            }
            const auto& layer = model().layer(il);

            FusionTensor conv_state = input_tensor("zaya1_conv_" + std::to_string(il),
                                                   n_hist * n_qk * n_seqs > 0 ? n_hist * n_qk * n_seqs
                                                                               : n_hist * n_qk);
            FusionTensor v_state = input_tensor("zaya1_v_" + std::to_string(il),
                                                n_v_half * n_seqs > 0 ? n_v_half * n_seqs : n_v_half);
            st.r_layers[static_cast<size_t>(il)] = conv_state;
            st.s_layers[static_cast<size_t>(il)] = v_state;

            FusionTensor residual = cur;
            cur = build_norm(cur, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cur = build_cca_block(&inp, &st, cur, inp_pos, il);
            cb(cur, "attn_out", il);

            residual = residual_scale(cur, residual, layer.t("attn_res_scale_hs"),
                                      layer.t("attn_resid_scale"), layer.t("attn_resid_scale_b"));

            cur = build_norm(residual, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cur = build_router_moe(cur, router_state, il);
            cb(cur, "ffn_moe_out", il);

            cur = residual_scale(cur, residual, layer.t("ffn_res_scale_hs"),
                                 layer.t("ffn_resid_scale"), layer.t("ffn_resid_scale_b"));
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
        }

        cur = build_norm(cur, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;

        cur = build_lora_mm(model().output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionZaya1Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("router_hidden_size", hp.n_router_hidden, true);
    if (hp.ssm_d_conv != 2) {
        throw std::runtime_error("zaya1: only ssm.conv_kernel == 2 is supported");
    }
    if (hp.n_router_hidden == 0) {
        throw std::runtime_error("zaya1: router_hidden_size must be > 0");
    }
    // The two kv heads are v_cur and v_del, and the router picks one expert.
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (hp.n_head_kv(il) != 2 || hp.n_embd_head_k(il) != hp.n_embd_head_v(il) || hp.n_expert_used != 1) {
            throw std::runtime_error("zaya1: only 2 kv heads of equal k/v size and 1 used expert are supported");
        }
    }
    switch (hp.n_layer()) {
        case 40: set_size_label("8B-A1B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionZaya1Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_kv = hp.n_head_kv(0);
    const int64_t head = hp.n_embd_head_k();
    const int64_t n_q = head * n_head;
    const int64_t n_k = head * n_kv;
    const int64_t n_qk = head * (n_head + n_kv);
    const int64_t n_group = n_head + n_kv;
    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t n_expert = hp.n_expert;
    const int64_t n_router = hp.n_router_hidden;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    res_scale_in_ = create_tensor(tn("res_scale_in", "weight"), {n_embd}, kTensorRequired);
    res_scale_in_b_ = create_tensor(tn("res_scale_in", "bias"), {n_embd}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        const uint32_t il = static_cast<uint32_t>(i);
        auto& layer = layers_.at(static_cast<size_t>(i));
        uint32_t n_ff_exp_u = 0;
        const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u) ? static_cast<int64_t>(n_ff_exp_u)
                                                              : hp.n_ff / hp.n_expert_used;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_q, n_k, n_k, kTensorRequired);
        layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i), {d_conv, n_qk}, kTensorRequired));
        layer.set("ssm_conv1d_b", create_tensor(tn("ssm_conv1d", "bias", i), {n_qk}, kTensorRequired));
        layer.set("cca_conv_grp", create_tensor(tn("cca_conv_grp", "weight", i), {head, head, n_group, d_conv},
                                                kTensorRequired));
        layer.set("cca_conv_grp_b", create_tensor(tn("cca_conv_grp", "bias", i), {n_qk}, kTensorRequired));
        layer.set("cca_temp", create_tensor(tn("cca_temp", "weight", i), {n_kv}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_q, n_embd}, kTensorRequired));
        layer.set("attn_res_scale_hs", create_tensor(tn("attn_res_scale_hs", "weight", i), {n_embd},
                                                     kTensorRequired));
        layer.set("attn_resid_scale", create_tensor(tn("attn_resid_scale", "weight", i), {n_embd},
                                                    kTensorRequired));
        layer.set("attn_resid_scale_b", create_tensor(tn("attn_resid_scale", "bias", i), {n_embd},
                                                      kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_router},
                                                kTensorRequired));
        layer.set("ffn_gate_inp_b", create_tensor(tn("ffn_gate_inp", "bias", i), {n_router}, kTensorRequired));
        // Router EDA exists from layer 1 on (layer 0 has no predecessor state).
        layer.set("ffn_router_eda", create_tensor(tn("ffn_router_eda", "weight", i), {n_router},
                                                  i == 0 ? kTensorNotRequired : kTensorRequired));
        layer.set("ffn_router_norm", create_tensor(tn("ffn_router_norm", "weight", i), {n_router},
                                                   kTensorRequired));
        layer.set("ffn_router_fc1", create_tensor(tn("ffn_router_fc1", "weight", i), {n_router, n_router},
                                                  kTensorRequired));
        layer.set("ffn_router_fc1_b", create_tensor(tn("ffn_router_fc1", "bias", i), {n_router},
                                                    kTensorRequired));
        layer.set("ffn_router_fc2", create_tensor(tn("ffn_router_fc2", "weight", i), {n_router, n_router},
                                                  kTensorRequired));
        layer.set("ffn_router_fc2_b", create_tensor(tn("ffn_router_fc2", "bias", i), {n_router},
                                                    kTensorRequired));
        layer.set("ffn_router_out", create_tensor(tn("ffn_router_out", "weight", i),
                                                  {n_router, n_expert + 1}, kTensorRequired));
        layer.set("exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert + 1}, kTensorRequired));
        layer.set("ffn_gate_up_exps", create_tensor(tn("ffn_gate_up_exps", "weight", i),
                                                    {n_embd, 2 * n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                 {n_ff_exp, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_res_scale_hs", create_tensor(tn("ffn_res_scale_hs", "weight", i), {n_embd},
                                                    kTensorRequired));
        layer.set("ffn_resid_scale", create_tensor(tn("ffn_resid_scale", "weight", i), {n_embd},
                                                   kTensorRequired));
        layer.set("ffn_resid_scale_b", create_tensor(tn("ffn_resid_scale", "bias", i), {n_embd},
                                                     kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionZaya1Model::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    return std::make_unique<FusionZaya1ModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
