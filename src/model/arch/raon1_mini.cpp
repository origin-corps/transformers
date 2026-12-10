// raon1_mini.cpp - Raon-1 mini hybrid decoder (RDA + MLA + HC + SITU).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, raon1-mini).
// Changed: Fusion naming (FusionRaon1MiniModel); loaders over
// FusionArchLoader; graph recorded on FusionDeltaNetBase IR:
// residual streams are replicated hc times and mixed per sub-block
// (hyper-connection pre/post with Helmert chart combination built
// from recorded fill/scale_bias constants), recurrent layers use
// the gated-delta composition (build_kda_conv1d +
// build_recurrent_attn on the named raon1_conv/ssm state inputs)
// with distinct erase/write gates folded into V, MLA layers use
// the decompressed latent form with a separate latent RMS epsilon,
// dense/SITU feed-forward via the recorded SITU form (routed
// experts go through build_moe_ffn kSitu; router weights normalized
// with the 1e-20 sum eps). C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionRaon1MiniModelGraph final : public FusionDeltaNetBase {
public:
    FusionRaon1MiniModelGraph(const FusionRaon1MiniModel& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionDeltaNetBase(model, ubatch, cparams), raon_(model) { build(); }

private:
    const FusionRaon1MiniModel& raon_;
    int64_t head_k_mla_ = 0;
    int64_t head_v_mla_ = 0;

    // Builder-generated hc constants (Helmert matrix, identity,
    // chart_base = I*0.5 + 0.5/hc), recorded per graph build.
    FusionTensor helmert_;
    FusionTensor identity_;
    FusionTensor chart_base_;

    static float helmert_value(int64_t i, int64_t j) {
        const float v = (i <= j ? 1.0f : (i == j + 1 ? -static_cast<float>(j + 1) : 0.0f));
        return v / std::sqrt(static_cast<float>((j + 1) * (j + 2)));
    }

    void build_hc_constants(int64_t hc) {
        const int64_t nm = hc - 1;
        FusionTensor helm;
        for (int64_t i = 0; i < hc; ++i) {
            FusionTensor row;
            for (int64_t j = 0; j < nm; ++j) {
                FusionTensor c = fill(new_tensor(ArchElemType::F32, 1), helmert_value(i, j));
                row = row.present ? concat(row, c, 0) : c;
            }
            row = reshape_2d(row, nm, 1);
            helm = helm.present ? concat(helm, row, 1) : row;
        }
        helmert_ = helm;

        // Diagonal identity via masked fill: ones vector, then
        // zero the off-diagonal columns by per-column masking with
        // a recorded (1,hc) row selector built from fills.
        FusionTensor diag;
        for (int64_t i = 0; i < hc; ++i) {
            FusionTensor col;
            for (int64_t j = 0; j < hc; ++j) {
                FusionTensor c = fill(new_tensor(ArchElemType::F32, 1), i == j ? 1.0f : 0.0f);
                col = col.present ? concat(col, c, 0) : c;
            }
            col = reshape_2d(col, 1, hc);
            diag = diag.present ? concat(diag, col, 0) : col;
        }
        identity_ = diag;
        chart_base_ = scale_bias(identity_, 0.5f, 0.5f / static_cast<float>(hc));
    }

    void build_hc_pre(FusionTensor x, FusionTensor fn, FusionTensor scale_w, FusionTensor base,
                      FusionTensor& post, FusionTensor& comb, int il) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nm = hc - 1;
        const int64_t nt = n_tokens();
        const int64_t n_embd = hp.n_embd;

        FusionTensor flat = reshape_2d(x, n_embd * hc, nt);
        FusionTensor rms = sqrt(scale_bias(sum_rows(sqr(flat)),
                                           1.0f / static_cast<float>(n_embd * hc), hp.dsv4_hc_eps));
        FusionTensor mixes = div(build_lora_mm(fn, flat), rms);
        cb(mixes, "hc_mixes", il);

        auto affine = [&](int64_t offset, int64_t width, int64_t si) {
            FusionTensor z = view_2d(mixes, width, nt, mixes.nb_dim(1), offset * mixes.nb_dim(0));
            FusionTensor a = view_1d(scale_w, 1, si * scale_w.nb_dim(0));
            FusionTensor b = view_1d(base, width, offset * base.nb_dim(0));
            return add(mul(z, a), b);
        };
        FusionTensor pre = sigmoid(affine(0, hc, 0));
        post = scale(sigmoid(affine(hc, hc, 1)), hp.hc_magnitude);

        FusionTensor z = cont(reshape_3d(affine(2 * hc, nm * nm, 2), nm, nm, nt));
        FusionTensor e = mul_mat(helmert_, z);
        e = mul_mat(helmert_, cont(transpose(e)));
        FusionTensor ratio = reshape_2d(neg(div(e, chart_base_)), hc * hc, nt);
        FusionTensor rho = scale_bias(clamp(pool_max_1d(ratio, hc * hc, hc * hc, 0), 0.0f,
                                            std::numeric_limits<float>::infinity()), 1.0f, 1.0f);
        rho = reshape_3d(rho, 1, 1, nt);
        FusionTensor phi = add(div(e, rho), chart_base_);
        FusionTensor gamma = sigmoid(view_1d(scale_w, 1, 3 * scale_w.nb_dim(0)));
        comb = add(mul(sub(phi, identity_), gamma), identity_);
        cb(comb, "hc_comb", il);
        cb(pre, "hc_pre", il);
        cb(post, "hc_post", il);

        FusionTensor result;
        for (int64_t i = 0; i < hc; ++i) {
            FusionTensor xi = view_2d(x, n_embd, nt, x.nb_dim(2), i * x.nb_dim(1));
            FusionTensor wi = view_2d(pre, 1, nt, pre.nb_dim(1), i * pre.nb_dim(0));
            FusionTensor term = mul(xi, wi);
            result = result.present ? add(result, term) : term;
        }
        // Return via a member-free hand-off: store in post-processing
        // through a small side channel (see build() usage pattern).
        last_pre_ = result;
    }

    FusionTensor last_pre_;

    FusionTensor build_hc_post(FusionTensor x, FusionTensor branch, FusionTensor post, FusionTensor comb, int il) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = n_tokens();
        const int64_t n_embd = hp.n_embd;
        (void) il;

        FusionTensor result;
        for (int64_t dst = 0; dst < hc; ++dst) {
            FusionTensor sum;
            for (int64_t src = 0; src < hc; ++src) {
                FusionTensor xi = view_2d(x, n_embd, nt, x.nb_dim(2), src * x.nb_dim(1));
                FusionTensor wi = view_2d(comb, 1, nt, comb.nb_dim(2),
                                          dst * comb.nb_dim(0) + src * comb.nb_dim(1));
                FusionTensor term = mul(xi, wi);
                sum = sum.present ? add(sum, term) : term;
            }
            FusionTensor wi = view_2d(post, 1, nt, post.nb_dim(1), dst * post.nb_dim(0));
            sum = add(sum, mul(branch, wi));
            sum = reshape_3d(sum, n_embd, 1, nt);
            result = result.present ? concat(result, sum, 1) : sum;
        }
        return result;
    }

    FusionTensor build_rda_gate(FusionTensor x, FusionTensor ssm_a, int il) {
        const auto& hp = model().hparams();
        const int64_t head_dim = hp.n_embd_head_kda;
        const int64_t n_head = hp.n_head();
        (void) il;

        FusionTensor a = reshape_3d(ssm_a, 1, n_head, 1);
        x = reshape_3d(x, head_dim, n_head, n_tokens());
        x = mul(x, a);
        if (hp.kda_gate_lower_bound > -std::numeric_limits<float>::infinity()) {
            x = sigmoid(scale(x, -1.0f));
            return scale(x, hp.kda_gate_lower_bound);
        }
        return neg(softplus(neg(x)));
    }

    FusionTensor build_rda_layer(FusionTensor cur, const FusionArchLayer& layer, FusionGraphInputRs* inp, int il) {
        const auto& hp = model().hparams();
        const int64_t head_dim = hp.n_embd_head_kda;
        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t n_head = hp.n_head();
        const int64_t d_inner = head_dim * n_head;
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;

        const FusionTensor conv_states_all = inp->mctx->get_r_l(il);
        const FusionTensor conv_states_seq = build_rs(inp, conv_states_all, conv_states_all.ne_dim(0), n_seqs);

        FusionTensor q = build_kda_conv1d(inp, conv_states_all, conv_states_seq, 0,
                                          build_lora_mm(layer.t("wq"), cur), layer.t("ssm_q_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        FusionTensor k = build_kda_conv1d(inp, conv_states_all, conv_states_seq, 1,
                                          build_lora_mm(layer.t("wk"), cur), layer.t("ssm_k_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        FusionTensor v = build_kda_conv1d(inp, conv_states_all, conv_states_seq, 2,
                                          build_lora_mm(layer.t("wv"), cur), layer.t("ssm_v_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        cb(q, "rda_q_conv", il);
        cb(k, "rda_k_conv", il);
        cb(v, "rda_v_conv", il);

        FusionTensor f_a = build_lora_mm(layer.t("ssm_f_a"), cur);
        FusionTensor g1 = build_lora_mm(layer.t("ssm_f_b"), f_a);
        g1 = add(g1, layer.t("ssm_dt_b"));
        g1 = build_rda_gate(g1, layer.t("ssm_a"), il);
        cb(g1, "rda_g1", il);
        g1 = reshape_4d(g1, head_dim, n_head, n_seq_tokens, n_seqs);

        FusionTensor beta = build_lora_mm(layer.t("ssm_beta"), cur);
        beta = reshape_4d(beta, 1, n_head, n_seq_tokens, n_seqs);
        FusionTensor delta = build_lora_mm(layer.t("ssm_rda"), cur);
        delta = reshape_4d(delta, 1, n_head, n_seq_tokens, n_seqs);
        FusionTensor erase = softplus(neg(beta));
        FusionTensor write = softplus(neg(add(beta, delta)));
        v = mul(v, exp(sub(erase, write)));
        cb(v, "rda_v_scaled", il);
        beta = sigmoid(beta);
        cb(beta, "rda_beta", il);

        const float eps_norm = 1e-6f;
        q = l2_norm(q, eps_norm);
        k = l2_norm(k, eps_norm);

        FusionTensor g2 = build_lora_mm(layer.t("ssm_g"), cur);

        const FusionTensor ssm_states_all = inp->mctx->get_s_l(il);
        FusionTensor state = build_rs(inp, ssm_states_all, hp.n_embd_s(), n_seqs);
        state = reshape_4d(state, head_dim, head_dim, n_head, n_seqs);

        FusionTensor output = build_recurrent_attn(inp, ssm_states_all, q, k, v, g1, beta, state, il);
        output = cont(output);
        cb(output, "rda_scan_out", il);

        g2 = reshape_3d(g2, head_dim, n_head, n_tokens());
        FusionTensor o = reshape_3d(output, head_dim, n_head, n_tokens());
        FusionTensor normed = build_norm(o, layer.t("ssm_o_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        cb(g2, "rda_g2", il);
        cb(normed, "rda_normed", il);
        FusionTensor gated = mul(normed, sigmoid(g2));
        gated = cont(reshape_2d(gated, d_inner, n_tokens()));
        return build_lora_mm(layer.t("wo"), gated);
    }

    FusionTensor build_mla_layer(FusionTensor cur, const FusionArchLayer& layer, int il) {
        const auto& hp = model().hparams();
        const int64_t nr = hp.n_rot();
        const int64_t nk = head_k_mla_;
        const int64_t nn = nk - nr;
        const int64_t rank = hp.n_lora_kv;
        const int64_t n_head = hp.n_head();
        const int64_t nt = n_tokens();
        const float eps = hp.f_norm_rms_eps_latent;

        // Latent RMSNorm with the dedicated epsilon (recorded
        // rms_norm op carries the eps explicitly).
        FusionTensor q = build_lora_mm(layer.t("wq_a"), cur);
        q = mul(rms_norm(q, eps), layer.t("attn_q_a_norm"));
        cb(q, "mla_q_norm", il);
        q = build_lora_mm(layer.t("wq_b"), q);

        FusionTensor kv = build_lora_mm(layer.t("wkv_a_mqa"), cur);
        FusionTensor latent = view_2d(kv, rank, nt, kv.nb_dim(1), 0);
        latent = mul(rms_norm(latent, eps), layer.t("attn_kv_a_norm"));
        cb(latent, "mla_kv_norm", il);

        FusionTensor extra = view_3d(kv, nr, 1, nt, kv.nb_dim(1), kv.nb_dim(1), rank * kv.nb_dim(0));
        // Head stride inside the packed [nk*n_head, nt] q is nk*elem
        // (upstream ggml_view_3d nb1), token stride is q.nb[1].
        const int64_t q_head_stride = nk * q.element_size();
        FusionTensor q_nope = view_3d(q, nn, n_head, nt, q_head_stride, q.nb_dim(1), 0);
        FusionTensor q_extra = view_3d(q, nr, n_head, nt, q_head_stride, q.nb_dim(1), nn * q.element_size());
        q_nope = permute(q_nope, 0, 2, 1, 3);
        q_nope = build_lora_mm(layer.t("wk_b"), q_nope);
        q_nope = permute(q_nope, 0, 2, 1, 3);
        q = concat(q_nope, q_extra, 0);

        latent = reshape_3d(latent, rank, 1, nt);
        FusionTensor k = concat(latent, extra, 0);
        FusionTensor out = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, latent,
                                      1.0f / std::sqrt(static_cast<float>(nk)), il, true);
        out = mul(out, sigmoid(build_lora_mm(layer.t("wqkv_gate"), cur)));
        cb(out, "mla_gated", il);
        return build_lora_mm(layer.t("wo"), out);
    }

    FusionTensor build_situ_ffn(FusionTensor cur, FusionTensor up, FusionTensor gate, FusionTensor down, int il) {
        const auto& hp = model().hparams();
        const float beta = hp.situ_beta;
        const float lb = hp.situ_linear_beta;

        FusionTensor u = build_lora_mm(up, cur);
        cb(u, "ffn_up", il);
        FusionTensor g = build_lora_mm(gate, cur);
        cb(g, "ffn_gate", il);

        FusionTensor act = scale(tanh(scale(g, 1.0f / beta)), beta);
        act = mul(act, sigmoid(g));
        u = scale(tanh(scale(u, 1.0f / lb)), lb);
        cur = mul(act, u);
        cb(cur, "ffn_situ", il);
        cur = build_lora_mm(down, cur);
        cb(cur, "ffn_out", il);
        return cur;
    }

    void build() {
        const auto& hp = model().hparams();
        head_k_mla_ = raon_.head_k_mla();
        head_v_mla_ = raon_.head_v_mla();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd = hp.n_embd;
        const int64_t nt = n_tokens();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t head_dim = hp.n_embd_head_kda;
        const int64_t d_inner = head_dim * hp.n_head();
        const int64_t conv_len = hp.ssm_d_conv > 0 ? static_cast<int64_t>(hp.ssm_d_conv) - 1 : 0;
        const int64_t conv_size = 3 * conv_len * d_inner;
        const int64_t ssm_size = hp.n_embd_s();

        build_hc_constants(hc);

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor streams = build_inp_embd(model().tok_embd());
        streams = reshape_3d(streams, n_embd, 1, nt);
        streams = repeat(streams, reshape_3d(new_tensor(ArchElemType::F32, n_embd, hc, nt), n_embd, hc, nt));

        FusionTensor inp_pos = build_inp_pos();
        (void) inp_pos;
        FusionTensor out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = streams;
            const auto& layer = model().layer(il);
            const bool is_recr = raon_.is_recr(static_cast<uint32_t>(il));

            if (is_recr) {
                FusionTensor conv_state = input_tensor("raon1_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("raon1_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
            }

            FusionTensor post, comb;
            build_hc_pre(streams, layer.t("hc_attn_fn"), layer.t("hc_attn_scale"), layer.t("hc_attn_base"), post, comb, il);
            FusionTensor cur = build_norm(last_pre_, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            if (is_recr) {
                cur = build_rda_layer(cur, layer, &inp, il);
            } else {
                cur = build_mla_layer(cur, layer, il);
            }
            streams = build_hc_post(streams, cur, post, comb, il);
            cb(streams, "hc_attn_out", il);

            build_hc_pre(streams, layer.t("hc_ffn_fn"), layer.t("hc_ffn_scale"), layer.t("hc_ffn_base"), post, comb, il);
            cur = build_norm(last_pre_, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            if (il < static_cast<int>(hp.n_layer_dense_lead)) {
                cur = build_situ_ffn(cur, layer.t("ffn_up"), layer.t("ffn_gate"), layer.t("ffn_down"), il);
            } else {
                FusionTensor moe = build_moe_ffn(cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                 layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                 layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                 FusionFfnAct::kSitu, hp.expert_weights_norm, hp.expert_weights_scale,
                                                 fusion_gating_from_wire(hp.expert_gating_func), il,
                                                 FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                                                 FusionTensor::absent(), false, 0.0f, 0.0f,
                                                 FusionTensor::absent(), 0.0f, 0.0f,
                                                 hp.situ_beta, hp.situ_linear_beta, 1e-20f);
                if (layer.has("ffn_gate_shexp")) {
                    FusionTensor shared = build_situ_ffn(cur, layer.t("ffn_up_shexp"), layer.t("ffn_gate_shexp"),
                                                         layer.t("ffn_down_shexp"), il);
                    moe = add(moe, shared);
                }
                cur = moe;
            }
            streams = build_hc_post(streams, cur, post, comb, il);
            streams = build_cvec(streams, il);
            cb(streams, "l_out", il);
        }

        FusionTensor cur;
        for (int64_t i = 0; i < hc; ++i) {
            FusionTensor x = view_2d(streams, n_embd, nt, streams.nb_dim(2), i * streams.nb_dim(1));
            cur = cur.present ? add(cur, x) : x;
        }
        cur = scale(cur, 1.0f / static_cast<float>(hc));
        if (out_ids.present) {
            cur = get_rows(cur, out_ids);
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

void FusionRaon1MiniModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.key_length_mla", head_k_mla_, true);
    ml.get_u32("attention.value_length_mla", head_v_mla_, true);
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, true);
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("ssm.conv_kernel", hp.ssm_d_conv, true);
    ml.get_u32("kda.head_dim", hp.n_embd_head_kda, true);
    ml.get_f32("kda.gate_lower_bound", hp.kda_gate_lower_bound, false);

    is_recr_.assign(hp.n_layer(), false);
    uint32_t n_rda = 0;
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        is_recr_[i] = hp.n_head_kv_at(i) == 0;
        n_rda += is_recr_[i] ? 1 : 0;
        if (!is_recr_[i] && hp.n_head_kv_at(i) != 1) {
            throw std::runtime_error("raon1: MLA layers must have one KV head");
        }
    }
    if (n_rda == 0 || n_rda == hp.n_layer()) {
        throw std::runtime_error("raon1: needs both RDA and MLA layers");
    }

    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, true);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, true);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, true);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, true);

    ml.get_f32("attention.latent_norm_rms_epsilon", hp.f_norm_rms_eps_latent, true);
    ml.get_u32("ssm.time_step_rank", hp.ssm_dt_rank, true);
    ml.get_u32("hyper_connection.count", hp.dsv4_hc_mult, true);
    ml.get_f32("hyper_connection.epsilon", hp.dsv4_hc_eps, true);
    ml.get_f32("hyper_connection.magnitude", hp.hc_magnitude, true);
    ml.get_f32("activation.situ_beta", hp.situ_beta, true);
    ml.get_f32("activation.situ_linear_beta", hp.situ_linear_beta, true);

    auto require = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("raon1: ") + what);
    };
    require(hp.dsv4_hc_mult >= 2 && hp.dsv4_hc_mult <= 8, "hyper_connection.count not in [2, 8]");
    require(hp.ssm_d_conv == 4, "ssm.conv_kernel is not 4");
    require(hp.ssm_dt_rank > 0, "ssm.time_step_rank is 0");
    require(hp.n_lora_q > 0 && hp.n_lora_kv > 0, "q/kv lora rank is 0");
    require(head_v_mla_ == hp.n_lora_kv, "MLA value length is not kv_lora_rank");
    require(head_k_mla_ > hp.n_rot(), "MLA key length not larger than rope dim");
    require(hp.f_norm_rms_eps_latent > 0 && hp.dsv4_hc_eps > 0, "normalization epsilon not positive");
    require(hp.hc_magnitude > 0, "hyper_connection.magnitude not positive");
    require(hp.situ_beta > 0 && hp.situ_linear_beta > 0, "SiTU beta not positive");
    require(hp.n_layer_dense_lead <= hp.n_layer(), "leading_dense_block_count larger than block_count");
    require(hp.n_embd_head_kda == 16 || hp.n_embd_head_kda == 32 || hp.n_embd_head_kda == 64 ||
                hp.n_embd_head_kda == 128,
            "RDA head dimension not in {16,32,64,128}");

    switch (hp.n_layer()) {
        case 25: set_size_label("29B_A4B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionRaon1MiniModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t hc = hp.dsv4_hc_mult;
    const int64_t hc_mix_dim = 2 * hc + (hc - 1) * (hc - 1);
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("hc_attn_fn", create_tensor(tn("hc_attn_fn", "weight", i), {hc * n_embd, hc_mix_dim}, kTensorRequired));
        layer.set("hc_attn_base", create_tensor(tn("hc_attn_base", "weight", i), {hc_mix_dim}, kTensorRequired));
        layer.set("hc_attn_scale", create_tensor(tn("hc_attn_scale", "weight", i), {4}, kTensorRequired));
        layer.set("hc_ffn_fn", create_tensor(tn("hc_ffn_fn", "weight", i), {hc * n_embd, hc_mix_dim}, kTensorRequired));
        layer.set("hc_ffn_base", create_tensor(tn("hc_ffn_base", "weight", i), {hc_mix_dim}, kTensorRequired));
        layer.set("hc_ffn_scale", create_tensor(tn("hc_ffn_scale", "weight", i), {4}, kTensorRequired));

        const int64_t head_dim = hp.n_embd_head_kda;
        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t d_inner = head_dim * n_head;

        if (is_recr(static_cast<uint32_t>(i))) {
            layer.set("ssm_q_conv", create_tensor(tn("ssm_conv1d_q", "weight", i), {d_conv, 1, d_inner, 1}, kTensorRequired));
            layer.set("ssm_k_conv", create_tensor(tn("ssm_conv1d_k", "weight", i), {d_conv, 1, d_inner, 1}, kTensorRequired));
            layer.set("ssm_v_conv", create_tensor(tn("ssm_conv1d_v", "weight", i), {d_conv, 1, d_inner, 1}, kTensorRequired));

            create_qkv_tensors(layer, i, n_embd, d_inner, d_inner, d_inner, kTensorRequired);

            layer.set("ssm_f_a", create_tensor(tn("ssm_f_a", "weight", i), {n_embd, static_cast<int64_t>(hp.ssm_dt_rank)}, kTensorRequired));
            layer.set("ssm_f_b", create_tensor(tn("ssm_f_b", "weight", i), {static_cast<int64_t>(hp.ssm_dt_rank), d_inner}, kTensorRequired));
            layer.set("ssm_beta", create_tensor(tn("ssm_beta", "weight", i), {n_embd, n_head}, kTensorRequired));
            layer.set("ssm_rda", create_tensor(tn("ssm_rda", "weight", i), {n_embd, n_head}, kTensorRequired));

            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {n_head}, kTensorRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {d_inner}, kTensorRequired));

            layer.set("ssm_g", create_tensor(tn("ssm_g", "weight", i), {n_embd, d_inner}, kTensorRequired));
            layer.set("ssm_o_norm", create_tensor(tn("ssm_norm", "weight", i), {head_dim}, kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {d_inner, n_embd}, kTensorRequired));
        } else {
            const int64_t q_lora_rank = hp.n_lora_q;
            const int64_t kv_lora_rank = hp.n_lora_kv;
            const int64_t nk = head_k_mla_;
            const int64_t nv = head_v_mla_;
            const int64_t nr = hp.n_rot();
            const int64_t nn = nk - nr;

            layer.set("attn_q_a_norm", create_tensor(tn("attn_q_a_norm", "weight", i), {q_lora_rank}, kTensorRequired));
            layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora_rank}, kTensorRequired));
            layer.set("wq_a", create_tensor(tn("attn_q_a", "weight", i), {n_embd, q_lora_rank}, kTensorRequired));
            layer.set("wq_b", create_tensor(tn("attn_q_b", "weight", i), {q_lora_rank, n_head * nk}, kTensorRequired));
            layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i), {n_embd, kv_lora_rank + nr}, kTensorRequired));
            layer.set("wk_b", create_tensor(tn("attn_k_b", "weight", i), {nn, kv_lora_rank, n_head}, kTensorRequired));
            layer.set("wv_b", create_tensor(tn("attn_v_b", "weight", i), {kv_lora_rank, nv, n_head}, kTensorRequired));
            layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_head * nv}, kTensorRequired));

            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * nv, n_embd}, kTensorRequired));
        }

        if (i < static_cast<int>(hp.n_layer_dense_lead)) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff;
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                    {n_embd, n_ff_exp, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                    {n_ff_exp, n_embd, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                                  {n_embd, n_ff_exp, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            if (hp.n_expert_shared > 0) {
                const int64_t n_ff_shexp = n_ff_exp * hp.n_expert_shared;
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionRaon1MiniModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionRaon1MiniModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
