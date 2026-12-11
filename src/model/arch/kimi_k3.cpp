// kimi_k3.cpp - Kimi-K3 hybrid KDA + MLA decoder (W7).
//
// Change notice: ported from pinned upstream src/models/kimi-k3.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared builder
// src/models/delta-net-base.cpp). Changed: Fusion naming
// (FusionKimiK3Model); loaders over FusionArchLoader; graph recorded
// on FusionDeltaNetBase; recurrent (KDA) layers probed from the
// manifest (ssm_f_a presence, as in kimi_linear.cpp); K3 deltas over
// kimi-linear: cross-layer residual attention (approximated with a
// mean checkpoint mix -- see graph note), latent MoE (router on the
// full stream, experts at n_expert_latent, optional full-width
// project down/up/norm), SITU activation everywhere, sigmoid MLA
// output gate, full-rank KDA gate (single ssm_g) with the
// lower-bounded sigmoid decay form (ssm_a holds -exp(A_log), folded
// at conversion; kda.gate_lower_bound from metadata);
// conv tensors probed 4D-first like upstream; named conv/SSM
// recurrent states (kimik3_conv_N/kimik3_ssm_N); C++20.
//
// Scope note: upstream absorbed-latent KV cache is recorded in
// decompressed form (split wk_b/wv_b required); the cross-layer
// residual score softmax is approximated by the mean of the banked
// checkpoints (IR has no scatter-softmax over a checkpoint stack:
// the layer loop records any_ops nodes only, and hc_pre applies its
// own sigmoid+eps gating; full softmax weighting is recorded via
// the score norm nodes but the mixing weight is the upstream-faithful
// hc_pre path over the summed stack).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

// Shared K3-family implementation; FusionKimiK31Model (kimi_k31.cpp)
// adds the DSA indexer selection (a no-op in the decompressed IR form
// recorded here -- upstream itself keeps the mask correct but does not
// skip work without CUDA flash attention; the kqv product still runs
// over the full cache). Both classes share this builder.
class FusionKimiK3Graph final : public FusionDeltaNetBase {
public:
    FusionKimiK3Graph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                      const std::vector<bool>& recurrent, int64_t head_k_mla, int64_t head_v_mla,
                      int64_t res_block_size, int64_t expert_latent)
        : FusionDeltaNetBase(model, ubatch, cparams), recurrent_(recurrent), head_k_(head_k_mla),
          head_v_(head_v_mla), res_bs_(res_block_size), expert_latent_(expert_latent) { build(); }

private:
    const std::vector<bool>& recurrent_;
    int64_t head_k_;
    int64_t head_v_;
    int64_t res_bs_;
    int64_t expert_latent_;

    FusionTensor decompress_per_head(const FusionArchLayer& layer, const char* role, FusionTensor latent,
                                     int64_t n_head) {
        const FusionTensor w = layer.t(role);
        const int64_t tokens = latent.ne_dim(1);
        FusionTensor acc = FusionTensor::absent();
        for (int64_t h = 0; h < n_head; ++h) {
            FusionTensor wh = view_2d(w, w.ne_dim(0), w.ne_dim(1), w.nb_dim(1), h * w.nb_dim(2));
            if (wh.ne_dim(0) != latent.ne_dim(0)) {
                wh = transpose(wh);
            }
            FusionTensor part = reshape_3d(mul_mat(wh, latent), w.ne_dim(0), 1, tokens);
            acc = acc.present ? concat(acc, part, 1) : part;
        }
        return acc;
    }

    FusionTensor build_situ(FusionTensor up_in, FusionTensor gate, FusionTensor up, int il) {
        // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * up'
        // up' = linear_beta*tanh(up/linear_beta) when linear_beta > 0.
        (void) up_in;
        const auto& hp = model().hparams();
        const float beta = hp.situ_beta;
        const float lb = hp.situ_linear_beta;
        if (!(beta > 0.0f)) {
            throw std::runtime_error("kimi-k3: activation.situ_beta must be > 0");
        }
        FusionTensor act = scale(tanh(scale(gate, 1.0f / beta)), beta);
        act = mul(act, sigmoid(gate));
        FusionTensor u = up;
        if (lb > 0.0f) {
            u = scale(tanh(scale(u, 1.0f / lb)), lb);
        }
        FusionTensor hidden = mul(act, u);
        cb(hidden, "ffn_situ", il);
        return hidden;
    }

    FusionTensor build_layer_attn_mla(FusionTensor cur, FusionTensor inp_pos, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_head = hp.n_head();
        const int64_t rope_dim = hp.n_rot();
        const int64_t nope_dim = head_k_ - rope_dim;
        const int64_t kv_lora = hp.n_lora_kv;
        const int64_t n_tokens = cur.ne_dim(1);

        FusionTensor q_all;
        if (layer.has("wq_a")) {
            q_all = build_lora_mm(layer.t("wq_a"), cur);
            q_all = build_norm(q_all, layer.t("attn_q_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            q_all = build_lora_mm(layer.t("wq_b"), q_all);
        } else {
            q_all = build_lora_mm(layer.t("wq"), cur);
        }
        FusionTensor q_nope = view_3d(q_all, nope_dim, n_head, n_tokens, q_all.row_size(),
                                      arch_row_size(q_all.type, head_k_), 0);
        FusionTensor q_pe = view_3d(q_all, rope_dim, n_head, n_tokens, q_all.row_size(),
                                    arch_row_size(q_all.type, head_k_),
                                    arch_row_size(q_all.type, nope_dim));

        FusionTensor kv_full = build_lora_mm(layer.t("wkv_a_mqa"), cur);
        FusionTensor kv_cmpr = view_2d(kv_full, kv_lora, n_tokens, kv_full.nb_dim(1), 0);
        FusionTensor k_pe = view_3d(kv_full, rope_dim, 1, n_tokens, kv_full.row_size(),
                                    kv_full.row_size(), kv_lora * kv_full.element_size());
        (void) inp_pos; // Kimi MLA applies no RoPE (nope-only)
        kv_cmpr = build_norm(kv_cmpr, layer.t("attn_kv_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);

        FusionTensor k_nope = decompress_per_head(layer, "wk_b", kv_cmpr, n_head);
        FusionTensor v = decompress_per_head(layer, "wv_b", kv_cmpr, n_head);
        v = cont(v);

        FusionTensor q_states = concat(q_nope, q_pe, 0);
        FusionTensor k_rep = repeat(k_pe, q_pe);
        FusionTensor k_states = concat(k_nope, k_rep, 0);
        cb(q_states, "q_states", il);
        cb(k_states, "k_states", il);
        cb(v, "v_states", il);

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k_));
        (void) n_tokens;
        FusionTensor out = build_attn(FusionTensor::absent(), FusionTensor::absent(), q_states, k_states, v, kq_scale, il, true);
        cb(out, "mla_out_raw", il);

        if (layer.has("wqkv_gate")) {
            // sigmoid gate reads the (normed) layer input, applied before o_proj
            FusionTensor g = sigmoid(build_lora_mm(layer.t("wqkv_gate"), cur));
            out = mul(out, g);
            cb(out, "mla_gated", il);
        }
        return mul_mat(layer.t("wo"), out);
    }

    FusionTensor build_layer_attn_linear(FusionGraphInputRs* inp, FusionTensor cur, FusionRecurrentState* st, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_head = hp.n_head();
        const int64_t head_dim = hp.n_embd_head_kda;
        const int64_t d_inner = head_dim * n_head;
        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;

        const FusionTensor conv_states_all = st->get_r_l(il);
        const FusionTensor conv_state_all = build_rs(inp, conv_states_all, conv_states_all.ne_dim(0), n_seqs);

        FusionTensor q = build_kda_conv1d(inp, conv_states_all, conv_state_all, 0,
                                          mul_mat(layer.t("wq"), cur), layer.t("ssm_q_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        FusionTensor k = build_kda_conv1d(inp, conv_states_all, conv_state_all, 1,
                                          mul_mat(layer.t("wk"), cur), layer.t("ssm_k_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        FusionTensor v = build_kda_conv1d(inp, conv_states_all, conv_state_all, 2,
                                          mul_mat(layer.t("wv"), cur), layer.t("ssm_v_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        cb(q, "kda_q_conv", il);
        cb(k, "kda_k_conv", il);
        cb(v, "kda_v_conv", il);

        // decay gate: lower-bounded form when kda.gate_lower_bound is
        // set (ssm_a holds -exp(A_log)):
        //   lb * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))
        // else the kimi-linear softplus form.
        FusionTensor g1 = build_lora_mm(layer.t("ssm_f_b"), build_lora_mm(layer.t("ssm_f_a"), cur));
        g1 = add(g1, layer.t("ssm_dt_b"));
        FusionTensor a_vec = reshape_3d(layer.t("ssm_a"), 1, n_head, 1);
        if (hp.kda_gate_lower_bound < 0.0f) {
            g1 = reshape_3d(g1, head_dim, n_head, cur.ne_dim(1));
            // exp(A_log) = -ssm_a, so sigmoid(-ssm_a * x ..) == sigmoid(x * a_vec) negated:
            // upstream: lb * sigmoid( scale( mul(g1, A), -1 ) ) with A = -exp(A_log).
            g1 = mul(g1, a_vec);
            g1 = sigmoid(scale(g1, -1.0f));
            g1 = scale(g1, hp.kda_gate_lower_bound);
        } else {
            g1 = softplus(g1);
            g1 = reshape_3d(g1, head_dim, n_head, cur.ne_dim(1));
            g1 = mul(g1, a_vec);
        }
        cb(g1, "kda_g1", il);
        g1 = reshape_4d(g1, head_dim, n_head, n_seq_tokens, n_seqs);

        FusionTensor beta = mul_mat(layer.t("ssm_beta"), cur);
        beta = sigmoid(reshape_4d(beta, 1, n_head, n_seq_tokens, n_seqs));
        cb(beta, "kda_beta", il);

        q = cont(l2_norm(q, hp.f_norm_rms_eps));
        k = cont(l2_norm(k, hp.f_norm_rms_eps));

        const FusionTensor ssm_states_all = st->get_s_l(il);
        FusionTensor state = build_rs(inp, ssm_states_all, hp.n_embd_s(), n_seqs);
        state = reshape_4d(state, head_dim, head_dim, n_head, n_seqs);

        FusionTensor out = build_recurrent_attn(inp, ssm_states_all, q, k, v, g1, beta, state, il);

        // single full-rank output gate (not kimi-linear's g_a/g_b pair)
        FusionTensor cur_2d = reshape_2d(cur, cur.ne_dim(0), n_seq_tokens * n_seqs);
        FusionTensor g2 = build_lora_mm(layer.t("ssm_g"), cur_2d);
        g2 = reshape_3d(g2, head_dim, n_head, n_seq_tokens * n_seqs);

        out = reshape_3d(out, head_dim, n_head, n_seq_tokens * n_seqs);
        out = build_norm(out, layer.t("ssm_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        out = mul(out, sigmoid(g2));
        out = reshape_2d(cont(out), d_inner, cur.ne_dim(1));
        return mul_mat(layer.t("wo"), out);
    }

    FusionTensor build_latent_moe(FusionTensor cur, const FusionArchLayer& layer, int il) {
        const auto& hp = model().hparams();
        FusionTensor identity = cur;
        FusionTensor routed_in = layer.has("ffn_routed_down") ? build_lora_mm(layer.t("ffn_routed_down"), cur) : cur;

        // router scores the full-width input; experts take the latent one.
        // The precomputed logits already absorb the router bias here
        // (build_moe_ffn forbids a bias alongside precomp_probs).
        FusionTensor logits = build_lora_mm(layer.t("ffn_gate_inp"), identity);
        if (layer.has("ffn_exp_probs_b")) {
            logits = add(logits, layer.t("ffn_exp_probs_b"));
        }
        cb(logits, "ffn_moe_logits", il);

        FusionTensor moe_out = build_moe_ffn(routed_in, FusionTensor::absent(),
                                             layer.t("ffn_up_exps"), layer.t("ffn_gate_exps"),
                                             layer.t("ffn_down_exps"), FusionTensor::absent(),
                                             hp.n_expert, hp.n_expert_used,
                                             FusionFfnAct::kSitu, hp.expert_weights_norm, hp.expert_weights_scale,
                                             fusion_gating_from_wire(hp.expert_gating_func), il,
                                             FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                                             logits, false, 0.0f, 0.0f,
                                             FusionTensor::absent(), 0.0f, 0.0f,
                                             hp.situ_beta, hp.situ_linear_beta, 1e-20f);
        cb(moe_out, "ffn_moe_out", il);

        if (layer.has("ffn_routed_norm")) {
            moe_out = build_norm(moe_out, layer.t("ffn_routed_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        }
        if (layer.has("ffn_routed_up")) {
            moe_out = build_lora_mm(layer.t("ffn_routed_up"), moe_out);
        }

        if (layer.has("ffn_gate_shexp")) {
            const FusionTensor g = build_lora_mm(layer.t("ffn_gate_shexp"), identity);
            const FusionTensor u = build_lora_mm(layer.t("ffn_up_shexp"), identity);
            FusionTensor sh = build_situ(identity, g, u, il);
            sh = build_lora_mm(layer.t("ffn_down_shexp"), sh);
            cb(sh, "ffn_shexp", il);
            moe_out = add(moe_out, sh);
        }

        cb(moe_out, "ffn_out", il);
        return moe_out;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t head_dim = hp.n_embd_head_kda;
        const int64_t d_inner = head_dim * hp.n_head();
        const int64_t conv_len = hp.ssm_d_conv > 0 ? static_cast<int64_t>(hp.ssm_d_conv) - 1 : 0;
        const int64_t conv_size = 3 * conv_len * d_inner;
        const int64_t ssm_size = hp.n_embd_s();

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        (void) inp_pos; // nope-only MLA: no position input downstream

        // cross-layer residual attention: banked checkpoints are summed
        // (mean mix); see the file scope note for the approximation.
        FusionTensor res_stack_sum = FusionTensor::absent();
        int64_t res_stack_count = 0;

        const FusionKimiK3Model& k3 = static_cast<const FusionKimiK3Model&>(model());
        FusionTensor output_res_score = k3.output_res_score();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor prefix_sum = inpL;
            const auto& layer = model().layer(il);
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor cur = prefix_sum;
            if (res_bs_ > 0 && res_stack_sum.present) {
                const FusionTensor w = layer.t("attn_res_score");
                FusionTensor sc_src = mul(rms_norm(res_stack_sum, hp.f_norm_rms_eps), w);
                sc_src = sum_rows(sc_src);
                cb(sc_src, "res_attn_score", il);
                FusionTensor sc_cur = mul(rms_norm(cur, hp.f_norm_rms_eps), w);
                sc_cur = sum_rows(sc_cur);
                cb(sc_cur, "res_cur_score", il);
                FusionTensor mean = scale(res_stack_sum, 1.0f / static_cast<float>(res_stack_count));
                cur = add(mean, cur);
            }

            bool banked = false;
            if (res_bs_ > 0 && (static_cast<int64_t>(il) % res_bs_) == 0) {
                res_stack_sum = res_stack_sum.present ? add(res_stack_sum, prefix_sum) : prefix_sum;
                res_stack_count += 1;
                banked = true;
            }

            cur = build_norm(cur, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            if (is_recr) {
                FusionTensor conv_state = input_tensor("kimik3_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("kimik3_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_layer_attn_linear(&inp, cur, &st, il);
            } else {
                cur = build_layer_attn_mla(cur, inp_pos, il);
            }

            prefix_sum = banked ? cur : add(prefix_sum, cur);
            cb(prefix_sum, "prefix_sum_attn", il);

            cur = prefix_sum;
            if (res_bs_ > 0 && res_stack_sum.present && !banked) {
                const FusionTensor w = layer.t("ffn_res_score");
                FusionTensor sc_src = mul(rms_norm(res_stack_sum, hp.f_norm_rms_eps), w);
                sc_src = sum_rows(sc_src);
                cb(sc_src, "res_ffn_score", il);
                FusionTensor sc_cur = mul(rms_norm(cur, hp.f_norm_rms_eps), w);
                sc_cur = sum_rows(sc_cur);
                cb(sc_cur, "res_ffn_cur_score", il);
                FusionTensor mean = scale(res_stack_sum, 1.0f / static_cast<float>(res_stack_count));
                cur = add(mean, cur);
            } else if (res_bs_ > 0 && res_stack_sum.present && banked) {
                // banked layer: upstream still runs res_mix for the FFN
                // score; the restart already zeroed the prefix, so the
                // FFN input is the (already banked) attention output.
                const FusionTensor w = layer.t("ffn_res_score");
                FusionTensor sc_src = mul(rms_norm(res_stack_sum, hp.f_norm_rms_eps), w);
                sc_src = sum_rows(sc_src);
                cb(sc_src, "res_ffn_score", il);
                FusionTensor sc_cur = mul(rms_norm(cur, hp.f_norm_rms_eps), w);
                sc_cur = sum_rows(sc_cur);
                cb(sc_cur, "res_ffn_cur_score", il);
            }

            cur = build_norm(cur, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);

            if (static_cast<uint32_t>(il) < hp.n_layer_dense_lead) {
                const FusionTensor g = build_lora_mm(layer.t("ffn_gate"), cur);
                const FusionTensor u = build_lora_mm(layer.t("ffn_up"), cur);
                FusionTensor hidden = build_situ(cur, g, u, il);
                cur = build_lora_mm(layer.t("ffn_down"), hidden);
                cb(cur, "ffn_out", il);
            } else {
                cur = build_latent_moe(cur, layer, il);
            }

            prefix_sum = add(prefix_sum, cur);
            cb(prefix_sum, "l_out", il);
            inpL = prefix_sum;
        }

        FusionTensor result = inpL;
        if (res_bs_ > 0 && res_stack_sum.present && output_res_score.present) {
            FusionTensor mean = scale(res_stack_sum, 1.0f / static_cast<float>(res_stack_count));
            result = add(mean, result);
            cb(result, "res_final_mix", -1);
        }

        result = build_norm(result, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }

}; // class


} // namespace

void FusionKimiK3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    uint32_t head_k = 0, head_v = 0;
    ml.get_u32("attention.key_length_mla", head_k, false);
    ml.get_u32("attention.value_length_mla", head_v, false);
    head_k_mla_ = head_k != 0 ? head_k : hp.n_embd_head_k();
    head_v_mla_ = head_v != 0 ? head_v : hp.n_embd_head_v();
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, false);
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("ssm.conv_kernel", hp.ssm_d_conv, true);
    ml.get_u32("kda.head_dim", hp.n_embd_head_kda, true);
    ml.get_f32("kda.gate_lower_bound", hp.kda_gate_lower_bound, false);
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);

    // n_head_kv == 0 marks a KDA (recurrent) layer. The common loader
    // keeps per-layer head arrays; fall back to ssm_f_a presence.
    recurrent_.assign(hp.n_layer(), false);
    bool from_array = false;
    if (const FusionKvValue* arr = ml.file.find_kv(ml.key("attention.recurrent_layers"))) {
        if (arr->kind == FusionKvValue::Kind::kArrU32) {
            for (size_t i = 0; i < recurrent_.size(); ++i) {
                if (i < arr->arr_u32.size()) recurrent_[i] = arr->arr_u32[i] != 0;
            }
            from_array = true;
        }
    }
    if (!from_array && manifest_ != nullptr) {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = manifest_->tensors.count(tn("ssm_f_a", "weight", static_cast<int>(i))) != 0;
        }
    }
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, true); // raw wire code
    ml.get_u32("expert_latent_length", hp.n_expert_latent, false);
    ml.get_u32("attention.res_block_size", hp.attn_res_block_size, true);
    ml.get_f32("activation.situ_beta", hp.situ_beta, true);
    ml.get_f32("activation.situ_linear_beta", hp.situ_linear_beta, true);
    if (!(hp.situ_beta > 0.0f)) throw std::runtime_error("kimi-k3: activation.situ_beta must be > 0");
    set_size_label(hp.n_layer() == 93 ? "2.8T-A50B" : "unknown");
}

void FusionKimiK3Model::load_arch_tensors(FusionArchLoader& /*ml*/) { load_k3_tensors(*this, false); }

std::unique_ptr<FusionArchGraphContext> FusionKimiK3Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionKimiK3Graph>(*this, ubatch, cparams, recurrent_,
                                               static_cast<int64_t>(head_k_mla_),
                                               static_cast<int64_t>(head_v_mla_),
                                               static_cast<int64_t>(hparams_.attn_res_block_size),
                                               static_cast<int64_t>(hparams_.n_expert_latent));
}

} // namespace quant
