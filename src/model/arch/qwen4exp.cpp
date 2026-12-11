// qwen4exp.cpp - Qwen4Exp gated-delta hybrid decoder (W7).
//
// Change notice: ported from pinned upstream src/models/qwen4exp.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared builder
// src/models/delta-net-base.cpp). Changed: Fusion naming
// (FusionQwen4expModel); loaders over FusionArchLoader; graph
// recorded on FusionDeltaNetBase; recurrent layers from
// attention.recurrent_layers (fallback: full_attention_interval);
// low-rank hyper-connection streams (grouped RMSNorm + down/up
// projections with sigmoid-gated mean collapse and identity-comb
// scatter); gated-delta layers with fused qkv/gate and beta/alpha
// projections split by view, sigmoid z gate; full layers with
// per-head QK norms, rope, sigmoid output gate, k-pool indexer
// recorded as score/top-k nodes; dense + MoE/shared FFN with
// per-token sigmoid shared-expert gate; named conv/SSM recurrent
// states (qwen4exp_conv_N / qwen4exp_ssm_N); C++20.
//
// Scope note: PLE (per-layer embedding) layers fail loud -- owned by
// archs-B segment-6. The QSA k-pool selection (pooled key cache,
// pool scoring, top-k cell mask) has no IR equivalent and is recorded
// as indexer projection/score nodes only; attention runs over the
// full cache. NextN/MTP blocks excluded (trunk layers only). Merged
// [a|b] checkpoint tensors are not accepted; split tensors required.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionQwen4expGraph final : public FusionDeltaNetBase {
public:
    FusionQwen4expGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                        const std::vector<bool>& recurrent, int64_t indexer_n_head, int64_t indexer_head_size,
                        int64_t indexer_top_k)
        : FusionDeltaNetBase(model, ubatch, cparams), recurrent_(recurrent),
          idx_heads_(indexer_n_head), idx_dim_(indexer_head_size), idx_topk_(indexer_top_k) { build(); }

private:
    const std::vector<bool>& recurrent_;
    int64_t idx_heads_;
    int64_t idx_dim_;
    int64_t idx_topk_;

    // Low-rank HC mix: grouped RMSNorm, down (silu) + up gate,
    // sigmoid-gated mean collapse; inject = scatter logits [hc, nt].
    void hc_mix(FusionTensor x, FusionTensor w_norm, FusionTensor w_down, FusionTensor w_up,
                FusionTensor w_inject, int il, FusionTensor& mixed, FusionTensor& inject) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = x.ne_dim(2);
        FusionTensor xn = mul(rms_norm(x, hp.f_norm_rms_eps), w_norm);
        xn = reshape_2d(xn, hc * hp.n_embd, nt);
        cb(xn, "hc_norm", il);
        FusionTensor lo = scale(build_lora_mm(w_down, xn), 1.0f / static_cast<float>(hc));
        if (w_inject.present) {
            inject = scale(build_lora_mm(w_inject, xn), 1.0f / static_cast<float>(hc));
            cb(inject, "hc_inject", il);
        } else {
            inject = FusionTensor::absent();
        }
        lo = silu(lo);
        FusionTensor gate = build_lora_mm(w_up, lo);
        cb(gate, "hc_gate", il);
        FusionTensor gated = reshape_3d(mul(xn, sigmoid(gate)), hp.n_embd, hc, nt);
        mixed = view_2d(gated, hp.n_embd, nt, gated.nb_dim(2), 0);
        mixed = cont(mixed);
        for (int64_t s = 1; s < hc; ++s) {
            mixed = add(mixed, view_2d(gated, hp.n_embd, nt, gated.nb_dim(2), s * gated.nb_dim(1)));
        }
        mixed = scale(mixed, 1.0f / static_cast<float>(hc));
        cb(mixed, "hc_mixed", il);
    }

    // Identity-comb scatter: residual + w * branch, per stream.
    FusionTensor hc_combine(FusionTensor residual, FusionTensor block_out, FusionTensor inject) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = residual.ne_dim(2);
        FusionTensor w = scale(sigmoid(inject), 2.0f); // [hc, nt]
        FusionTensor b = reshape_3d(block_out, hp.n_embd, 1, nt);
        b = repeat(b, new_tensor(block_out.type, hp.n_embd, hc, nt));
        FusionTensor w3 = reshape_3d(w, 1, hc, nt);
        return add(residual, mul(b, w3));
    }

    FusionTensor hc_mean(FusionTensor x) {
        const int64_t hc = x.ne_dim(1);
        FusionTensor acc = view_2d(x, x.ne_dim(0), x.ne_dim(2), x.nb_dim(2), 0);
        for (int64_t s = 1; s < hc; ++s) {
            acc = add(acc, view_2d(x, x.ne_dim(0), x.ne_dim(2), x.nb_dim(2), s * x.nb_dim(1)));
        }
        return scale(acc, 1.0f / static_cast<float>(hc));
    }

    FusionTensor build_layer_attn(FusionTensor cur, FusionTensor inp_pos, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_head = hp.n_head_at(static_cast<uint32_t>(il));
        const int64_t n_head_kv = hp.n_head_kv_at(static_cast<uint32_t>(il));
        const int64_t head_dim = hp.n_embd_head_k();
        const int64_t n_tokens = cur.ne_dim(1);

        auto qkv = build_qkv(layer, cur, head_dim, n_head, n_head_kv, il);
        FusionTensor q = qkv.q;
        FusionTensor k = qkv.k;
        FusionTensor v = qkv.v;

        q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        cb(q, "Qcur_normed", il);
        cb(k, "Kcur_normed", il);

        if (hp.has_rope(static_cast<uint32_t>(il))) {
            q = build_rope(q, inp_pos, il);
            k = build_rope(k, inp_pos, il);
        }
        cb(q, "Qcur", il);
        cb(k, "Kcur", il);
        cb(v, "Vcur", il);

        // QSA indexer (recorded nodes; selection not applied).
        FusionTensor top_k_rows = FusionTensor::absent();
        if (idx_topk_ > 0 && layer.has("index_q_proj")) {
            FusionTensor iq = build_lora_mm(layer.t("index_q_proj"), cur);
            iq = reshape_3d(iq, idx_dim_, idx_heads_, n_tokens);
            iq = build_norm(iq, layer.t("index_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            FusionTensor ik = build_lora_mm(layer.t("index_k_proj"), cur);
            ik = build_norm(ik, layer.t("index_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            ik = reshape_3d(ik, idx_dim_, 1, n_tokens);
            cb(iq, "indexer_q", il);
            cb(ik, "indexer_k", il);
            FusionTensor iw = fill(new_tensor(ArchElemType::F32, idx_heads_, n_tokens), 1.0f);
            FusionTensor scores = lightning_indexer(iq, ik, iw);
            cb(scores, "indexer_score", il);
            top_k_rows = top_k(scores, std::min<int64_t>(idx_topk_, scores.ne_dim(0)));
            cb(top_k_rows, "indexer_top_k", il);
        }

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il,
                                            true, FusionTensor::absent(), 0, 0.0f, 0.0f,
                                            FusionTensor::absent(), false, true, top_k_rows);
        cb(attn_core, "attn_pregate", il);

        // Qwen3Next-style: the Q projection packs [Q | gate]
        if (layer.has("wqkv_gate")) {
            FusionTensor gate = sigmoid(build_lora_mm(layer.t("wqkv_gate"), cur));
            attn_core = mul(attn_core, gate);
            cb(attn_core, "attn_gated", il);
        }
        return mul_mat(layer.t("wo"), attn_core);
    }

    FusionTensor build_layer_attn_linear(FusionGraphInputRs* inp, FusionTensor cur, FusionRecurrentState* st, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t d_inner = hp.ssm_d_inner;
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t head_k_dim = hp.ssm_d_state;
        const int64_t num_k_heads = hp.ssm_n_group;
        const int64_t num_v_heads = hp.ssm_dt_rank;
        const int64_t head_v_dim = d_inner / num_v_heads;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;
        const int64_t conv_kernel_size = hp.ssm_d_conv;
        const int64_t conv_channels = d_inner + 2 * num_k_heads * head_k_dim;

        FusionTensor qkv_mixed;
        FusionTensor z;
        if (layer.has("wqkv_z")) {
            FusionTensor qkvz = mul_mat(layer.t("wqkv_z"), cur);
            cb(qkvz, "linear_attn_qkvz", il);
            const int64_t n_z = head_v_dim * num_v_heads;
            const int64_t n_qkv = qkvz.ne_dim(0) - n_z;
            qkv_mixed = view_3d(qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz.nb_dim(1),
                                qkvz.nb_dim(1) * n_seq_tokens, 0);
            z = view_2d(qkvz, n_z, n_seq_tokens * n_seqs, qkvz.nb_dim(1),
                        arch_row_size(qkvz.type, n_qkv));
        } else {
            const int64_t key_d = head_k_dim * num_k_heads;
            const int64_t val_d = head_v_dim * num_v_heads;
            FusionTensor q_am = reshape_3d(mul_mat(layer.t("wq"), cur), key_d, n_seq_tokens, n_seqs);
            FusionTensor k_am = reshape_3d(mul_mat(layer.t("wk"), cur), key_d, n_seq_tokens, n_seqs);
            FusionTensor v_am = reshape_3d(mul_mat(layer.t("wv"), cur), val_d, n_seq_tokens, n_seqs);
            FusionTensor cat = concat(concat(q_am, k_am, 0), v_am, 0);
            qkv_mixed = reshape_3d(cat, cat.ne_dim(0), n_seq_tokens, n_seqs);
            z = mul_mat(layer.t("wqkv_gate"), cur);
        }
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);
        cb(z, "z", il);

        FusionTensor beta;
        FusionTensor alpha;
        if (layer.has("ssm_beta_alpha_cat")) {
            FusionTensor mixed_ba = mul_mat(layer.t("ssm_beta_alpha_cat"), cur);
            cb(mixed_ba, "beta_alpha", il);
            const int64_t ba_new_dim = 2 * num_v_heads / num_k_heads;
            FusionTensor ba_reshaped = reshape_4d(mixed_ba, ba_new_dim, num_k_heads, n_seq_tokens, n_seqs);
            FusionTensor b_view = view_4d(ba_reshaped, num_v_heads / num_k_heads, num_k_heads, n_seq_tokens, n_seqs,
                                          ba_reshaped.nb_dim(1), ba_reshaped.nb_dim(2), ba_reshaped.nb_dim(3), 0);
            FusionTensor a_view = view_4d(ba_reshaped, num_v_heads / num_k_heads, num_k_heads, n_seq_tokens, n_seqs,
                                          ba_reshaped.nb_dim(1), ba_reshaped.nb_dim(2), ba_reshaped.nb_dim(3),
                                          (num_v_heads / num_k_heads) * ba_reshaped.element_size());
            beta = sigmoid(b_view);
            alpha = cont(reshape_3d(a_view, num_v_heads, n_seq_tokens, n_seqs));
        } else {
            beta = sigmoid(reshape_4d(mul_mat(layer.t("ssm_beta"), cur), 1, num_v_heads, n_seq_tokens, n_seqs));
            alpha = reshape_3d(mul_mat(layer.t("ssm_alpha"), cur), num_v_heads, n_seq_tokens, n_seqs);
        }
        FusionTensor gate = reshape_4d(mul(softplus(add(alpha, layer.t("ssm_dt_b"))), layer.t("ssm_a")),
                                       1, num_v_heads, n_seq_tokens, n_seqs);
        cb(gate, "gate", il);
        beta = reshape_4d(beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        const FusionTensor conv_states_all = st->get_r_l(il);
        const FusionTensor ssm_states_all = st->get_s_l(il);

        FusionTensor conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

        FusionTensor state = build_rs(inp, ssm_states_all, hp.n_embd_s(), n_seqs);
        state = reshape_4d(state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
        cb(state, "state_predelta", il);

        FusionTensor conv_out = silu(ssm_conv(conv_input, layer.t("ssm_conv1d")));
        cb(conv_out, "conv_output_silu", il);

        const int64_t nb1_qkv = conv_out.row_size();
        FusionTensor q_conv = view_4d(conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                      conv_out.element_size() * head_k_dim, nb1_qkv,
                                      nb1_qkv * n_seq_tokens, 0);
        FusionTensor k_conv = view_4d(conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                      conv_out.element_size() * head_k_dim, nb1_qkv,
                                      nb1_qkv * n_seq_tokens,
                                      head_k_dim * num_k_heads * conv_out.element_size());
        FusionTensor v_conv = view_4d(conv_out, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                                      conv_out.element_size() * head_v_dim, nb1_qkv,
                                      nb1_qkv * n_seq_tokens,
                                      arch_row_size(conv_out.type, 2 * head_k_dim * num_k_heads));
        cb(q_conv, "q_conv", il);
        cb(k_conv, "k_conv", il);
        cb(v_conv, "v_conv", il);

        q_conv = cont(l2_norm(q_conv, hp.f_norm_rms_eps));
        k_conv = cont(l2_norm(k_conv, hp.f_norm_rms_eps));
        if (num_k_heads != num_v_heads) {
            const int64_t repeat_factor = num_v_heads / num_k_heads;
            FusionTensor q_rep = repeat(reshape_4d(q_conv, head_k_dim, 1, num_k_heads, n_seq_tokens * n_seqs),
                                        new_tensor(q_conv.type, head_k_dim, repeat_factor, num_k_heads, n_seq_tokens * n_seqs));
            FusionTensor k_rep = repeat(reshape_4d(k_conv, head_k_dim, 1, num_k_heads, n_seq_tokens * n_seqs),
                                        new_tensor(k_conv.type, head_k_dim, repeat_factor, num_k_heads, n_seq_tokens * n_seqs));
            q_conv = reshape_4d(q_rep, head_k_dim, num_k_heads * repeat_factor, n_seq_tokens, n_seqs);
            k_conv = reshape_4d(k_rep, head_k_dim, num_k_heads * repeat_factor, n_seq_tokens, n_seqs);
        }
        v_conv = cont(v_conv);

        FusionTensor output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

        FusionTensor z_2d = reshape_4d(z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
        FusionTensor normed = build_norm(output, layer.t("ssm_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        // Qwen4Exp: sigmoid output gate (not silu as in Qwen3.5)
        FusionTensor gated = mul(normed, sigmoid(z_2d));
        FusionTensor final_output = reshape_2d(gated, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
        cb(final_output, "final_output", il);

        return mul_mat(layer.t("ssm_out"), final_output);
    }

    FusionTensor build_layer_ffn(FusionTensor cur, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);

        if (il < static_cast<int>(hp.n_layer_dense_lead)) {
            FusionTensor out = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(),
                                         layer.t("ffn_gate"), FusionTensor::absent(),
                                         layer.t("ffn_down"), FusionTensor::absent(),
                                         FusionFfnAct::kSilu, il);
            cb(out, "ffn_out", il);
            return out;
        }

        FusionTensor moe_out = build_moe_ffn(cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                             layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                             layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                             FusionFfnAct::kSilu, hp.expert_weights_norm, hp.expert_weights_scale,
                                             fusion_gating_from_wire(hp.expert_gating_func), il);
        cb(moe_out, "ffn_moe_out", il);

        FusionTensor shexp = build_ffn(cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                       layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                       layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                       FusionFfnAct::kSilu, il);
        cb(shexp, "ffn_shexp", il);

        // shared expert has its own per-token sigmoid gate
        if (layer.has("ffn_gate_inp_shexp")) {
            FusionTensor shared_gate = sigmoid(build_lora_mm(layer.t("ffn_gate_inp_shexp"), cur));
            cb(shared_gate, "shared_expert_gate_sigmoid", il);
            shexp = mul(shexp, shared_gate);
        }
        FusionTensor out = add(moe_out, shexp);
        cb(out, "ffn_out", il);
        return out;
    }

    void build() {
        const auto& hp = model().hparams();
        const auto& qm = static_cast<const FusionQwen4expModel&>(model());
        const int64_t n_layer = hp.n_layer();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t conv_len = hp.ssm_d_conv > 0 ? static_cast<int64_t>(hp.ssm_d_conv) - 1 : 0;
        const int64_t conv_channels = static_cast<int64_t>(hp.ssm_d_inner) +
                                      2 * static_cast<int64_t>(hp.ssm_n_group) * hp.ssm_d_state;
        const int64_t conv_size = conv_len * conv_channels;
        const int64_t ssm_size = hp.n_embd_s();

        if (hc <= 1) {
            throw std::runtime_error("qwen4exp graph: hyper_connection_count must be > 1");
        }

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        const int64_t n_tokens = inpL.ne_dim(1);
        FusionTensor streams = reshape_3d(inpL, hp.n_embd, 1, n_tokens);
        streams = repeat(streams, new_tensor(ArchElemType::F32, hp.n_embd, hc, n_tokens));
        cb(streams, "hc_init", -1);

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = reshape_2d(streams, hp.n_embd * hc, n_tokens);
            const auto& layer = model().layer(il);
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor residual = streams;
            FusionTensor mixed, inject;
            hc_mix(streams, layer.t("hc_attn_norm"), layer.t("hc_attn_down"), layer.t("hc_attn_up"),
                   layer.t("hc_attn_inject"), il, mixed, inject);
            FusionTensor cur = mixed;
            cb(cur, "hc_attn_pre", il);

            if (is_recr) {
                FusionTensor conv_state = input_tensor("qwen4exp_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("qwen4exp_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_layer_attn_linear(&inp, cur, &st, il);
            } else {
                cur = build_layer_attn(cur, inp_pos, il);
            }
            cb(cur, "attn_block_out", il);
            streams = hc_combine(residual, cur, inject);
            cb(streams, "hc_attn_out", il);

            residual = streams;
            hc_mix(streams, layer.t("hc_ffn_norm"), layer.t("hc_ffn_down"), layer.t("hc_ffn_up"),
                   layer.t("hc_ffn_inject"), il, mixed, inject);
            cur = mixed;
            cb(cur, "hc_ffn_pre", il);
            cur = build_layer_ffn(cur, il);
            streams = hc_combine(residual, cur, inject);
            streams = build_cvec(streams, il);
            cb(streams, "l_out", il);
        }

        // Final HC head mix carries the output norm (no output_norm tensor)
        FusionTensor result;
        {
            FusionTensor head_mixed, head_inject;
            hc_mix(streams, qm.hc_head_norm(), qm.hc_head_down(), qm.hc_head_up(),
                   FusionTensor::absent(), -1, head_mixed, head_inject);
            result = head_mixed;
        }
        cb(result, "hc_head", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionQwen4expModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_u32("expert_shared_feed_forward_length", hp.n_ff_shexp, false);
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("ssm.conv_kernel", hp.ssm_d_conv, true);
    ml.get_u32("ssm.inner_size", hp.ssm_d_inner, true);
    ml.get_u32("ssm.state_size", hp.ssm_d_state, true);
    ml.get_u32("ssm.time_step_rank", hp.ssm_dt_rank, true);
    ml.get_u32("ssm.group_count", hp.ssm_n_group, true);
    if (hp.ssm_d_conv == 0 || hp.ssm_d_inner == 0 || hp.ssm_d_state == 0 || hp.ssm_dt_rank == 0 || hp.ssm_n_group == 0) {
        throw std::runtime_error("qwen4exp: ssm geometry must be > 0");
    }
    ml.get_u32("hyper_connection_count", hp.dsv4_hc_mult, true);
    ml.get_u32("hyper_connection_low_rank", hp.hc_low_rank, true);
    if (hp.dsv4_hc_mult <= 1) {
        throw std::runtime_error("qwen4exp: hyper_connection_count must be > 1");
    }

    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_u32("attention.indexer_head_count", indexer_n_head_, true);
    ml.get_u32("attention.indexer_key_length", indexer_head_size_, true);
    ml.get_u32("attention.indexer_top_k", indexer_top_k_, true);
    ml.get_i32_arr("attention.compress_ratios", hp.dsv4_compress_ratios, false);
    if (!hp.dsv4_compress_ratios.empty()) {
        const int32_t r0 = hp.dsv4_compress_ratios[0];
        for (int32_t r : hp.dsv4_compress_ratios) {
            if (r != r0) {
                throw std::runtime_error("qwen4exp: QSA layers must share one compress ratio");
            }
        }
        indexer_kpool_ = static_cast<uint32_t>(r0);
        if (indexer_kpool_ <= 1 || indexer_top_k_ % indexer_kpool_ != 0) {
            throw std::runtime_error("qwen4exp: QSA needs a compress ratio above 1 dividing the budget");
        }
    }

    // PLE is B-owned (segment-6); fail loud if a PLE layer is declared.
    {
        std::vector<uint32_t> ple_layers;
        if (ml.get_u32_arr("ple.layers", ple_layers, false) && !ple_layers.empty()) {
            throw std::runtime_error(ml.key("ple.layers") + ": PLE layers are owned by archs-B segment-6");
        }
    }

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
    if (!from_array) {
        uint32_t interval = 4;
        if (ml.get_u32("attention.full_attention_interval", interval, false) && interval > 0) {
            for (uint32_t i = 0; i < hp.n_layer(); ++i) {
                recurrent_[i] = (i % interval) != (interval - 1);
            }
        }
    }
    set_size_label("unknown");
}

void FusionQwen4expModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t hc = hp.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr = hp.hc_low_rank;
    const int64_t head_dim = hp.n_embd_head_k();

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }
    // No output_norm upstream: the final HC head norm carries it.
    hc_head_norm_ = create_tensor(tn("hc_head_norm", "weight"), {n_embd, hc}, kTensorRequired);
    hc_head_down_ = create_tensor(tn("hc_head_down", "weight"), {hc_dim, hc_lr}, kTensorRequired);
    hc_head_up_ = create_tensor(tn("hc_head_up", "weight"), {hc_lr, hc_dim}, kTensorRequired);

    const int64_t head_k_dim = hp.ssm_d_state;
    const int64_t n_k_heads = hp.ssm_n_group;
    const int64_t n_v_heads = hp.ssm_dt_rank;
    const int64_t key_dim = head_k_dim * n_k_heads;
    const int64_t value_dim = head_k_dim * n_v_heads;
    const int64_t conv_dim = key_dim * 2 + value_dim;

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);
        const bool is_recr = i < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(i)] : false;

        layer.set("hc_attn_norm", create_tensor(tn("hc_attn_norm", "weight", i), {n_embd, hc}, kTensorRequired));
        layer.set("hc_attn_up", create_tensor(tn("hc_attn_up", "weight", i), {hc_lr, hc_dim}, kTensorRequired));
        layer.set("hc_attn_down", create_tensor(tn("hc_attn_down", "weight", i), {hc_dim, hc_lr}, kTensorRequired));
        layer.set("hc_attn_inject", create_tensor(tn("hc_attn_inject", "weight", i), {hc_dim, hc}, kTensorRequired));
        layer.set("hc_ffn_norm", create_tensor(tn("hc_ffn_norm", "weight", i), {n_embd, hc}, kTensorRequired));
        layer.set("hc_ffn_up", create_tensor(tn("hc_ffn_up", "weight", i), {hc_lr, hc_dim}, kTensorRequired));
        layer.set("hc_ffn_down", create_tensor(tn("hc_ffn_down", "weight", i), {hc_dim, hc_lr}, kTensorRequired));
        layer.set("hc_ffn_inject", create_tensor(tn("hc_ffn_inject", "weight", i), {hc_dim, hc}, kTensorRequired));

        if (is_recr) {
            create_qkv_tensors(layer, i, n_embd, key_dim, key_dim, value_dim, kTensorRequired);
            layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, value_dim}, kTensorRequired));
            layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i), {hp.ssm_d_conv, conv_dim}, kTensorRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {n_v_heads}, kTensorRequired));
            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {n_v_heads}, kTensorRequired));
            layer.set("ssm_beta", create_tensor(tn("ssm_beta", "weight", i), {n_embd, n_v_heads}, kTensorRequired));
            layer.set("ssm_alpha", create_tensor(tn("ssm_alpha", "weight", i), {n_embd, n_v_heads}, kTensorRequired));
            layer.set("ssm_norm", create_tensor(tn("ssm_norm", "weight", i), {head_k_dim}, kTensorRequired));
            layer.set("ssm_out", create_tensor(tn("ssm_out", "weight", i), {value_dim, n_embd}, kTensorRequired));
        } else {
            const int64_t n_head_kv = hp.n_head_kv_at(il);
            create_qkv_tensors(layer, i, n_embd, head_dim * n_head, head_dim * n_head_kv, head_dim * n_head_kv,
                               kTensorRequired);
            layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i),
                                                 {n_embd, head_dim * n_head}, kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_dim * n_head, n_embd}, kTensorRequired));
            layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {head_dim}, kTensorRequired));
            layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {head_dim}, kTensorRequired));
            layer.set("index_q_proj", create_tensor(tn("indexer_q_proj", "weight", i),
                                                    {n_embd, static_cast<int64_t>(indexer_n_head_) * static_cast<int64_t>(indexer_head_size_)},
                                                    kTensorRequired));
            layer.set("index_k_proj", create_tensor(tn("indexer_k_proj", "weight", i),
                                                    {n_embd, static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("index_q_norm", create_tensor(tn("index_q_norm", "weight", i),
                                                    {static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("index_k_norm", create_tensor(tn("index_k_norm", "weight", i),
                                                    {static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
        }

        if (il < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, hp.n_ff_at(il)}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, hp.n_ff_at(il)}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {hp.n_ff_at(il), n_embd}, kTensorRequired));
        } else {
            uint32_t n_ff_exp_u = 0;
            const int64_t n_ff_exp_v = hp.ff_exp_at(il, n_ff_exp_u) ? static_cast<int64_t>(n_ff_exp_u)
                                                                    : hp.n_ff / (hp.n_expert_used > 0 ? hp.n_expert_used : 1);
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, hp.n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                     {n_embd, n_ff_exp_v, hp.n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                                   {n_embd, n_ff_exp_v, hp.n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                     {n_ff_exp_v, n_embd, hp.n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {static_cast<int64_t>(hp.n_expert)},
                                                       kTensorNotRequired));
            const int64_t n_ff_shexp = hp.n_ff_shexp > 0 ? static_cast<int64_t>(hp.n_ff_shexp) : hp.n_ff;
            layer.set("ffn_gate_inp_shexp", create_tensor(tn("ffn_gate_inp_shexp", "weight", i), {n_embd}, kTensorRequired));
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionQwen4expModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    return std::make_unique<FusionQwen4expGraph>(*this, ubatch, cparams, recurrent_,
                                                 static_cast<int64_t>(indexer_n_head_),
                                                 static_cast<int64_t>(indexer_head_size_),
                                                 static_cast<int64_t>(indexer_top_k_));
}

} // namespace quant
