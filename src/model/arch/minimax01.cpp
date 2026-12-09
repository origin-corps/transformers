// minimax01.cpp - MiniMax-01 hybrid lightning-attention MoE decoder (W7).
//
// Change notice: ported from pinned upstream src/models/minimax-01.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionMinimax01Model); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; recurrent (lightning)
// layers from attention.recurrent_layers or full_attention_interval
// (default 8); lightning attention composed from mul_mat primitives
// with named runtime inputs for slopes and q/k/diag decay exponents
// (upstream computes them from ubatch positions in its input class;
// callers supply them by name here); per-layer slope scaling;
// residual_scale applied to both residual branches; MoE FFN on every
// layer; named per-layer lightning states (minimax01_ssm_N); C++20.
//
// Scope note: decay/slope input tensors are recorded, not computed;
// numeric execution requires the caller to supply them.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionMinimax01ModelGraph final : public FusionArchGraphContext {
public:
    FusionMinimax01ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                              const std::vector<bool>& recurrent)
        : FusionArchGraphContext(model, ubatch, cparams), recurrent_(recurrent) { build(); }

private:
    const std::vector<bool>& recurrent_;

    FusionTensor build_layer_attn(FusionTensor cur, FusionTensor inp_pos, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
        FusionTensor q = build_rope(qkv.q, inp_pos, il);
        FusionTensor k = build_rope(qkv.k, inp_pos, il);
        cb(q, "Qcur", il);
        cb(k, "Kcur", il);
        cb(qkv.v, "Vcur", il);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));
        return build_attn(layer.t("wo"), FusionTensor::absent(), q, k, qkv.v, kq_scale, il, true);
    }

    FusionTensor build_layer_attn_linear(FusionTensor cur, FusionTensor slopes, FusionTensor q_decay_exp,
                                         FusionTensor k_decay_exp, FusionTensor diag_decay_exp,
                                         FusionRecurrentState* st, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_head = hp.n_head();
        const int64_t n_embd_head = hp.n_embd_head_k();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;
        const int64_t n_tokens = cur.ne_dim(1);
        const int64_t n_layer = hp.n_layer();

        FusionGraphInputRs inp_rs;
        inp_rs.mctx = st;

        const float slope_scale = n_layer > 1 ? (1.0f - static_cast<float>(il) / static_cast<float>(n_layer - 1) + 1e-5f) : 1.0f;
        FusionTensor slope_rate = scale(slopes, slope_scale);
        cb(slope_rate, "slope_rate", il);

        FusionTensor cur4 = reshape_4d(cur, cur.ne_dim(0), n_seq_tokens, 1, n_seqs);
        FusionTensor qkv_cur = silu(mul_mat(layer.t("wqkv"), cur4));
        qkv_cur = reshape_4d(qkv_cur, n_embd_head * 3, n_head, n_seq_tokens, n_seqs);

        FusionTensor q_cur = view_4d(qkv_cur, n_embd_head, n_head, n_seq_tokens, n_seqs,
                                     qkv_cur.nb_dim(1), qkv_cur.nb_dim(2), qkv_cur.nb_dim(3), 0);
        FusionTensor k_cur = view_4d(qkv_cur, n_embd_head, n_head, n_seq_tokens, n_seqs,
                                     qkv_cur.nb_dim(1), qkv_cur.nb_dim(2), qkv_cur.nb_dim(3),
                                     n_embd_head * qkv_cur.element_size());
        FusionTensor v_cur = view_4d(qkv_cur, n_embd_head, n_head, n_seq_tokens, n_seqs,
                                     qkv_cur.nb_dim(1), qkv_cur.nb_dim(2), qkv_cur.nb_dim(3),
                                     2 * n_embd_head * qkv_cur.element_size());
        cb(q_cur, "Qcur", il);
        cb(k_cur, "Kcur", il);
        cb(v_cur, "Vcur", il);

        const FusionTensor la_states_all = st->get_s_l(il);
        FusionTensor state = build_rs(&inp_rs, la_states_all, hp.n_embd_s(), n_seqs);
        FusionTensor kv_old = reshape_4d(state, n_embd_head, n_embd_head, n_head, n_seqs);
        cb(kv_old, "kv_old", il);

        FusionTensor q_decay = exp(scale(q_decay_exp, slope_scale));
        FusionTensor k_decay = exp(scale(k_decay_exp, slope_scale));
        FusionTensor diag_decay = exp(scale(diag_decay_exp, slope_scale));

        FusionTensor q_s = mul(q_cur, q_decay);
        FusionTensor q_s_trans = permute(q_s, 0, 2, 1, 3);
        FusionTensor qkv_none_diag = mul_mat(kv_old, q_s_trans);

        FusionTensor q_trans = permute(q_cur, 0, 2, 1, 3);
        FusionTensor k_trans = permute(k_cur, 0, 2, 1, 3);
        FusionTensor qk = mul_mat(k_trans, q_trans);
        qk = mul(qk, diag_decay);
        FusionTensor v_trans = cont(permute(v_cur, 2, 0, 1, 3));
        FusionTensor qkv_diag = mul_mat(v_trans, qk);
        FusionTensor qkv = add(qkv_none_diag, qkv_diag);
        cb(qkv, "qkv", il);

        FusionTensor slopes_neg = scale(slope_rate, -static_cast<float>(n_seq_tokens));
        FusionTensor block_decay = exp(slopes_neg);
        FusionTensor block_decay_3d = reshape_3d(block_decay, 1, 1, n_head);
        FusionTensor kv_old_s = mul(kv_old, block_decay_3d);
        FusionTensor k_after_decay = mul(k_cur, k_decay);
        FusionTensor k_after_decay_trans = cont(permute(k_after_decay, 2, 0, 1, 3));
        FusionTensor kv_cur = mul_mat(k_after_decay_trans, v_trans);
        FusionTensor kv_new = add(kv_old_s, kv_cur);
        cb(kv_new, "kv_new", il);

        build_forward_expand(cpy(kv_new, view_1d(la_states_all, hp.n_embd_s() * n_seqs,
                                                 static_cast<int64_t>(st->get_head()) * hp.n_embd_s() * la_states_all.element_size())));

        qkv = cont(permute(qkv, 0, 2, 1, 3));
        cb(qkv, "qkv_permuted", il);
        qkv = reshape_4d(qkv, qkv.ne_dim(0) * qkv.ne_dim(1), qkv.ne_dim(2), 1, qkv.ne_dim(3));

        FusionTensor qkv_norm = build_norm(qkv, layer.t("attn_norm_2"), FusionTensor::absent(), FusionNormType::kRms, il);
        cb(qkv_norm, "qkv_norm", il);

        FusionTensor g = mul_mat(layer.t("wg"), cur);
        cb(g, "g", il);
        g = sigmoid(g);
        FusionTensor gated = mul(g, qkv_norm);
        FusionTensor out = mul_mat(layer.t("wo"), gated);
        cb(out, "attn_out", il);
        return reshape_2d(out, out.ne_dim(0), n_tokens);
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t n_embd_head = hp.n_embd_head_k();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;
        const int64_t ssm_size = hp.n_embd_s();

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        FusionTensor slopes = input_tensor("inp_slopes", n_head);
        FusionTensor q_decay_exp = input_tensor("inp_q_decay", 1, n_head, n_seq_tokens, n_seqs);
        FusionTensor k_decay_exp = input_tensor("inp_k_decay", 1, n_head, n_seq_tokens, n_seqs);
        FusionTensor diag_decay_exp = input_tensor("inp_diag_decay", n_seq_tokens, n_seq_tokens, n_head, n_seqs);

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model().layer(il);
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            FusionTensor residual = cur;

            if (is_recr) {
                FusionTensor ssm_state = input_tensor("minimax01_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_layer_attn_linear(cur, slopes, q_decay_exp, k_decay_exp, diag_decay_exp, &st, il);
            } else {
                cur = build_layer_attn(cur, inp_pos, il);
            }

            residual = scale(residual, hp.f_residual_scale);
            cb(residual, "residual_scaled_attn", il);
            FusionTensor ffn_inp = add(cur, residual);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);
            FusionTensor ffn_residual = ffn_cur;

            FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                 layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                 layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                 FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                                 FusionGatingFunc::kSoftmax, il);
            cb(moe_out, "ffn_moe_out", il);

            ffn_residual = scale(ffn_residual, hp.f_residual_scale);
            cb(ffn_residual, "residual_scaled_ffn", il);
            cur = add(moe_out, ffn_residual);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionMinimax01Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("residual_scale", hp.f_residual_scale, true);
    // Lightning state sizing rides the common ssm rules: state per seq =
    // head_dim^2 * n_head.
    hp.ssm_d_state = hp.n_embd_head_k();
    hp.ssm_d_inner = hp.n_embd_head_k() * hp.n_head();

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
        uint32_t full_attn_interval = 8;
        ml.get_u32("full_attention_interval", full_attn_interval, false);
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = ((i + 1) % full_attn_interval) != 0;
        }
    }
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    set_size_label(hp.n_layer() == 80 ? "456B" : "unknown");
}

void FusionMinimax01Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for this MoE arch");
    if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const bool is_recr = i < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(i)] : false;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (!is_recr) {
            create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                               static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                               static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        } else {
            layer.set("attn_norm_2", create_tensor(tn("attn_norm_2", "weight", i), {n_embd_head_k * n_head}, kTensorRequired));
            layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i), {n_embd, 3 * n_embd_head_k * n_head}, kTensorRequired));
            layer.set("wg", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_embd_head_k * n_head}, kTensorRequired));
        }
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMinimax01Model::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionMinimax01ModelGraph>(*this, ubatch, cparams, recurrent_);
}

} // namespace quant
