// qwen35.cpp - Qwen3.5 gated-delta hybrid dense decoder (W6).
//
// Change notice: ported from pinned upstream src/models/qwen35.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared builder
// src/models/delta-net-base.cpp). Changed: Fusion naming
// (FusionQwen35moeModel); loaders over FusionArchLoader; graph
// recorded on FusionDeltaNetBase; per-layer gated-delta vs full
// attention pattern from attention.recurrent_layers, falling back to
// full_attention_interval (default 4); fused beta/alpha projection
// split per upstream; q/k repeat-interleaved to value head count when
// they differ; L2-normalized q/k with rms epsilon; full-attention Q
// packs a sigmoid output gate; MoE FFN with sigmoid-gated shared
// expert; named conv/SSM recurrent states
// (qwen35moe_conv_N / qwen35moe_ssm_N); C++20.
//
// Scope note: fused wqkv/wqkv_gate tensors are required (legacy ssm_in
// path not recorded); fused ffn_gate_up_exps files are not accepted.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionQwen35moeModelGraph final : public FusionDeltaNetBase {
public:
    FusionQwen35moeModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                              const std::vector<bool>& recurrent)
        : FusionDeltaNetBase(model, ubatch, cparams), recurrent_(recurrent) { build(); }

private:
    const std::vector<bool>& recurrent_;

    FusionTensor build_layer_attn(FusionTensor cur, FusionTensor inp_pos, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_tokens = cur.ne_dim(1);

        // Manual Q/K/V: Q packs [Q | gate] at double head width, which
        // build_qkv (uniform head dim) cannot express.
        FusionTensor q_full = reshape_3d(mul_mat(layer.t("wq"), cur), n_embd_head * 2, n_head, n_tokens);
        FusionTensor k_raw = mul_mat(layer.t("wk"), cur);
        FusionTensor v_raw = mul_mat(layer.t("wv"), cur);
        const int64_t q_row = q_full.row_size();
        FusionTensor q = view_3d(q_full, n_embd_head, n_head, n_tokens,
                                 2 * n_embd_head * q_full.element_size(),
                                 2 * n_embd_head * n_head * q_full.element_size(), 0);
        FusionTensor gate = view_3d(q_full, n_embd_head, n_head, n_tokens,
                                    2 * n_embd_head * q_full.element_size(),
                                    2 * n_embd_head * n_head * q_full.element_size(),
                                    n_embd_head * q_full.element_size());
        (void) q_row;
        gate = reshape_2d(cont(gate), n_embd_head * n_head, n_tokens);

        q = cont(q);
        q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        FusionTensor k = reshape_3d(k_raw, n_embd_head, n_head_kv, n_tokens);
        k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        FusionTensor v = reshape_3d(v_raw, n_embd_head, n_head_kv, n_tokens);

        q = build_rope(q, inp_pos, il);
        k = build_rope(k, inp_pos, il);
        cb(q, "Qcur", il);
        cb(k, "Kcur", il);
        cb(v, "Vcur", il);

        const float kq_scale = hp.f_attention_scale == 0.0f
                                   ? 1.0f / std::sqrt(static_cast<float>(n_embd_head))
                                   : hp.f_attention_scale;
        FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il, true);
        cb(attn_core, "attn_pregate", il);
        attn_core = mul(attn_core, sigmoid(gate));
        cb(attn_core, "attn_gated", il);
        return mul_mat(layer.t("wo"), attn_core);
    }

    FusionTensor build_layer_attn_linear(FusionGraphInputRs* inp, FusionTensor cur,
                                         FusionRecurrentState* st, int il) {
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
        const int64_t conv_channels = d_inner + 2 * static_cast<int64_t>(hp.ssm_n_group) * hp.ssm_d_state;

        FusionTensor qkv_mixed;
        FusionTensor z;
        if (layer.has("wqkv_z")) {
            FusionTensor qkvz = mul_mat(layer.t("wqkv_z"), cur);
            cb(qkvz, "linear_attn_qkvz", il);
            const int64_t n_z = hp.ssm_d_state * static_cast<int64_t>(hp.ssm_dt_rank);
            const int64_t n_qkv = qkvz.ne_dim(0) - n_z;
            qkv_mixed = view_3d(qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz.nb_dim(1),
                                qkvz.nb_dim(1) * n_seq_tokens, 0);
            z = view_2d(qkvz, n_z, n_seq_tokens * n_seqs, qkvz.nb_dim(1),
                        arch_row_size(qkvz.type, n_qkv));
        } else {
            qkv_mixed = mul_mat(layer.t("wqkv"), cur);
            qkv_mixed = reshape_3d(qkv_mixed, qkv_mixed.ne_dim(0), n_seq_tokens, n_seqs);
            z = mul_mat(layer.t("wqkv_gate"), cur);
        }
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);
        cb(z, "z", il);

        const int64_t ba_new_dim = 2 * num_v_heads / num_k_heads;
        FusionTensor beta;
        FusionTensor alpha;
        if (layer.has("ssm_beta_alpha_cat")) {
            FusionTensor mixed_ba = mul_mat(layer.t("ssm_beta_alpha_cat"), cur);
            cb(mixed_ba, "beta_alpha", il);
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

        const int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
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
        (void) qkv_dim;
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
        FusionTensor gated = mul(normed, silu(z_2d));
        FusionTensor final_output = reshape_2d(gated, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
        cb(final_output, "final_output", il);

        FusionTensor ssm_res = mul_mat(layer.t("ssm_out"), final_output);
        return ssm_res;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t conv_len = hp.ssm_d_conv > 0 ? static_cast<int64_t>(hp.ssm_d_conv) - 1 : 0;
        const int64_t conv_channels = static_cast<int64_t>(hp.ssm_d_inner) +
                                      2 * static_cast<int64_t>(hp.ssm_n_group) * hp.ssm_d_state;
        const int64_t conv_size = conv_len * conv_channels;
        const int64_t ssm_size = hp.n_embd_s();

        if (static_cast<int64_t>(hp.n_embd_head_k()) != static_cast<int64_t>(hp.n_embd_head_v())) {
            throw std::runtime_error("qwen35 graph: head k/v mismatch");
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
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model().layer(il);
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            if (is_recr) {
                FusionTensor conv_state = input_tensor("qwen35moe_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("qwen35moe_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_layer_attn_linear(&inp, cur, &st, il);
            } else {
                cur = build_layer_attn(cur, inp_pos, il);
            }

            cur = add(cur, inpSA);
            cb(cur, "attn_residual", il);

            FusionTensor ffn_residual = cur;
            FusionTensor ffn_cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "attn_post_norm", il);

            FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                  layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                  FusionTensor::absent(), hp.n_expert, hp.n_expert_used,
                                                  FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                                  FusionGatingFunc::kSoftmax, il);
            cb(moe_out, "ffn_moe_out", il);
            if (layer.has("ffn_gate_shexp")) {
                FusionTensor shexp = build_ffn(ffn_cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                FusionFfnAct::kSilu, il);
                cb(shexp, "ffn_shexp", il);
                FusionTensor shared_gate = sigmoid(mul_mat(layer.t("ffn_gate_inp_shexp"), ffn_cur));
                cb(shared_gate, "shared_expert_gate_sigmoid", il);
                shexp = mul(shexp, shared_gate);
                cur = add(moe_out, shexp);
                cb(cur, "ffn_out", il);
            } else {
                cur = moe_out;
            }

            cur = add(cur, ffn_residual);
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

void FusionQwen35moeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    if (hp.n_embd_head_k() != hp.n_embd_head_v()) {
        throw std::runtime_error("Qwen3.5 requires equal key and value head sizes");
    }
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("feed_forward_length_shexp", hp.n_ff_shexp, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    hp.rope_mode = 40; // IMROPE (pinned rope-type table for QWEN35)
    if (hp.rope_mrope_sections[0] == 0 && hp.rope_mrope_sections[1] == 0) {
        hp.rope_mrope_sections = {1, 1, 1, 1};
    }

    uint32_t n_nextn = 0;
    if (ml.get_u32("nextn_predict_layers", n_nextn, false) && n_nextn > 0) {
        if (n_nextn >= hp.n_layer_all) {
            throw std::runtime_error("qwen35: nextn_predict_layers must be < block_count");
        }
        hp.n_layer_all -= n_nextn;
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
        uint32_t full_attn_interval = 4;
        ml.get_u32("full_attention_interval", full_attn_interval, false);
        if (full_attn_interval == 0) {
            throw std::runtime_error("Qwen3.5 requires a positive full attention interval");
        }
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = ((i + 1) % full_attn_interval) != 0;
        }
    }

    switch (hp.n_layer()) {
        case 40: set_size_label("35B-A3B"); break;
        case 48: set_size_label("122B-A10B"); break;
        case 60: set_size_label("397B-A17B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionQwen35moeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;
    if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for Qwen3.5-MoE");
    if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for Qwen3.5-MoE");

    const int64_t head_k_dim = hp.ssm_d_state;
    const int64_t head_v_dim = hp.ssm_d_state;
    const int64_t n_k_heads = hp.ssm_n_group;
    const int64_t n_v_heads = hp.ssm_dt_rank;
    const int64_t key_dim = head_k_dim * n_k_heads;
    const int64_t value_dim = head_v_dim * n_v_heads;
    const int64_t conv_dim = key_dim * 2 + value_dim;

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
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        if (!is_recr) {
            create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head * 2,
                               static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                               static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
            layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
            layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        } else {
            layer.set("wqkv_z", create_tensor(tn("attn_qkv_gate", "weight", i),
                                              {n_embd, conv_dim + value_dim}, kTensorNotRequired));
            if (!layer.has("wqkv_z")) {
                layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i), {n_embd, conv_dim}, kTensorRequired));
                layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, value_dim},
                                                     kTensorRequired));
            }
            layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i), {hp.ssm_d_conv, conv_dim}, kTensorRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {hp.ssm_dt_rank}, kTensorRequired));
            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {hp.ssm_dt_rank}, kTensorRequired));
            layer.set("ssm_beta_alpha_cat", create_tensor(tn("ssm_beta_alpha_cat", "weight", i),
                                                          {n_embd, 2 * n_v_heads}, kTensorNotRequired));
            if (!layer.has("ssm_beta_alpha_cat")) {
                layer.set("ssm_beta", create_tensor(tn("ssm_beta", "weight", i), {n_embd, n_v_heads}, kTensorRequired));
                layer.set("ssm_alpha", create_tensor(tn("ssm_alpha", "weight", i), {n_embd, n_v_heads}, kTensorRequired));
            }
            layer.set("ssm_norm", create_tensor(tn("ssm_norm", "weight", i), {head_v_dim}, kTensorRequired));
            layer.set("ssm_out", create_tensor(tn("ssm_out", "weight", i), {value_dim, n_embd}, kTensorRequired));
        }

        uint32_t n_ff_exp_u = 0;
        const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u) ? static_cast<int64_t>(n_ff_exp_u)
                                                             : n_ff / hp.n_expert_used;
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                kTensorRequired));
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                 {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                               {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                 {n_ff_exp, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_gate_inp_shexp", create_tensor(tn("ffn_gate_inp_shexp", "weight", i), {n_embd},
                                                      kTensorRequired));
        layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, hp.n_ff_shexp},
                                                  kTensorRequired));
        layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, hp.n_ff_shexp},
                                                kTensorRequired));
        layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {hp.n_ff_shexp, n_embd},
                                                  kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionQwen35moeModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionQwen35moeModelGraph>(*this, ubatch, cparams, recurrent_);
}

} // namespace quant
