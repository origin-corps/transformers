// kimi_linear.cpp - Kimi-Linear KDA + MLA hybrid decoder (W7).
//
// Change notice: ported from pinned upstream src/models/kimi-linear.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared builder
// src/models/delta-net-base.cpp). Changed: Fusion naming
// (FusionKimiLinearModel); loaders over FusionArchLoader; graph
// recorded on FusionDeltaNetBase; KDA layers probed from the manifest
// (ssm_f_a presence; common loader has no per-layer head arrays) with
// per-branch causal conv1d, two-stage f/g projections, sigmoid output
// gating; MLA layers in decompressed form WITHOUT RoPE (upstream
// rotary_emb=None) with split wk_b/wv_b tensors; dense lead then MoE
// (softmax, norm-w, routed scaling) plus plain shared expert; named
// conv/SSM recurrent states (kimilinear_conv_N/kimilinear_ssm_N);
// C++20.
//
// Scope note: fused attn_qkv KDA projection is supported via
// create_qkv_tensors when present; legacy combined attn_kv_b MLA
// files are not accepted (split wk_b/wv_b required).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionKimiLinearModelGraph final : public FusionDeltaNetBase {
public:
    FusionKimiLinearModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                                const std::vector<bool>& recurrent, int64_t head_k_mla, int64_t /*head_v_mla*/)
        : FusionDeltaNetBase(model, ubatch, cparams), recurrent_(recurrent), head_k_(head_k_mla) { build(); }

private:
    const std::vector<bool>& recurrent_;
    int64_t head_k_;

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
        (void) inp_pos; // Kimi MLA applies no RoPE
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
        return build_attn(layer.t("wo"), FusionTensor::absent(), q_states, k_states, v, kq_scale, il, true);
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

        FusionTensor q_in, k_in, v_in;
        if (layer.has("wqkv")) {
            FusionTensor qkv = mul_mat(layer.t("wqkv"), cur);
            const int64_t n_tokens = cur.ne_dim(1);
            q_in = cont(view_2d(qkv, d_inner, n_tokens, qkv.nb_dim(1), 0));
            k_in = cont(view_2d(qkv, d_inner, n_tokens, qkv.nb_dim(1), d_inner * qkv.element_size()));
            v_in = cont(view_2d(qkv, d_inner, n_tokens, qkv.nb_dim(1), 2 * d_inner * qkv.element_size()));
        } else {
            q_in = mul_mat(layer.t("wq"), cur);
            k_in = mul_mat(layer.t("wk"), cur);
            v_in = mul_mat(layer.t("wv"), cur);
        }

        FusionTensor q = build_kda_conv1d(inp, conv_states_all, conv_state_all, 0, q_in, layer.t("ssm_q_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        FusionTensor k = build_kda_conv1d(inp, conv_states_all, conv_state_all, 1, k_in, layer.t("ssm_k_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        FusionTensor v = build_kda_conv1d(inp, conv_states_all, conv_state_all, 2, v_in, layer.t("ssm_v_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);

        FusionTensor f_a = mul_mat(layer.t("ssm_f_a"), cur);
        FusionTensor gate = mul_mat(layer.t("ssm_f_b"), f_a);
        gate = add(gate, layer.t("ssm_dt_b"));
        gate = softplus(gate);
        gate = reshape_3d(gate, head_dim, n_head, cur.ne_dim(1));
        FusionTensor a_vec = reshape_3d(layer.t("ssm_a"), 1, n_head, 1);
        gate = mul(gate, a_vec);
        gate = reshape_4d(gate, head_dim, n_head, n_seq_tokens, n_seqs);
        cb(gate, "kda_gate", il);

        FusionTensor beta = mul_mat(layer.t("ssm_beta"), cur);
        beta = sigmoid(reshape_4d(beta, 1, n_head, n_seq_tokens, n_seqs));

        q = cont(l2_norm(q, hp.f_norm_rms_eps));
        k = cont(l2_norm(k, hp.f_norm_rms_eps));

        const FusionTensor ssm_states_all = st->get_s_l(il);
        FusionTensor state = build_rs(inp, ssm_states_all, hp.n_embd_s(), n_seqs);
        state = reshape_4d(state, head_dim, head_dim, n_head, n_seqs);

        FusionTensor out = build_recurrent_attn(inp, ssm_states_all, q, k, v, gate, beta, state, il);

        FusionTensor cur_2d = reshape_2d(cur, cur.ne_dim(0), n_seq_tokens * n_seqs);
        FusionTensor g_a = mul_mat(layer.t("ssm_g_a"), cur_2d);
        FusionTensor g2 = mul_mat(layer.t("ssm_g_b"), g_a);
        g2 = reshape_3d(g2, head_dim, n_head, n_seq_tokens * n_seqs);

        out = reshape_3d(out, head_dim, n_head, n_seq_tokens * n_seqs);
        out = build_norm(out, layer.t("ssm_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        out = mul(out, sigmoid(g2));
        out = reshape_2d(cont(out), d_inner, cur.ne_dim(1));
        return mul_mat(layer.t("wo"), out);
    }

    FusionTensor build_ffn_clamped(FusionTensor x, const FusionArchLayer& layer, float limit, int il) {
        if (!(limit > 1e-6f)) {
            return build_ffn(x, layer.t("ffn_up_shexp"), FusionTensor::absent(), layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                             layer.t("ffn_down_shexp"), FusionTensor::absent(), FusionFfnAct::kSilu, il);
        }
        FusionTensor g = clamp(mul_mat(layer.t("ffn_gate_shexp"), x), -std::numeric_limits<float>::infinity(), limit);
        FusionTensor u = clamp(mul_mat(layer.t("ffn_up_shexp"), x), -limit, limit);
        return mul_mat(layer.t("ffn_down_shexp"), mul(silu(g), u));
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
                FusionTensor conv_state = input_tensor("kimilinear_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("kimilinear_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_layer_attn_linear(&inp, cur, &st, il);
            } else {
                cur = build_layer_attn_mla(cur, inp_pos, il);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                                     fusion_gating_from_wire(hp.expert_gating_func), il);
                cb(moe_out, "ffn_moe_out", il);
                FusionTensor shexp = build_ffn_clamped(ffn_cur, layer, 0.0f, il);
                cb(shexp, "ffn_shexp", il);
                cur = add(moe_out, shexp);
                cb(cur, "ffn_out", il);
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }

            cur = add(cur, ffn_inp);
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

    float shexp_clamp_limit(int il) const {
        // Shared-expert clamp limits live in the same per-layer array
        // family upstream (swiglu_clamp_shexp); the common loader keeps
        // a single array, consulted via swiglu_clamp_at when present.
        const auto& hp = model().hparams();
        return swiglu_clamp_shexp_at(hp, static_cast<uint32_t>(il));
    }

    static float swiglu_clamp_shexp_at(const FusionArchHyperparams& hp, uint32_t il) {
        return hp.swiglu_clamp_at(il);
    }
};

} // namespace

void FusionKimiLinearModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.key_length_mla", head_k_mla_, false);
    ml.get_u32("attention.value_length_mla", head_v_mla_, false);
    if (head_k_mla_ == 0) head_k_mla_ = hp.n_embd_head_k();
    if (head_v_mla_ == 0) head_v_mla_ = hp.n_embd_head_v();
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, false);
    ml.get_u32("ssm.conv_kernel", hp.ssm_d_conv, true);
    ml.get_u32("kda.head_dim", hp.n_embd_head_kda, true);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, true); // raw wire code
    set_size_label(hp.n_layer() == 27 ? "48B-A3B" : "unknown");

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
}

void FusionKimiLinearModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    const int64_t head_dim = hp.n_embd_head_kda;
    const int64_t d_inner = head_dim * n_head;
    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t kv_lora = hp.n_lora_kv;
    const int64_t q_lora = hp.n_lora_q;
    const int64_t rope_dim = hp.n_rot();
    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hp.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hp.n_embd_head_v();
    const int64_t nope_dim = head_k - rope_dim;

    if (head_dim <= 0 || d_conv <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1) {
        throw std::runtime_error("bailingmoe3: bad KDA/MLA dims");
    }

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

        if (is_recr) {
            layer.set("ssm_q_conv", create_tensor(tn("ssm_conv1d_q", "weight", i), {d_conv, 1, d_inner, 1}, kTensorRequired));
            layer.set("ssm_k_conv", create_tensor(tn("ssm_conv1d_k", "weight", i), {d_conv, 1, d_inner, 1}, kTensorRequired));
            layer.set("ssm_v_conv", create_tensor(tn("ssm_conv1d_v", "weight", i), {d_conv, 1, d_inner, 1}, kTensorRequired));
            create_qkv_tensors(layer, i, n_embd, d_inner, d_inner, d_inner, kTensorRequired);
            layer.set("ssm_f_a", create_tensor(tn("ssm_f_a", "weight", i), {n_embd, head_dim}, kTensorRequired));
            layer.set("ssm_f_b", create_tensor(tn("ssm_f_b", "weight", i), {head_dim, d_inner}, kTensorRequired));
            layer.set("ssm_beta", create_tensor(tn("ssm_beta", "weight", i), {n_embd, n_head}, kTensorRequired));
            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {1, n_head}, kTensorRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {d_inner}, kTensorRequired));
            layer.set("ssm_g_a", create_tensor(tn("ssm_g_a", "weight", i), {n_embd, head_dim}, kTensorRequired));
            layer.set("ssm_g_b", create_tensor(tn("ssm_g_b", "weight", i), {head_dim, d_inner}, kTensorRequired));
            layer.set("ssm_norm", create_tensor(tn("ssm_norm", "weight", i), {head_dim}, kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {d_inner, n_embd}, kTensorRequired));
        } else {
            if (q_lora > 0) {
                layer.set("wq_a", create_tensor(tn("attn_q_a", "weight", i), {n_embd, q_lora}, kTensorRequired));
                layer.set("attn_q_a_norm", create_tensor(tn("attn_q_a_norm", "weight", i), {q_lora}, kTensorRequired));
                layer.set("wq_b", create_tensor(tn("attn_q_b", "weight", i), {q_lora, n_head * head_k}, kTensorRequired));
            } else {
                layer.set("wq", create_tensor(tn("attn_q", "weight", i), {n_embd, n_head * head_k}, kTensorRequired));
            }
            layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i), {n_embd, kv_lora + rope_dim}, kTensorRequired));
            layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));
            layer.set("wk_b", create_tensor(tn("attn_k_b", "weight", i), {nope_dim, kv_lora, n_head}, kTensorRequired));
            layer.set("wv_b", create_tensor(tn("attn_v_b", "weight", i), {kv_lora, head_v, n_head}, kTensorRequired));
            layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_head}, kTensorNotRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * head_v, n_embd}, kTensorRequired));
        }

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for this MoE arch");
            if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");

            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff / hp.n_expert_used;

            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {hp.n_ff_shexp, n_embd}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionKimiLinearModel::build_arch_graph(FusionUbatch ubatch,
                                                                                 FusionArchCparams cparams) const {
    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hparams_.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hparams_.n_embd_head_v();
    return std::make_unique<FusionKimiLinearModelGraph>(*this, ubatch, cparams, recurrent_, head_k, head_v);
}

} // namespace quant
