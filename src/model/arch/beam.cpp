// beam.cpp - Beam decoder with learned residual scaling (W7).
//
// Change notice: ported from pinned upstream src/models/beam.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionBeamModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; required per-layer SWA
// pattern with at least one SWA layer; NoPE (full-attention) layers
// scale Q by the recorded inp_attn_scale input tensor instead of RoPE;
// per-head biased sigmoid attention gate before output projection;
// sandwich attn/ffn post norms; depth-scaled residual adds
// (h/sqrt(i), r*sqrt((i-1)/i) with i = 2*(il+1), then i+1 for FFN);
// final logit soft-capping when present; dense lead then MoE;
// C++20.
//
// Scope note: inp_attn_scale is recorded as a named runtime input
// tensor [1,1,n_tokens] (upstream computes it from positions and
// temperature parameters); executor broadcast-mul semantics for the
// Q multiply are not numerically verified in this slice.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionBeamModelGraph final : public FusionArchGraphContext {
public:
    FusionBeamModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    FusionTensor beam_residual_add(FusionTensor h, FusionTensor r, int64_t i) const {
        const float h_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(i)));
        const float r_scale = static_cast<float>(std::sqrt(static_cast<double>(i - 1) / static_cast<double>(i)));
        return add(scale(h, h_scale), scale(r, r_scale));
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_expert = hp.n_expert;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("beam graph: head k/v mismatch");
        }

        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        bool has_nope = false;
        for (int il = 0; il < n_layer; ++il) {
            has_nope = has_nope || !hp.is_swa(static_cast<uint32_t>(il));
        }
        FusionTensor inp_attn_scale = has_nope ? input_tensor("inp_attn_scale", 1, 1, ubatch_.n_tokens)
                                               : FusionTensor::absent();

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            const bool is_swa = hp.is_swa(static_cast<uint32_t>(il));
            FusionTensor inpSA = inpL;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            const int64_t n_tokens = cur.ne_dim(1);

            {
                FusionTensor attn_inp = cur;
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(q, "Qcur_normed", il);
                cb(k, "Kcur_normed", il);

                if (is_swa) {
                    q = build_rope(q, inp_pos, il);
                    k = build_rope(k, inp_pos, il);
                    cb(q, "Qcur_rope", il);
                    cb(k, "Kcur_rope", il);
                } else {
                    q = mul(q, inp_attn_scale);
                    cb(q, "Qcur_scaled", il);
                }

                FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                                                    FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)));
                cb(attn_core, "attn_out", il);

                FusionTensor gate = mul_mat(layer.t("wqkv_gate"), attn_inp);
                cb(gate, "attn_gate_proj", il);
                gate = reshape_3d(gate, n_embd_head, n_head, n_tokens);
                FusionTensor gate_b = reshape_3d(layer.t("wqkv_gate_b"), 1, n_head, 1);
                gate = sigmoid(add(gate, gate_b));
                gate = reshape_2d(gate, n_embd_head * n_head, n_tokens);
                cb(gate, "attn_gate_sig", il);

                attn_core = mul(attn_core, gate);
                cb(attn_core, "attn_gated", il);
                cur = mul_mat(layer.t("wo"), attn_core);
                cb(cur, "attn_o_proj", il);
            }

            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);

            const int64_t i_attn = 2 * (il + 1);
            FusionTensor ffn_inp = beam_residual_add(cur, inpSA, i_attn);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                cur = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                    layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                    layer.t("ffn_exp_probs_b"), n_expert, hp.n_expert_used,
                                    FusionFfnAct::kSilu, hp.expert_weights_norm, hp.expert_weights_scale,
                                    gating, il);
                cb(cur, "ffn_moe_out", il);
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }

            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_post_norm", il);

            cur = beam_residual_add(cur, ffn_inp, i_attn + 1);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        if (hp.f_final_logit_softcapping != 0.0f) {
            result = scale(result, 1.0f / hp.f_final_logit_softcapping);
            result = tanh(result);
            result = scale(result, hp.f_final_logit_softcapping);
        }
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionBeamModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, true);
    uint32_t wire_gating = 0;
    ml.get_u32("expert_gating_func", wire_gating, false);
    if (wire_gating == 0) wire_gating = 2; // upstream: NONE defaults to SIGMOID
    hp.expert_gating_func = wire_gating; // raw wire code; translated at graph build
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, true);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, true);
    hp.f_final_logit_softcapping = 0.0f; // absent key = no softcap (upstream default 30 in common loader)
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);
    if (hp.n_layer_dense_lead > hp.n_layer()) {
        throw std::runtime_error("beam: leading_dense_block_count exceeds the layer count");
    }

    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    load_swa_pattern(ml, hp, 4, false, true); // required per-layer array
    if (hp.n_swa == 0) {
        throw std::runtime_error("beam: requires a positive sliding window");
    }
    bool any_swa = false;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) any_swa = any_swa || hp.is_swa(il);
    if (!any_swa) {
        throw std::runtime_error("beam: sliding window pattern has no sliding window layer");
    }
    hp.rope_pattern = hp.is_swa_impl;
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    set_size_label("unknown");
}

void FusionBeamModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_embd_head_k * n_head}, kTensorRequired));
        layer.set("wqkv_gate_b", create_tensor(tn("attn_gate", "bias", i), {n_head}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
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
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionBeamModel::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    return std::make_unique<FusionBeamModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
