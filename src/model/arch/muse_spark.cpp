// muse_spark.cpp - MuseSpark latent-MoE decoder with residual scales (W7).
//
// Change notice: ported from pinned upstream src/models/muse-spark.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionMuseSparkModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; weightless embedding RMS norm;
// per-head Q/K norms before RoPE; weightless per-head attention output
// RMS norm; sigmoid attention gate; weightless post-attention norm;
// learned per-element residual alpha/beta scales on both branches;
// latent-space MoE (router on full stream, pre-exp norm, broadcast
// post-exp norm, latent up projection); mul-then-normalize post-FFN
// norm; logit scale multiplier + optional final soft-capping; required
// per-layer SWA pattern gating RoPE; C++20.
//
// Scope note: upstream adds the router correction bias to selection
// only; Fusion folds it into the precomputed router logits (weights
// include it), documented divergence as in NemotronH.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionMuseSparkModelGraph final : public FusionArchGraphContext {
public:
    FusionMuseSparkModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                              int64_t moe_latent)
        : FusionArchGraphContext(model, ubatch, cparams), moe_latent_(moe_latent) { build(); }

private:
    int64_t moe_latent_;

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_expert = hp.n_expert;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("muse-spark graph: head k/v mismatch");
        }
        if (moe_latent_ <= 0) throw std::runtime_error("muse-spark graph: moe_latent_size must be > 0");

        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        inpL = rms_norm(inpL, hp.f_norm_rms_eps); // weightless embedding norm
        cb(inpL, "embd_norm", -1);
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model().layer(il);

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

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

                if (hp.has_rope(static_cast<uint32_t>(il))) {
                    q = build_rope(q, inp_pos, il);
                    k = build_rope(k, inp_pos, il);
                }
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);

                FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                                                    FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)));
                cb(attn_core, "attn_out", il);

                const int64_t n_tok_out = attn_core.ne_dim(1);
                attn_core = reshape_3d(attn_core, n_embd_head, n_head, n_tok_out);
                attn_core = rms_norm(attn_core, hp.f_norm_rms_eps);
                attn_core = reshape_2d(attn_core, n_embd_head * n_head, n_tok_out);
                cb(attn_core, "attn_o_norm", il);

                FusionTensor gate = mul_mat(layer.t("wqkv_gate"), attn_inp);
                cb(gate, "attn_gate_proj", il);
                gate = sigmoid(gate);
                cb(gate, "attn_gate_sig", il);
                attn_core = mul(attn_core, gate);
                cb(attn_core, "attn_gated", il);

                cur = mul_mat(layer.t("wo"), attn_core);
                cb(cur, "attn_o_proj", il);
            }

            cur = rms_norm(cur, hp.f_post_norm_eps); // weightless post-attention norm
            cb(cur, "attn_post_norm", il);

            FusionTensor ffn_inp = add(mul(inpSA, layer.t("attn_resid_alpha")), mul(cur, layer.t("attn_resid_beta")));
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            FusionTensor moe_inp = mul_mat(layer.t("ffn_latent_down"), ffn_cur);
            cb(moe_inp, "ffn_latent_down", il);
            moe_inp = build_norm(moe_inp, layer.t("ffn_pre_exp_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(moe_inp, "ffn_pre_exp_norm", il);

            FusionTensor router_logits = mul_mat(layer.t("ffn_gate_inp"), ffn_cur);
            cb(router_logits, "ffn_moe_logits", il);
            if (layer.has("ffn_exp_probs_b")) {
                router_logits = add(router_logits, layer.t("ffn_exp_probs_b"));
            }

            FusionTensor moe_out = build_moe_ffn(moe_inp, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                 layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                 FusionTensor::absent(), n_expert, hp.n_expert_used,
                                                 FusionFfnAct::kSilu, hp.expert_weights_norm, hp.expert_weights_scale,
                                                 gating, il,
                                                 FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                                                 router_logits, false, 0.0f, 0.0f,
                                                 layer.t("ffn_post_exp_norm"), hp.f_post_norm_eps);
            cb(moe_out, "ffn_moe_out", il);

            cur = mul_mat(layer.t("ffn_latent_up"), moe_out);
            cb(cur, "ffn_latent_up", il);

            cur = mul(cur, layer.t("ffn_post_norm"));
            cur = rms_norm(cur, hp.f_post_norm_eps);
            cb(cur, "ffn_post_norm", il);

            cur = add(mul(ffn_inp, layer.t("ffn_resid_alpha")), mul(cur, layer.t("ffn_resid_beta")));
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        if (hp.f_logit_scale != 0.0f) {
            result = scale(result, hp.f_logit_scale);
        }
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

void FusionMuseSparkModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("post_norm_epsilon", hp.f_post_norm_eps, true);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);
    ml.get_f32("logit_scale", hp.f_logit_scale, true);
    ml.get_u32("moe_latent_size", moe_latent_size_, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, true);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, true); // raw wire code
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, true);
    if (moe_latent_size_ == 0) throw std::runtime_error("muse-spark: moe_latent_size must be > 0");

    load_swa_pattern(ml, hp, 4, false, true); // required per-layer array
    hp.rope_pattern = hp.is_swa_impl;
    set_size_label(hp.n_layer() == 62 ? "816B-A42B" : "unknown");
}

void FusionMuseSparkModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_expert = hp.n_expert;
    const int64_t n_embd_moe = moe_latent_size_;

    if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for this MoE arch");
    if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_embd_head_k * n_head}, kTensorRequired));
        layer.set("attn_resid_alpha", create_tensor(tn("attn_resid_alpha", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_resid_beta", create_tensor(tn("attn_resid_beta", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_resid_alpha", create_tensor(tn("ffn_resid_alpha", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_resid_beta", create_tensor(tn("ffn_resid_beta", "weight", i), {n_embd}, kTensorRequired));

        uint32_t n_ff_exp_u32 = 0;
        const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                     ? static_cast<int64_t>(n_ff_exp_u32)
                                     : static_cast<int64_t>(hp.n_ff) / hp.n_expert_used;

        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorRequired));
        layer.set("ffn_latent_down", create_tensor(tn("ffn_latent_down", "weight", i), {n_embd, n_embd_moe}, kTensorRequired));
        layer.set("ffn_latent_up", create_tensor(tn("ffn_latent_up", "weight", i), {n_embd_moe, n_embd}, kTensorRequired));
        layer.set("ffn_pre_exp_norm", create_tensor(tn("ffn_pre_exp_norm", "weight", i), {n_embd_moe}, kTensorRequired));
        layer.set("ffn_post_exp_norm", create_tensor(tn("ffn_post_exp_norm", "weight", i), {n_embd_moe}, kTensorRequired));
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd_moe, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd_moe, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd_moe, n_expert}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMuseSparkModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionMuseSparkModelGraph>(*this, ubatch, cparams, static_cast<int64_t>(moe_latent_size_));
}

} // namespace quant
