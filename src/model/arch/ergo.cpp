// ergo.cpp - Ergo hybrid decoder with per-expert output norms (W7).
//
// Change notice: ported from pinned upstream src/models/ergo.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionErgoModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; per-head Q/K RMS norms before
// RoPE; sandwich attn/ffn post norms with learned per-element residual
// scales multiplied into both residual branches; sequential
// ReLU-squared dense FFN on lead layers; gate-less sequential MoE with
// per-expert post output norms and sequential shared expert with its
// own post norm on MoE layers; required SWA pattern gating RoPE;
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionErgoModelGraph final : public FusionArchGraphContext {
public:
    FusionErgoModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_expert = hp.n_expert;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("ergo graph: head k/v mismatch");
        }

        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            {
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

                cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                                 FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)));
                cb(cur, "attn_out", il);
            }

            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);

            FusionTensor ffn_inp = add(cur, mul(inpSA, layer.t("attn_resid_scale")));
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     FusionTensor::absent(), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kReluSqr, hp.expert_weights_norm, hp.expert_weights_scale,
                                                     gating, il,
                                                     FusionTensor::absent(), FusionTensor::absent(),
                                                     FusionTensor::absent(), FusionTensor::absent(),
                                                     false, 0.0f, 0.0f,
                                                     layer.t("ffn_post_exp_norm"), hp.f_norm_rms_eps);
                cb(moe_out, "ffn_moe_out", il);

                FusionTensor shexp = build_ffn(ffn_cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                               FusionTensor::absent(), FusionTensor::absent(),
                                               layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                               FusionFfnAct::kReluSqr, il);
                shexp = build_norm(shexp, layer.t("ffn_post_shexp_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(shexp, "ffn_shexp_out", il);
                cur = add(moe_out, shexp);
                cb(cur, "ffn_out", il);
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                FusionTensor::absent(), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kReluSqr, il);
                cb(cur, "ffn_out", il);
            }

            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_post_norm", il);

            cur = add(cur, mul(ffn_inp, layer.t("ffn_resid_scale")));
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

void FusionErgoModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, true);
    ml.get_u32("feed_forward_length_shexp", hp.n_ff_shexp, false);
    uint32_t wire_gating = 0;
    ml.get_u32("expert_gating_func", wire_gating, false);
    if (wire_gating == 0) wire_gating = 2; // upstream: NONE defaults to SIGMOID
    hp.expert_gating_func = wire_gating; // raw wire code; translated at graph build
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, true);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, true);
    if (hp.n_layer_dense_lead > hp.n_layer()) {
        throw std::runtime_error("ergo: leading_dense_block_count exceeds the layer count");
    }
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    load_swa_pattern(ml, hp, 4, false, false);
    hp.rope_pattern = hp.is_swa_impl;
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    set_size_label("unknown");
}

void FusionErgoModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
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
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_resid_scale", create_tensor(tn("attn_resid_scale", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_resid_scale", create_tensor(tn("ffn_resid_scale", "weight", i), {n_embd}, kTensorRequired));

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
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
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_post_exp_norm", create_tensor(tn("ffn_post_exp_norm", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {hp.n_ff_shexp, n_embd}, kTensorRequired));
            layer.set("ffn_post_shexp_norm", create_tensor(tn("ffn_post_shexp_norm", "weight", i), {n_embd}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionErgoModel::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    return std::make_unique<FusionErgoModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
