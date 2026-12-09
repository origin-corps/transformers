// grok.cpp - Grok-1 MoE decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, grok). Changed:
// Fusion naming (FusionGrokModel); loaders over FusionArchLoader;
// graph recorded via the shared backbone: attention-output norm,
// GELU routed experts plus optional dense FFN blended at sqrt(2)/2
// (dense tensors map to the plain shared-expert roles), post-FFN
// norm, embedding/logit scales and attention logit soft-capping with
// the output-scale pre-factor; router logit soft-capping is stored
// only in the pinned loader (never applied in its graph) and is not
// recorded here; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {

void FusionGrokModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    // Defaults for old GGUFs (pinned loader values).
    hp.f_logit_scale = 0.5773502691896257f;
    hp.f_embedding_scale = 78.38367176906169f;
    hp.f_attn_out_scale = 0.08838834764831845f;
    hp.f_attn_logit_softcapping = 30.0f;

    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("logit_scale", hp.f_logit_scale, false);
    ml.get_f32("embedding_scale", hp.f_embedding_scale, false);
    ml.get_f32("attention.output_scale", hp.f_attn_out_scale, false);
    ml.get_f32("attn_logit_softcapping", hp.f_attn_logit_softcapping, false);
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);
    // The attention logit scale is the output-scale pre-factor.
    hp.f_attention_scale = hp.f_attn_out_scale;

    switch (hp.n_layer()) {
        case 64: set_size_label("314B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionGrokModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) {
        throw std::runtime_error("grok: model cannot have zero experts");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd, static_cast<int64_t>(hp.n_embd_k_gqa(il)),
                           static_cast<int64_t>(hp.n_embd_v_gqa(il)), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_output_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        // Optional dense FFN branch, recorded as the plain shared expert.
        layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorNotRequired));
        layer.set("ffn_up_shexp", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorNotRequired));
        layer.set("ffn_down_shexp", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorNotRequired));

        uint32_t n_ff_exp_u32 = 0;
        const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u32) ? static_cast<int64_t>(n_ff_exp_u32) : n_ff;
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                kTensorRequired));
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                 {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                 {n_ff_exp, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                               {n_embd, n_ff_exp, n_expert}, kTensorRequired));

        FusionTensor post_norm = create_tensor(tn("layer_output_norm", "weight", i), {n_embd},
                                               kTensorNotRequired);
        if (!post_norm.present) {
            post_norm = create_tensor(tn("post_ffw_norm", "weight", i), {n_embd}, kTensorRequired);
        }
        layer.set("ffn_post_norm", post_norm);
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGrokModel::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.post_attn_norm = true;
    opt.post_ffn_norm = true;
    opt.ffn_act = FusionFfnAct::kGelu;
    opt.moe_act = FusionFfnAct::kGelu;
    opt.gating = FusionGatingFunc::kSoftmax;
    opt.moe_norm_w = true;
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    opt.moe_shared_sum_scale = std::sqrt(2.0f) / 2.0f;
    opt.use_hp_attn_scale = true;
    opt.logit_scale_is_multiplier = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
