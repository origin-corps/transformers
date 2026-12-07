// minicpm.cpp - dense/MoE decoder arch with graph scales (W3).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionMiniCpmModel); loaders over FusionArchLoader; graph is the
// shared Granite-family backbone (see granite.cpp) with MiniCPM scale
// defaults for older files; C++20.

#include <quant/arch_models.h>

#include <cmath>

namespace quant {

void FusionMiniCpmModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    // Defaults for older files; metadata overrides them when present.
    hp.f_embedding_scale = 12.0f;
    hp.f_residual_scale = hp.n_layer() != 0 ? 1.4f / std::sqrt(static_cast<float>(hp.n_layer())) : 0.0f;
    hp.f_logit_scale = hp.n_embd != 0 ? 256.0f / static_cast<float>(hp.n_embd) : 1.0f;

    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("embedding_scale", hp.f_embedding_scale, false);
    ml.get_f32("residual_scale", hp.f_residual_scale, false);
    ml.get_f32("logit_scale", hp.f_logit_scale, false);
    hp.rope_enabled = true;

    switch (hp.n_layer()) {
        case 52: set_size_label("1B"); break;
        case 40: set_size_label("2B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionMiniCpmModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_rot = hp.n_rot();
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
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (hp.rope_scaling_type_train == FusionArchHyperparams::kRopeScalingLongrope) {
            layer.set("rope_long", create_tensor(tn("rope_factors_long", "weight", i), {n_rot / 2},
                                                 kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
            layer.set("rope_short", create_tensor(tn("rope_factors_short", "weight", i), {n_rot / 2},
                                                  kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        } else {
            layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {n_rot / 2},
                                                  kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        }

        if (n_expert == 0) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorNotRequired));
            layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
            layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
        } else {
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorNotRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorRequired));
            if (hp.n_ff_shexp > 0) {
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, static_cast<int64_t>(hp.n_ff_shexp)}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, static_cast<int64_t>(hp.n_ff_shexp)}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {static_cast<int64_t>(hp.n_ff_shexp), n_embd}, kTensorRequired));
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMiniCpmModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.use_hp_attn_scale = true;
    opt.moe_norm_w = true;
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
