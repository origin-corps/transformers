// bailingmoe.cpp - MoE decoder arch with plain shared expert (W3).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionBailingMoeModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone; C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionBailingMoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    switch (hp.n_layer()) {
        case 28: set_size_label("16B"); break;
        case 88: set_size_label("290B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionBailingMoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_rot = hp.n_rot();
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    if (n_expert == 0) {
        throw std::runtime_error("n_expert must be > 0 for this MoE arch");
    }
    if (hp.n_expert_used == 0) {
        throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        uint32_t n_ff_exp_u32 = 0;
        if (!hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)) {
            throw std::runtime_error("expert_feed_forward_length metadata required for this MoE arch");
        }
        const int64_t n_ff_exp = static_cast<int64_t>(n_ff_exp_u32);
        const int64_t n_ff_shexp = n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_head * n_rot,
                           static_cast<int64_t>(hp.n_head_kv(static_cast<uint32_t>(i))) * n_rot,
                           static_cast<int64_t>(hp.n_head_kv(static_cast<uint32_t>(i))) * n_rot, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * n_rot, n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
        layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
        layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionBailingMoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                                FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.moe_norm_w = hparams_.expert_weights_norm;
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
