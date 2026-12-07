// ernie45_moe.cpp - mixed dense/MoE decoder arch (W5).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionErnie45MoeModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone, which branches per layer on the tensors the
// loader created (dense blocks before the lead count, interleaved MoE
// blocks after it, plain shared expert on MoE blocks); C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionErnie45MoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("expert_shared_feed_forward_length", hp.n_ff_shexp, false);
    ml.get_u32("interleave_moe_layer_step", hp.n_moe_layer_step, false);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    switch (hp.n_layer()) {
        case 28: set_size_label("21B-A3B"); break;
        case 54: set_size_label("300B-A47B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionErnie45MoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_dim = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;
    const uint32_t moe_step = hp.n_moe_layer_step != 0 ? hp.n_moe_layer_step : 1;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, head_dim * n_head,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_dim * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        const bool moe_layer = static_cast<uint32_t>(i) >= hp.n_layer_dense_lead &&
                               (static_cast<uint32_t>(i) + 1) % moe_step == 0;
        if (moe_layer) {
            if (n_expert == 0) {
                throw std::runtime_error("n_expert must be > 0 for this MoE arch");
            }
            if (hp.n_expert_used == 0) {
                throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");
            }
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : static_cast<int64_t>(hp.n_ff / hp.n_expert_used);
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorNotRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            if (hp.n_ff_shexp > 0) {
                const int64_t n_ff_shexp = hp.n_ff_shexp;
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            }
        } else {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionErnie45MoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                              FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.moe_norm_w = true;
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
