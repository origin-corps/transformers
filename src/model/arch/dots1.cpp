// dots1.cpp - mixed dense/MoE decoder arch with a plain shared expert (W5).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionDots1Model); loaders over FusionArchLoader; graph recorded via
// the shared backbone, which branches per layer on the tensors the
// loader created (dense lead blocks, then MoE blocks); C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionDots1Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    switch (hp.n_layer()) {
        case 62: set_size_label("142B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionDots1Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_dim = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, head_dim * n_head, head_dim * n_head, head_dim * n_head, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_dim * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {head_dim}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {head_dim}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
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
            const int64_t n_ff_shexp = n_ff_exp * hp.n_expert_shared;
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionDots1Model::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    opt.moe_norm_w = hparams_.expert_weights_norm;
    opt.gating = fusion_gating_from_wire(hparams_.expert_gating_func);
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
