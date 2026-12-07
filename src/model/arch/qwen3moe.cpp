// qwen3moe.cpp - MoE decoder arch with per-head Q/K norms (W3).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionQwen3MoeModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone; C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionQwen3MoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    switch (hp.n_layer()) {
        case 48: set_size_label("30B-A3B"); break;
        case 94: set_size_label("235B-A22B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionQwen3MoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    if (n_expert == 0) {
        throw std::runtime_error("n_expert must be > 0 for this MoE arch");
    }
    if (hp.n_expert_used == 0) {
        throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));

        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));

        uint32_t n_ff_exp_u32 = 0;
        const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                     ? static_cast<int64_t>(n_ff_exp_u32)
                                     : static_cast<int64_t>(hp.n_ff / hp.n_expert_used);
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionQwen3MoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                              FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    opt.moe_norm_w = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
