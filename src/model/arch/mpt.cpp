// mpt.cpp - MPT dense decoder with learned positions, ALiBi, clamped
// Q/K/V, optional full-width Q/K norms, sequential-GELU FFN with
// optional activation scales (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, mpt). Changed:
// Fusion naming (FusionMptModel); loaders over FusionArchLoader;
// graph recorded via the shared backbone in layer-norm + norm-bias +
// sequential-GELU mode with fused QKV and optional full-width norms;
// C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionMptModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    float clamp_kqv = 0.0f;
    if (ml.get_f32("attention.clamp_kqv", clamp_kqv, false)) {
        hp.f_clamp_kqv = clamp_kqv;
    }
    float max_alibi_bias = 0.0f;
    if (ml.get_f32("attention.max_alibi_bias", max_alibi_bias, false)) {
        hp.f_max_alibi_bias = max_alibi_bias;
    }
    // MPT positions come from learned rows + ALiBi; no rope.
    hp.rope_enabled = false;

    switch (hp.n_layer()) {
        case 32: set_size_label("7B"); break;
        case 48: set_size_label("30B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionMptModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_embd_gqa = static_cast<int64_t>(hp.n_embd_gqa(0));
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    pos_embd_ = create_tensor(tn("position_embd", "weight"), {n_embd, static_cast<int64_t>(hp.n_ctx_train)},
                              kTensorNotRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_norm_b_ = create_tensor(tn("output_norm", "bias"), {n_embd}, kTensorNotRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_norm_b", create_tensor(tn("attn_norm", "bias", i), {n_embd}, kTensorNotRequired));
        // Fused QKV (the full-norm helper splits it before the reshape).
        layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i), {n_embd, n_embd + 2 * n_embd_gqa},
                                        kTensorRequired));
        layer.set("wqkv_b", create_tensor(tn("attn_qkv", "bias", i), {n_embd + 2 * n_embd_gqa},
                                          kTensorNotRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        // Optional full-width Q/K layernorms (recorded only when present).
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_q_norm_b", create_tensor(tn("attn_q_norm", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_k_norm_b", create_tensor(tn("attn_k_norm", "bias", i), {n_embd}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm_b", create_tensor(tn("ffn_norm", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("ffn_act", create_tensor(tn("ffn_act", "scales", i), {n_ff}, kTensorNotRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMptModel::build_arch_graph(FusionUbatch ubatch,
                                                                         FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.norm_bias = true;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kFullBeforeReshape;
    opt.qk_norm_only_if_present = true;
    opt.seq_ffn = true;
    opt.ffn_act = FusionFfnAct::kGelu;
    opt.ffn_act_scales = true;
    opt.learned_pos_embd = true;
    opt.attn_alibi = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
