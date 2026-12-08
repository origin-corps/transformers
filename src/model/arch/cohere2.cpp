// cohere2.cpp - dense Cohere2 command-r style decoder with sliding
// windows on shared-rope layers + no-rope dense layers (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, cohere2). Changed:
// Fusion naming (FusionCohere2Model); loaders over FusionArchLoader;
// graph recorded via the shared backbone in parallel-FFN mode reading
// the shared attention norm, layer-norm (not RMS), logit multiplier,
// per-layer sliding windows + per-layer rope enables; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionCohere2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;

    // swa_type = standard; per-layer pattern period 4; rope only on SWA layers.
    load_swa_pattern(ml, hp, 4);
    hp.rope_pattern = hp.is_swa_impl;

    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    ml.get_u32("attention.sliding_window", hp.n_swa, true); // required
    ml.get_f32("logit_scale", hp.f_logit_scale, true);
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);

    switch (hp.n_layer()) {
        case 32: set_size_label("8B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionCohere2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_embd_gqa = static_cast<int64_t>(hp.n_embd_gqa(0));
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd, n_embd_gqa, n_embd_gqa, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionCohere2Model::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.parallel_ffn = true;
    opt.parallel_ffn_input = FusionDenseArchOptions::ParallelFfnInput::kFirstAttnNorm;
    opt.logit_scale_is_multiplier = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
