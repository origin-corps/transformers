// olmo.cpp - dense OLMo v1 decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, olmo). Changed:
// Fusion naming (FusionOlmoModel); loaders over FusionArchLoader; graph
// recorded via the shared backbone in plain serial mode with
// norm-without-learned-scale; Q/K/V clamping and output-tied embedding
// supported; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionOlmoModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    float clamp_kqv = 0.0f;
    if (ml.get_f32("attention.clamp_kqv", clamp_kqv, false)) {
        hp.f_clamp_kqv = clamp_kqv;
    }
    switch (hp.n_layer()) {
        case 22: set_size_label("1B"); break;
        case 32: set_size_label("7B"); break;
        case 80: set_size_label("70B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionOlmoModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    // OLMo applies norms without learned scales: output_norm_ stays absent.
    // Output tied to embeddings when no output projection is present.
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        create_qkv_tensors(layer, i, n_embd, n_embd, static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionOlmoModel::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
