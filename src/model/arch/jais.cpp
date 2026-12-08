// jais.cpp - JAIS dense decoder with ALiBi + learned-pos-free attention,
// layer-norm + biases, parallel FFN (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, jais). Changed:
// Fusion naming (FusionJaisModel); loaders over FusionArchLoader; graph
// recorded via the shared backbone in layer-norm + norm-bias mode;
// ALiBi maximum bias read from attention.max_alibi_bias; attention
// scale 1/head_dim; no rope; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionJaisModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    float max_alibi_bias = 0.0f;
    if (ml.get_f32("attention.max_alibi_bias", max_alibi_bias, false)) {
        hp.f_max_alibi_bias = max_alibi_bias;
    }
    hp.rope_enabled = false;

    // Jais applies 1/head_dim attention scale rather than 1/sqrt(head_dim).
    const int64_t n_embd_head = hp.n_embd_head_k();
    if (n_embd_head > 0) {
        hp.f_attention_scale = 1.0f / static_cast<float>(n_embd_head);
    }

    switch (hp.n_layer()) {
        case 24: set_size_label("1.3B"); break;
        case 40: set_size_label("13B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionJaisModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t n_embd_head = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_norm_b_ = create_tensor(tn("output_norm", "bias"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_norm_b", create_tensor(tn("attn_norm", "bias", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head * n_head,
                           n_embd_head * n_head_kv, n_embd_head * n_head_kv, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm_b", create_tensor(tn("ffn_norm", "bias", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionJaisModel::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.norm_bias = true;
    opt.use_hp_attn_scale = true;
    opt.attn_alibi = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
