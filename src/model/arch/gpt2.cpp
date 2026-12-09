// gpt2.cpp - learned-position sequential-GELU layer-norm decoder arch (W5).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionGpt2Model); loaders over FusionArchLoader; graph recorded via
// the shared backbone with learned position rows added to the embedding
// and no RoPE; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionGpt2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    // Optional token-embedding scale (BioGPT scaled word embedding);
    // absent leaves the shared backbone unscaled, as before.
    ml.get_f32("embedding_scale", hp.f_embedding_scale, false);
    hp.rope_enabled = false;
    switch (hp.n_layer()) {
        case 12: set_size_label("small"); break;
        case 24: set_size_label("medium"); break;
        case 36: set_size_label("large"); break;
        case 48: set_size_label("xl"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionGpt2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_gqa = hp.n_embd_gqa();

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    pos_embd_ = create_tensor(tn("position_embd", "weight"), {n_embd, hp.n_ctx_train}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_norm_b_ = create_tensor(tn("output_norm", "bias"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    output_b_ = create_tensor(tn("output", "bias"), {n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_norm_b", create_tensor(tn("attn_norm", "bias", i), {n_embd}, kTensorRequired));
        layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i), {n_embd, n_embd + 2 * n_gqa}, kTensorRequired));
        layer.set("wqkv_b", create_tensor(tn("attn_qkv", "bias", i), {n_embd + 2 * n_gqa}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm_b", create_tensor(tn("ffn_norm", "bias", i), {n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGpt2Model::build_arch_graph(FusionUbatch ubatch,
                                                                         FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.norm_bias = true;
    opt.seq_ffn = true;
    opt.ffn_act = FusionFfnAct::kGelu;
    opt.learned_pos_embd = true;
    opt.output_bias = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
