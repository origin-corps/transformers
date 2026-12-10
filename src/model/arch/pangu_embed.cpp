// pangu_embed.cpp - Pangu-Embedded dense decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, pangu-embed).
// Changed: Fusion naming (FusionPanguEmbedModel); loaders over
// FusionArchLoader; graph recorded via the shared backbone
// (pre-norm attention with wo bias, SwiGLU FFN on the post-attention
// residual, optional lm_head bias). Upstream loads rope_freqs
// tensors but get_rope_params nulls the factors, so the recorded
// graph uses the plain theta schedule and the loader does not
// create the rope_freqs tensor (creating it would make build_rope
// attach learned factors the upstream graph never applies);
// C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionPanguEmbedModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    if (hp.n_embd_head_k() != hp.n_embd_head_v() || hp.n_embd_head_k() != hp.n_rot()) {
        throw std::runtime_error("pangu-embed: requires equal k/v head sizes fully rotated by rope");
    }
    switch (hp.n_layer()) {
        case 26: set_size_label("1B"); break;
        case 34: set_size_label("7B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionPanguEmbedModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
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
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }
    output_b_ = create_tensor(tn("output", "bias"), {n_vocab}, kTensorNotRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head * n_head,
                           n_embd_head * n_head_kv, n_embd_head * n_head_kv, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head * n_head, n_embd},
                                      kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionPanguEmbedModel::build_arch_graph(FusionUbatch ubatch,
                                                                                FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.output_bias = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
