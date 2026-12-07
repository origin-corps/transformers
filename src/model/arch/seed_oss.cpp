// seed_oss.cpp - dense decoder arch (W3).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionSeedOssModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone (the pre-FFN norm tensor is the file's
// attn_post_norm tensor, stored under the ffn_norm role); C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionSeedOssModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    switch (hp.n_layer()) {
        case 64: set_size_label("36B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionSeedOssModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_dim = hp.n_embd_head_k();
    const int64_t n_qo_dim = n_head * head_dim;
    const int64_t n_kv_dim = static_cast<int64_t>(hp.n_head_kv()) * head_dim;
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        create_qkv_tensors(layer, i, n_embd, n_qo_dim, n_kv_dim, n_kv_dim, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_qo_dim, n_embd}, kTensorRequired));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionSeedOssModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.use_hp_attn_scale = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
