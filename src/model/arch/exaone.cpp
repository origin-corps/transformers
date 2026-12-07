// exaone.cpp - dense decoder arch (W3).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionExaoneModel); loaders over FusionArchLoader; graph recorded
// via the shared FusionDenseBackboneGraph; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionExaoneModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    if (!ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, false)) {
        ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_rms_eps, true);
    }
    switch (hp.n_layer()) {
        case 32: set_size_label("8B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionExaoneModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_rot = hp.n_rot();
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
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {n_rot / 2},
                                              kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionExaoneModel::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, FusionDenseArchOptions{});
}

} // namespace quant
