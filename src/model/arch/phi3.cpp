// phi3.cpp - dense decoder arch with packed gate/up FFN and scaled Q (W5).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionPhi3Model); loaders over FusionArchLoader; graph recorded via
// the shared backbone with the packed-halves sequential FFN and Q
// scaled before attention; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionPhi3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    switch (hp.n_layer()) {
        case 24: set_size_label("1B"); break;
        case 32: set_size_label("3B"); break;
        case 40: set_size_label("14B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionPhi3Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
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
        create_qkv_tensors(layer, i, n_embd, n_embd,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           kTensorNotRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, 2 * n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionPhi3Model::build_arch_graph(FusionUbatch ubatch,
                                                                         FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.seq_ffn = true;
    opt.seq_swiglu_split = true;
    opt.scale_q_before_attn = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
