// falcon.cpp - parallel-residual sequential-GELU decoder arch (W4).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionFalconModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone in layer-norm-with-bias + sequential-GELU
// parallel mode: attention reads the optional second attn norm when
// present, the FFN always reads the first attn norm, and the block
// output sums FFN + attention + residual. There is no FFN norm tensor;
// C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionFalconModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    hp.rope_mode = 2; // offset-half rope pairing for this arch
    switch (hp.n_layer()) {
        case 32: set_size_label("7B"); break;
        case 60: set_size_label("40B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionFalconModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_embd_gqa = hp.n_embd_gqa();

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_norm_b_ = create_tensor(tn("output_norm", "bias"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_norm_b", create_tensor(tn("attn_norm", "bias", i), {n_embd}, kTensorRequired));
        // larger variants carry a second norm feeding only attention
        layer.set("attn_norm_2", create_tensor(tn("attn_norm_2", "weight", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_norm_2_b", create_tensor(tn("attn_norm_2", "bias", i), {n_embd}, kTensorNotRequired));

        layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i), {n_embd, n_embd + 2 * n_embd_gqa},
                                        kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionFalconModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.norm_bias = true;
    opt.seq_ffn = true;
    opt.ffn_act = FusionFfnAct::kGelu;
    opt.parallel_ffn = true;
    opt.parallel_ffn_input = FusionDenseArchOptions::ParallelFfnInput::kFirstAttnNorm;
    opt.second_attn_norm = true;
    opt.pre_ffn_norm = false;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
