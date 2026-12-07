// gptneox.cpp - sequential-GELU decoder arch, serial or parallel
// residual selected by file metadata (W4).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionGptneoxModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone in layer-norm-with-bias + sequential-GELU
// mode. The parallel_residual metadata flag switches the FFN branch to
// read the FFN norm of the residual stream and sum all three terms;
// C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionGptneoxModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    ml.get_bool("use_parallel_residual", hp.parallel_residual, false);
    hp.rope_mode = 2; // offset-half rope pairing for this arch
    switch (hp.n_layer()) {
        case 6:
            switch (hp.n_ff) {
                case 512: set_size_label("14M"); break;
                case 2048: set_size_label("70M"); break;
                default: set_size_label("unknown"); break;
            }
            break;
        case 12:
            set_size_label(hp.n_ff == 3072 ? "160M" : "unknown");
            break;
        case 16:
            set_size_label(hp.n_ff == 8192 ? "1B" : "unknown");
            break;
        case 24:
            switch (hp.n_ff) {
                case 4096: set_size_label("410M"); break;
                case 8192: set_size_label("1.4B"); break;
                default: set_size_label("unknown"); break;
            }
            break;
        case 32:
            switch (hp.n_ff) {
                case 10240: set_size_label("2.8B"); break;
                case 16384: set_size_label("6.9B"); break;
                default: set_size_label("unknown"); break;
            }
            break;
        case 36:
            set_size_label(hp.n_ff == 20480 ? "12B" : "unknown");
            break;
        case 44:
            set_size_label(hp.n_ff == 24576 ? "20B" : "unknown");
            break;
        default: set_size_label("unknown"); break;
    }
}

void FusionGptneoxModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_embd_gqa = hp.n_embd_gqa();

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_norm_b_ = create_tensor(tn("output_norm", "bias"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_norm_b", create_tensor(tn("attn_norm", "bias", i), {n_embd}, kTensorRequired));

        layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i), {n_embd, n_embd + 2 * n_embd_gqa},
                                        kTensorRequired));
        layer.set("wqkv_b", create_tensor(tn("attn_qkv", "bias", i), {n_embd + 2 * n_embd_gqa}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm_b", create_tensor(tn("ffn_norm", "bias", i), {n_embd}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGptneoxModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.norm_bias = true;
    opt.seq_ffn = true;
    opt.ffn_act = FusionFfnAct::kGelu;
    opt.parallel_ffn = hparams_.parallel_residual;
    opt.parallel_ffn_input = FusionDenseArchOptions::ParallelFfnInput::kFfnNormOnInput;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
