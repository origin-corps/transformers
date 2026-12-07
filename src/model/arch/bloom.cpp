// bloom.cpp - no-rope sequential-GELU layer-norm decoder arch (W4).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionBloomModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone in layer-norm-with-bias + sequential-GELU
// mode with an embedding-output norm before layer 0. This arch uses
// no rotary embedding: the recorded graph has no rope nodes and the
// loader clears rope_enabled so downstream builders never add any.
// Its position-bias slopes are an executor-side attention parameter
// that the IR does not record yet (same status as sliding-window
// variants on other archs), so graphs verify at builder level here;
// C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionBloomModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    hp.rope_enabled = false;
    switch (hp.n_layer()) {
        case 24: set_size_label("1B"); break;
        case 30:
            switch (hp.n_embd) {
                case 2560: set_size_label("3B"); break;
                case 4096: set_size_label("7B"); break;
                default: set_size_label("unknown"); break;
            }
            break;
        default: set_size_label("unknown"); break;
    }
}

void FusionBloomModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_embd_gqa = hp.n_embd_gqa();

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    tok_embd_norm_ = create_tensor(tn("token_embd_norm", "weight"), {n_embd}, kTensorRequired);
    tok_embd_norm_b_ = create_tensor(tn("token_embd_norm", "bias"), {n_embd}, kTensorRequired);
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

std::unique_ptr<FusionArchGraphContext> FusionBloomModel::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.norm_bias = true;
    opt.seq_ffn = true;
    opt.ffn_act = FusionFfnAct::kGelu;
    opt.tok_embd_norm = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
