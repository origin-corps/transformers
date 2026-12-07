// stablelm.cpp - layer-norm decoder arch, serial or parallel by file (W5).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionStableLmModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone. Files carrying an FFN norm run the serial
// graph; files without one run the parallel graph (the FFN then reads
// the attention-normed input). Optional per-head Q/K norms are selected
// from tensor presence; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionStableLmModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    switch (hp.n_layer()) {
        case 24: set_size_label("1B"); break;
        case 32: set_size_label("3B"); break;
        case 40: set_size_label("12B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionStableLmModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_dim = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_norm_b_ = create_tensor(tn("output_norm", "bias"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_norm_b", create_tensor(tn("attn_norm", "bias", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {head_dim, n_head}, kTensorNotRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i),
                                               {head_dim, static_cast<int64_t>(hp.n_head_kv())}, kTensorNotRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorNotRequired));
        layer.set("ffn_norm_b", create_tensor(tn("ffn_norm", "bias", i), {n_embd}, kTensorNotRequired));

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionStableLmModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.norm_bias = true;
    if (!layers_.empty() && layers_.front().has("ffn_norm")) {
        opt.parallel_ffn = false;
        opt.pre_ffn_norm = true;
    } else {
        opt.parallel_ffn = true;
        opt.parallel_ffn_input = FusionDenseArchOptions::ParallelFfnInput::kAttnNormed;
        opt.pre_ffn_norm = false;
    }
    if (!layers_.empty() && layers_.front().has("attn_q_norm")) {
        opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    }
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
