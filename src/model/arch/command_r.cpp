// command_r.cpp - parallel-residual layer-norm decoder arch (W5).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionCommandRModel); loaders over FusionArchLoader; graph recorded
// via the shared backbone in parallel layer-norm mode (the FFN reads
// the attention-normed input); per-head Q/K norms exist only on the
// deep variant, selected from the layer count; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionCommandRModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    ml.get_f32("logit_scale", hp.f_logit_scale, false);
    switch (hp.n_layer()) {
        case 40: set_size_label("35B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionCommandRModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_dim = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    // if output is absent, init from the input tok embed
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    const bool deep_variant = n_layer >= 64;
    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (deep_variant) {
            layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i),
                                                   {head_dim, n_head}, kTensorRequired));
            layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i),
                                                   {head_dim, static_cast<int64_t>(hp.n_head_kv())}, kTensorRequired));
        }
        create_qkv_tensors(layer, i, n_embd, n_embd,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionCommandRModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.parallel_ffn = true;
    opt.parallel_ffn_input = FusionDenseArchOptions::ParallelFfnInput::kAttnNormed;
    opt.pre_ffn_norm = false;
    opt.logit_scale_is_multiplier = true;
    if (hparams_.n_layer() >= 64) {
        opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    }
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
