// talkie.cpp - dense Talkie decoder with weightless norms, per-head Q
// norm after rope, embedding-skip scale and logit scale (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, talkie). Changed:
// Fusion naming (FusionTalkieModel); loaders over FusionArchLoader;
// graph recorded via the shared backbone with the embd_skip_scale
// extension (mul(normed embedding, layer_output_scale) added per
// block); norms carry no learned weights on this arch; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionTalkieModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("logit_scale", hp.f_logit_scale, true);

    switch (hp.n_layer()) {
        case 40: set_size_label("13B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionTalkieModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t n_embd_head = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    // No output norm weight on this arch (weightless RMS at the output).
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        // No attn/ffn norm weights on this arch (weightless RMS norms).
        create_qkv_tensors(layer, i, n_embd, n_embd_head * n_head,
                           n_embd_head * n_head_kv, n_embd_head * n_head_kv, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head * n_head, n_embd}, kTensorRequired));
        // Per-head Q gain applied after rope; K norm is weightless.
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {1, n_head}, kTensorRequired));

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("layer_output_scale", create_tensor(tn("layer_output_scale", "", i), {1}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionTalkieModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.tok_embd_norm = true;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadAfterRope;
    opt.embd_skip_scale = true;
    opt.logit_scale_is_multiplier = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
