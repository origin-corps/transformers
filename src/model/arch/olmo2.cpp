// olmo2.cpp - post-norm dense decoder arch (W3).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionOlmo2Model); loaders over FusionArchLoader; graph recorded
// via the shared backbone in post-norm mode with full-width Q/K norms
// applied before the head reshape. Optional sliding-window attention
// (attention.sliding_window + pattern, per-layer rope base) is recorded
// per layer from file metadata; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionOlmo2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    // Optional sliding-window attention: per-layer pattern period 4,
    // separate rope base on SWA layers (no scaling differences in this
    // executor); absent leaves hparams.n_swa == 0.
    if (ml.get_u32("attention.sliding_window", hp.n_swa, false) && hp.n_swa > 0) {
        load_swa_pattern(ml, hp, 4);
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    }

    switch (hp.n_layer()) {
        case 16: set_size_label("1B"); break;
        case 32: set_size_label("7B"); break;
        case 40: set_size_label("13B"); break;
        case 64: set_size_label("32B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionOlmo2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_embd_head = static_cast<int64_t>(hp.n_embd / hp.n_head());
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        create_qkv_tensors(layer, i, n_embd, n_embd, static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i),
                                               {static_cast<int64_t>(hp.n_head_kv(static_cast<uint32_t>(i))) * n_embd_head},
                                               kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionOlmo2Model::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.pre_attn_norm = false;
    opt.post_attn_norm = true;
    opt.pre_ffn_norm = false;
    opt.post_ffn_norm = true;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kFullBeforeReshape;
    opt.rope_swa_base_from_hp = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
