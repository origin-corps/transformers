// phi2.cpp - parallel sequential-GELU decoder arch with a scaled-Q
// attention (W4).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionPhi2Model); loaders over FusionArchLoader; graph recorded via
// the shared backbone in layer-norm-with-bias + sequential-GELU
// parallel mode: Q is scaled by 1/sqrt(head) and the attention scale is
// 1, the FFN reads the attn-norm output (no FFN norm tensor exists),
// the block output sums FFN + attention + residual, and the lm_head
// gets its output bias added; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionPhi2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    hp.rope_mode = 2; // offset-half rope pairing for this arch
    switch (hp.n_layer()) {
        case 24: set_size_label("1B"); break;
        case 32: set_size_label("3B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionPhi2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_norm_b_ = create_tensor(tn("output_norm", "bias"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_b_ = create_tensor(tn("output", "bias"), {n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_norm_b", create_tensor(tn("attn_norm", "bias", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorRequired));

        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionPhi2Model::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = FusionNormType::kLayer;
    opt.norm_bias = true;
    opt.seq_ffn = true;
    opt.ffn_act = FusionFfnAct::kGelu;
    opt.parallel_ffn = true;
    opt.pre_ffn_norm = false;
    opt.scale_q_before_attn = true;
    opt.output_bias = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
