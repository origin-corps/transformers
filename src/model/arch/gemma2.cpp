// gemma2.cpp - dense Gemma2 decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, gemma2). Changed:
// Fusion naming (FusionGemma2Model); loaders over FusionArchLoader;
// graph recorded via the shared backbone in pre+post norm mode with
// GELU FFN, embedding scaling, attention scale, attention/final logit
// soft-capping, per-layer sliding windows + rope base; C++20.

#include <quant/arch_models.h>

#include <cmath>

namespace quant {

void FusionGemma2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;

    // swa_type = standard; default sliding window 4096; pattern period 2
    hp.n_swa = 4096; // default value of gemma 2; may be overridden
    ml.get_u32("attention.sliding_window", hp.n_swa, false);
    load_swa_pattern(ml, hp, 2);

    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("attn_logit_softcapping", hp.f_attn_logit_softcapping, false);
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);

    // embedding output scale + attention scale
    hp.f_embedding_scale = std::sqrt(static_cast<float>(hp.n_embd));
    float attn_scale = 0.0f;
    if (ml.get_f32("attention.scale", attn_scale, false) && attn_scale != 0.0f) {
        hp.f_attention_scale = attn_scale;
    } else {
        const int64_t n_embd_head = hp.n_embd_head_k();
        hp.f_attention_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));
    }

    switch (hp.n_layer()) {
        case 26: set_size_label("2B"); break;
        case 42: set_size_label("9B"); break;
        case 46: set_size_label("27B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionGemma2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t n_embd_head = hp.n_embd_head_k();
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
        create_qkv_tensors(layer, i, n_embd, n_embd_head * n_head,
                           n_embd_head * n_head_kv, n_embd_head * n_head_kv, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head * n_head, n_embd}, kTensorRequired));
        // Post norms are optional: VaultGemma-variant files omit both
        // (only input + pre-feedforward norms); plain gemma2 files carry them.
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorNotRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGemma2Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.ffn_act = FusionFfnAct::kGelu;
    opt.pre_attn_norm = true;
    opt.pre_ffn_norm = true;
    if (hparams_.n_layer() > 0) {
        opt.post_attn_norm = layer(0).has("attn_post_norm");
        opt.post_ffn_norm = layer(0).has("ffn_post_norm");
    }
    opt.use_hp_attn_scale = true;
    opt.rope_swa_base_from_hp = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
