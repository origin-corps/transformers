// plamo3.cpp - dense Plamo3 decoder with pre/post norms, per-head Q/K
// norms, fused QKV, sequential SWIGLU FFN, optional sliding-window
// attention (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, plamo3). Changed:
// Fusion naming (FusionPlamo3Model); loaders over FusionArchLoader;
// graph recorded via the shared backbone in pre+post norm mode with
// sequential split-swiglu FFN; per-layer sliding windows from file
// metadata; C++20.

#include <quant/arch_models.h>

namespace quant {

void FusionPlamo3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    uint32_t n_swa_read = 0;
    if (ml.get_u32("attention.sliding_window", n_swa_read, false) && n_swa_read > 0) {
        hp.n_swa = n_swa_read;
        load_swa_pattern(ml, hp, 8);
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    }

    switch (hp.n_layer()) {
        case 24: set_size_label("2B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionPlamo3Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t head_dim_q = hp.n_embd_head_k();
    const int64_t head_dim_v = hp.n_embd_head_v();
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
        create_qkv_tensors(layer, i, n_embd, n_head * head_dim_q, n_head_kv * head_dim_q, n_head_kv * head_dim_v,
                           kTensorRequired);
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {head_dim_q}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {head_dim_q}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * head_dim_v, n_embd}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff * 2}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionPlamo3Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.pre_attn_norm = true;
    opt.post_attn_norm = true;
    opt.pre_ffn_norm = true;
    opt.post_ffn_norm = true;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    opt.seq_ffn = true;
    opt.seq_swiglu_split = true;
    // SWA layers (when any) use the per-layer window from hparams; the
    // per-layer rope base difference applies only when hp carries it.
    opt.rope_swa_base_from_hp = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
