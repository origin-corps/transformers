// mellum.cpp - MoE decoder with per-head Q/K norms + optional
// sliding-window attention + per-layer SWA rope base (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, mellum). Changed:
// Fusion naming (FusionMellumModel); loaders over FusionArchLoader;
// graph recorded via the shared backbone MoE branch; per-layer sliding
// windows (pattern period 4) + per-layer SWA rope base; nextn/MTP
// layers not part of this builder; C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionMellumModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    hp.expert_weights_norm = true; // default; key can disable
    hp.expert_gating_func = 1;  // softmax; key can override
    bool expert_weights_norm = hp.expert_weights_norm;
    if (ml.get_bool("expert_weights_norm", expert_weights_norm, false)) {
        hp.expert_weights_norm = expert_weights_norm;
    }
    ml.get_u32("expert_gating_func", hp.expert_gating_func, false);

    // Optional sliding-window attention: per-layer pattern period 4,
    // separate rope base on SWA layers; absent leaves hparams.n_swa == 0.
    if (ml.get_u32("attention.sliding_window", hp.n_swa, false) && hp.n_swa > 0) {
        load_swa_pattern(ml, hp, 4);
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    }
}

void FusionMellumModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head = hp.n_embd_head_k();
    const int64_t n_embd_k_gqa = static_cast<int64_t>(hp.n_embd_k_gqa(0));
    const int64_t n_embd_v_gqa = static_cast<int64_t>(hp.n_embd_v_gqa(0));
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for Mellum");
    if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for Mellum");

    const int64_t n_ff_exp_fallback = static_cast<int64_t>(hp.n_ff / hp.n_expert_used);

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head * n_head, n_embd_k_gqa, n_embd_v_gqa, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i),
                                      {n_embd_head * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));

        uint32_t n_ff_exp_u32 = 0;
        const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u32)
                                     ? static_cast<int64_t>(n_ff_exp_u32)
                                     : n_ff_exp_fallback;

        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                 {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                 {n_ff_exp, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                               {n_embd, n_ff_exp, n_expert}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMellumModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    opt.moe_norm_w = hparams_.expert_weights_norm;
    opt.gating = fusion_gating_from_wire(hparams_.expert_gating_func);
    opt.rope_swa_base_from_hp = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
