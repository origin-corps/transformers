// exaone_moe.cpp - EXAONE-MoE decoder with sliding-window attention (W4).
//
// Change notice: ported from pinned upstream src/models/exaone-moe.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionExaoneMoeModel); loaders over FusionArchLoader; graph
// recorded via the shared backbone (serial pre-norm); SWA pattern
// period 4 with RoPE only on SWA layers (rope_pattern = is_swa_impl)
// and SWA rope base from file metadata; per-head Q/K RMS norms before
// RoPE; dense lead then MoE with optional router correction bias and
// always-present plain shared expert on MoE layers; expert gating
// required from file metadata; C++20.
//
// Scope note: upstream NextN trailing blocks are not loaded (trunk
// layers only).

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionExaoneMoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    hp.n_swa = 128; // upstream default before reading the key below
    load_swa_pattern(ml, hp, 4);
    hp.rope_pattern = hp.is_swa_impl;
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, false);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, true); // raw wire code
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    set_size_label(hp.n_layer() == 32 ? "30B-A3B" : (hp.n_layer() == 48 ? "235B-A22B" : "unknown"));
}

void FusionExaoneMoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const bool moe_layer = static_cast<uint32_t>(i) >= hp.n_layer_dense_lead;

        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (!moe_layer) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("n_expert must be > 0");
            if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0");

            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff / hp.n_expert_used;
            const int64_t n_ff_shexp = hp.n_ff_shexp > 0 ? static_cast<int64_t>(hp.n_ff_shexp) : n_ff_exp;

            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionExaoneMoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    opt.rope_swa_base_from_hp = true;
    opt.moe_norm_w = hparams_.expert_weights_norm;
    opt.gating = fusion_gating_from_wire(hparams_.expert_gating_func);
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
