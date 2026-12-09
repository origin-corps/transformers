// flint.cpp - Flint SWA MoE decoder with attention sinks (W7).
//
// Change notice: ported from pinned upstream src/models/flint.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionFlintModel); loaders over FusionArchLoader; graph
// recorded via the shared backbone (serial pre-norm); required
// per-layer sliding-window and rope pattern arrays; SWA rope base;
// per-head Q/K RMS norms before RoPE; per-layer attention sink logits;
// dense lead then MoE with optional router correction bias and plain
// shared expert (feed_forward_length_shexp); C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionFlintModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, true);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, true);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, true); // raw wire code
    ml.get_u32("feed_forward_length_shexp", hp.n_ff_shexp, true);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);

    load_swa_pattern(ml, hp, 4, false, true); // required per-layer array

    if (const FusionKvValue* rp = ml.file.find_kv(ml.key("attention.rope_pattern"))) {
        if (rp->kind == FusionKvValue::Kind::kArrU32) {
            hp.rope_pattern.assign(hp.n_layer(), 0);
            for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                hp.rope_pattern[il] = (il < rp->arr_u32.size() && rp->arr_u32[il] != 0) ? 1 : 0;
            }
        }
    }
    set_size_label("unknown");
}

void FusionFlintModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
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

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_sinks", create_tensor(tn("attn_sinks", "weight", i), {n_head}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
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

            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {hp.n_ff_shexp, n_embd}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionFlintModel::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    opt.attn_sinks = true;
    opt.rope_swa_base_from_hp = true;
    opt.moe_norm_w = hparams_.expert_weights_norm;
    opt.gating = fusion_gating_from_wire(hparams_.expert_gating_func);
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
