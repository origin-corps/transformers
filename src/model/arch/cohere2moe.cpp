// cohere2moe.cpp - Cohere2-MoE decoder with sliding-window attention (W4).
//
// Change notice: ported from pinned upstream src/models/cohere2moe.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionCohere2MoeModel); loaders over FusionArchLoader; graph
// recorded via the shared backbone in parallel-FFN mode reading the
// shared attention norm (upstream ffn_inp = attn_norm output, final =
// residual + attn_out + ffn_out); norm kind follows upstream rule
// (RMS when rms epsilon present and nonzero, else LayerNorm); SWA
// pattern period 4 dense-first with RoPE on SWA layers and the dense
// prefix; logit scale multiplier; dense lead then MoE; routed +
// plain shared expert output scaled by 0.5 (additive
// moe_shared_sum_scale backbone option); sigmoid-default routing;
// C++20.
//
// Scope note: upstream MTP draft-head graph and fused
// ffn_gate_up_exps files are not in this slice (separate gate/up
// expert tensors are required); trunk layers only.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionCohere2MoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;

    const bool found_norm = ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, false);
    const bool found_norm_rms = ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, false);
    if (!found_norm && !found_norm_rms) {
        throw std::runtime_error("missing Cohere2 MoE norm epsilon");
    }
    if (!found_norm_rms) {
        hp.f_norm_rms_eps = 0.0f;
    }

    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    ml.get_f32("logit_scale", hp.f_logit_scale, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, true);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    uint32_t wire_gating = 0;
    ml.get_u32("expert_gating_func", wire_gating, false);
    if (wire_gating == 0) wire_gating = 2; // upstream: NONE defaults to SIGMOID
    hp.expert_gating_func = wire_gating; // raw wire code; translated at graph build

    load_swa_pattern(ml, hp, 4, true);

    // RoPE on SWA layers and the dense prefix (trunk scope)
    hp.rope_pattern.assign(hp.n_layer(), 0);
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        hp.rope_pattern[il] = (hp.is_swa(il) || il < hp.n_layer_dense_lead) ? 1 : 0;
    }

    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);

    set_size_label(hp.n_layer() == 49 ? "30B-A3B" : "unknown");
}

void FusionCohere2MoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for Cohere2Moe");
    if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for Cohere2Moe");

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff;

            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));

            if (hp.n_expert_shared > 0) {
                const int64_t n_ff_shexp = hp.n_ff_shexp != 0 ? static_cast<int64_t>(hp.n_ff_shexp)
                                                                : n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionCohere2MoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                                FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.norm_type = hparams_.f_norm_rms_eps == 0.0f ? FusionNormType::kLayer : FusionNormType::kRms;
    opt.parallel_ffn = true;
    opt.parallel_ffn_input = FusionDenseArchOptions::ParallelFfnInput::kFirstAttnNorm;
    opt.logit_scale_is_multiplier = true;
    opt.rope_swa_base_from_hp = true;
    opt.moe_norm_w = hparams_.expert_weights_norm;
    opt.gating = fusion_gating_from_wire(hparams_.expert_gating_func);
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    opt.moe_shared_sum_scale = 0.5f;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
