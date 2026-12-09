// hy_v3.cpp - Hunyuan MoE decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, hy-v3). Changed:
// Fusion naming (FusionHyV3Model); loaders over FusionArchLoader;
// graph recorded via the shared backbone: per-head Q/K norms before
// rope, leading dense blocks then routed MoE with a plain shared
// expert, sigmoid routing by default; trailing NextN/MTP blocks are
// excluded via nextn_predict_layers; fused ffn_gate_up_exps files are
// not accepted (separate gate/up expert tensors required, matching
// the DeepSeek2 loader rule); C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionHyV3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_u32("feed_forward_length_shexp", hp.n_ff_shexp, false);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    bool expert_weights_norm = false;
    if (ml.get_bool("expert_weights_norm", expert_weights_norm, false)) {
        hp.expert_weights_norm = expert_weights_norm;
    }
    // Sigmoid router by default (wire code 0 = none -> sigmoid).
    if (hp.expert_gating_func == 0) {
        hp.expert_gating_func = 2;
    }

    uint32_t n_nextn = 0;
    if (ml.get_u32("nextn_predict_layers", n_nextn, false) && n_nextn > 0) {
        if (n_nextn >= hp.n_layer_all) {
            throw std::runtime_error("hy_v3: nextn_predict_layers must be < block_count");
        }
        hp.n_layer_all -= n_nextn;
    }

    switch (hp.n_layer()) {
        case 48: set_size_label("30B-A3B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionHyV3Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    uint32_t n_ff_exp_u32 = 0;
    const int64_t n_ff_exp_fallback = hp.n_expert_used > 0 ? n_ff / static_cast<int64_t>(hp.n_expert_used) : n_ff;
    const int64_t n_ff_shexp_default = hp.n_ff_shexp > 0 ? static_cast<int64_t>(hp.n_ff_shexp) : 0;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);
        const bool moe_layer = il >= hp.n_layer_dense_lead && n_expert > 0;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(il)),
                           static_cast<int64_t>(hp.n_embd_v_gqa(il)), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd},
                                      kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (!moe_layer) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorNotRequired));
            layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
            layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
        } else {
            const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff_exp_fallback;
            const int64_t n_ff_shexp = n_ff_shexp_default > 0 ? n_ff_shexp_default : n_ff_exp;
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                    kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert},
                                                       kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                     {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                                   {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                     {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp},
                                                      kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp},
                                                    kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd},
                                                      kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionHyV3Model::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    opt.moe_norm_w = hparams_.expert_weights_norm;
    opt.gating = fusion_gating_from_wire(hparams_.expert_gating_func);
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
