// mistral3.cpp - Mistral3 dense/MoE decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, mistral3). Changed:
// Fusion naming (FusionMistral3Model); loaders over FusionArchLoader;
// graph recorded via the shared backbone (dense or MoE FFN by
// expert_count); per-token attention temperature scaling is recorded
// on attention nodes by the shared IR; the ada-RMS time conditioning
// has no t_cond input in the Fusion IR and fails loudly at load;
// C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionMistral3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    // Sliding-window attention (Ministral3 layer_types pattern); absent
    // keys leave full attention everywhere, as before.
    ml.get_u32("attention.sliding_window", hp.n_swa, false);
    load_swa_pattern(ml, hp, 4, /*dense_first=*/false, /*required=*/false);

    float attn_temp_scale = 0.0f;
    if (ml.get_f32("attention.temperature_scale", attn_temp_scale, false) && attn_temp_scale != 0.0f) {
        if (hp.n_ctx_orig_yarn == 0) {
            throw std::runtime_error("mistral3: invalid n_ctx_orig_yarn for attention temperature scaling");
        }
        hp.f_attn_temp_scale = attn_temp_scale;
        hp.f_attn_temp_offset = 0.0f;
        hp.n_attn_temp_floor_scale = hp.n_ctx_orig_yarn;
    }

    switch (hp.n_layer()) {
        case 26: set_size_label("3B"); break;
        case 34: set_size_label("8B"); break;
        case 40: set_size_label("14B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionMistral3Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_rot = hp.n_rot();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    if (manifest_ != nullptr && n_layer > 0 &&
        manifest_->tensors.count(tn("ffn_norm_ada_down", "weight", 0)) != 0) {
        throw std::runtime_error("mistral3: ada RMS time conditioning has no t_cond input "
                                 "in the Fusion IR");
    }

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
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd},
                                      kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {n_rot / 2},
                                              kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));

        if (n_expert == 0) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorNotRequired));
            layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
            layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
        } else {
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff;
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                    kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                     {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                     {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                                   {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMistral3Model::build_arch_graph(FusionUbatch ubatch,
                                                                              FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.use_hp_attn_scale = true;
    opt.moe_norm_w = true;
    opt.gating = FusionGatingFunc::kSoftmax;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
