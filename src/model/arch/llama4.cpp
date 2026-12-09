// llama4.cpp - Llama4 Scout/Maverick decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, llama4). Changed:
// Fusion naming (FusionLlama4Model); loaders over FusionArchLoader;
// graph recorded via the shared backbone: chunked sliding-window
// attention (3 of 4 layers) with per-token attention temperature
// scaling on the no-rope layers, weightless post-rope Q/K norms
// (except the 128-expert shape), interleaved MoE layers with plain
// shared experts and sigmoid routing; C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionLlama4Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("interleave_moe_layer_step", hp.n_moe_layer_step, true);

    uint32_t no_rope_step = 4;
    uint32_t n_swa_read = 0;
    const bool found_swa = ml.get_u32("attention.sliding_window", n_swa_read, false);
    if (found_swa && n_swa_read == 0) {
        hp.swa_type = FusionArchHyperparams::kSwaStandard;
        hp.n_swa = 0;
        no_rope_step = hp.n_layer();
    } else {
        hp.swa_type = FusionArchHyperparams::kSwaChunked;
        hp.n_swa = 8192;
        hp.n_attn_temp_floor_scale = 8192;
        hp.f_attn_temp_scale = 0.1f;
        hp.f_attn_temp_offset = 1.0f;
        load_swa_pattern(ml, hp, 4);
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    }

    hp.rope_pattern.assign(hp.n_layer(), 0);
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        hp.rope_pattern[il] = (no_rope_step == 0 || (il + 1) % no_rope_step != 0) ? 1 : 0;
    }
    switch (hp.n_expert) {
        case 0:
            switch (hp.n_embd) {
                case 2048: set_size_label("140M"); break;
                case 4096: set_size_label("360M"); break;
                case 6144: set_size_label("950M"); break;
                default: set_size_label("unknown"); break;
            }
            break;
        case 16: set_size_label("17B-16E"); break;
        case 128: set_size_label("17B-128E"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionLlama4Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_rot = hp.n_rot();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) {
        throw std::runtime_error("llama4: model cannot have zero experts");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);
        const bool is_moe_layer = hp.n_moe_layer_step > 0 && (il + 1) % hp.n_moe_layer_step == 0;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(il)),
                           static_cast<int64_t>(hp.n_embd_v_gqa(il)), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd},
                                      kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {n_rot / 2},
                                              kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (is_moe_layer) {
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u32)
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
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_exp},
                                                      kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_exp, n_embd},
                                                      kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_exp},
                                                    kTensorRequired));
        } else {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorNotRequired));
            layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
            layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionLlama4Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.qk_norm = hparams_.n_expert == 128 ? FusionDenseArchOptions::QkNorm::kNone
                                           : FusionDenseArchOptions::QkNorm::kPerHeadAfterRope;
    opt.qk_norm_rope_layers_only = true;
    opt.attn_temp_no_rope_layers_only = true;
    opt.rope_swa_base_from_hp = true;
    opt.use_hp_attn_scale = true;
    opt.moe_norm_w = false;
    opt.gating = FusionGatingFunc::kSigmoid;
    opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
