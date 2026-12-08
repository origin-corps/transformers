// granite_swa.cpp - Granite sliding-window attention decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, granite-swa). Changed:
// Fusion naming (FusionGraniteSwaModel); loaders over FusionArchLoader;
// graph recorded via the shared backbone with per-layer sliding windows,
// per-layer rope enables, attention sinks, embedding/residual/logit
// scales, optional biases; vision deepstack injection is not part of
// this text decoder; C++20.
// MoE extension (hf-text-gap): upstream GRANITE_SWA also covers
// GraniteMoeSWA, whose files carry expert_count > 0; those take the
// routed-expert branch below (mirroring granite_moe.cpp), while
// expert_count == 0 files keep the original dense FFN path.

#include <quant/arch_models.h>

namespace quant {

void FusionGraniteSwaModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("logit_scale", hp.f_logit_scale, true);
    ml.get_f32("residual_scale", hp.f_residual_scale, false);
    ml.get_f32("embedding_scale", hp.f_embedding_scale, false);
    ml.get_f32("attention.scale", hp.f_attention_scale, false);

    // iSWA configuration
    uint32_t n_swa_read = 0;
    ml.get_u32("attention.sliding_window", n_swa_read, false);
    hp.n_swa = n_swa_read;
    // Required per-layer sliding-window pattern (bool array or scalar period).
    load_swa_pattern(ml, hp, 4, /*dense_first=*/false, /*required=*/false);

    // Per-layer rope enable pattern (optional).
    {
        std::vector<uint32_t> rope_arr;
        if (ml.get_u32_arr("attention.rope_pattern", rope_arr, false)) {
            hp.rope_pattern.assign(hp.n_layer(), 0);
            for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                hp.rope_pattern[il] = (il < rope_arr.size() && rope_arr[il] != 0) ? 1 : 0;
            }
        }
    }

    bool rope_finetuned = true;
    ml.get_bool("rope.scaling.finetuned", rope_finetuned, false);
    hp.rope_enabled = rope_finetuned;

    switch (hp.n_layer()) {
        case 32: set_size_label("3B"); break;
        case 40: set_size_label("3B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionGraniteSwaModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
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
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        // Per-layer attention sinks.
        layer.set("attn_sinks", create_tensor(tn("attn_sinks", "weight", i), {n_head}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (hp.n_expert == 0) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorNotRequired));
            layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
            layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
        } else {
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff, static_cast<int64_t>(hp.n_expert)}, kTensorNotRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff, n_embd, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            if (hp.n_ff_shexp > 0) {
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, static_cast<int64_t>(hp.n_ff_shexp)}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, static_cast<int64_t>(hp.n_ff_shexp)}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {static_cast<int64_t>(hp.n_ff_shexp), n_embd}, kTensorRequired));
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGraniteSwaModel::build_arch_graph(FusionUbatch ubatch,
                                                                                FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.use_hp_attn_scale = true;
    opt.attn_sinks = true;
    if (hparams_.n_expert > 0) {
        opt.moe_norm_w = true;
        opt.shared_expert = FusionDenseArchOptions::SharedExpert::kPlain;
    }
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
