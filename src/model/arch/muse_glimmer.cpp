// muse_glimmer.cpp - Muse Glimmer dense decoder with gated attention (W7).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, muse-glimmer). Changed:
// Fusion naming (FusionMuseGlimmerModel); loaders over FusionArchLoader;
// graph recorded explicitly (the shared backbone attn_gate flag is the
// per-head spark2-5 form, while muse-glimmer gates full-width like
// afmoe): weightless embedding norm, pre+post attention norms, per-head
// Q/K norms before RoPE, full-width sigmoid attention-output gate on
// the attention-normed input, pre+post FFN norms, dense SwiGLU,
// logit-scale multiplier and final logit soft-capping. Sliding-window
// layers use the SWA RoPE base and rope only on SWA layers (upstream
// rope_pattern == is_swa). Post norms use the arch RMS epsilon
// (upstream 1e-8 has no separate IR knob); noted rather than dropped.
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionMuseGlimmerModelGraph final : public FusionArchGraphContext {
public:
    FusionMuseGlimmerModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        build();
    }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t head = hp.n_embd_head_k();
        if (hp.n_embd_head_v() != head) {
            throw std::runtime_error("muse-glimmer graph: head k/v mismatch");
        }
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        // Weightless embedding norm (upstream build_norm null weight).
        inpL = build_norm(inpL, FusionTensor::absent(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(inpL, "embd_norm", -1);
        FusionTensor inp_pos = build_inp_pos();

        for (int il = 0; il < n_layer; ++il) {
            if (il < static_cast<int>(t_layer_inp.size())) {
                t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            }
            const auto& layer = model().layer(il);
            const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));
            FusionTensor inpSA = inpL;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            FusionTensor attn_inp = cur;

            auto qkv = build_qkv(layer, cur, head, n_head, n_head_kv, il);
            FusionTensor q = qkv.q;
            FusionTensor k = qkv.k;
            FusionTensor v = qkv.v;
            q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(q, "Qcur_normed", il);
            cb(k, "Kcur_normed", il);

            const bool rope_layer = hp.rope_enabled && hp.has_rope(static_cast<uint32_t>(il));
            if (rope_layer) {
                const float rope_base = hp.is_swa(static_cast<uint32_t>(il)) ? hp.rope_freq_base_train_swa
                                                                             : hp.rope_freq_base_train;
                q = build_rope(q, inp_pos, il, rope_base);
                k = build_rope(k, inp_pos, il, rope_base);
            }
            cb(q, "Qcur_rope", il);
            cb(k, "Kcur_rope", il);
            cb(v, "Vcur_rope", il);

            cur = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                             FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)),
                             hp.f_attn_logit_softcapping, 0.0f, FusionTensor::absent(),
                             hp.swa_chunked(static_cast<uint32_t>(il)));
            cb(cur, "attn_out", il);

            // Full-width sigmoid gate on the attention-normed input.
            FusionTensor gate = build_lora_mm(layer.t("wqkv_gate"), attn_inp);
            cb(gate, "attn_gate_proj", il);
            gate = sigmoid(gate);
            cb(gate, "attn_gate_sig", il);
            // Attention core is [head*n_head, nt] when wo is absent;
            // gate is [head*n_head, nt]: elementwise multiply, then wo.
            cur = mul(cur, gate);
            cb(cur, "attn_gated", il);
            cur = build_lora_mm(layer.t("wo"), cur);
            cb(cur, "attn_o_proj", il);

            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);
            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(),
                            layer.t("ffn_gate"), FusionTensor::absent(),
                            layer.t("ffn_down"), FusionTensor::absent(),
                            FusionFfnAct::kSilu, il);
            cb(cur, "ffn_out", il);
            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_post_norm", il);
            cur = add(cur, ffn_inp);
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;
        result = build_lora_mm(model().output(), result);
        result = scale(result, hp.f_logit_scale);
        if (hp.f_final_logit_softcapping != 0.0f) {
            result = scale(result, 1.0f / hp.f_final_logit_softcapping);
            result = tanh(result);
            result = scale(result, hp.f_final_logit_softcapping);
        }
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionMuseGlimmerModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    hp.f_final_logit_softcapping = 0.0f;
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);
    ml.get_f32("logit_scale", hp.f_logit_scale, true);
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    hp.swa_type = FusionArchHyperparams::kSwaStandard;
    load_swa_pattern(ml, hp, 4);
    // Upstream: rope_pattern = is_swa_impl (rope only on SWA layers).
    hp.rope_pattern = hp.is_swa_impl;
    switch (hp.n_layer()) {
        case 52: set_size_label("30B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionMuseGlimmerModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_embd_head_k * n_head}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMuseGlimmerModel::build_arch_graph(FusionUbatch ubatch,
                                                                                FusionArchCparams cparams) const {
    return std::make_unique<FusionMuseGlimmerModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
