// maple.cpp - Maple SWA MoE decoder with swiglu clamp (W7).
//
// Change notice: ported from pinned upstream src/models/maple.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionMapleModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; per-head Q/K RMS norms before
// RoPE; required per-layer sliding-window pattern gating RoPE with
// SWA rope base; pure MoE on every layer with ggml swiglu-clamp
// activation (per-layer limit from swiglu_clamp_exp metadata);
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {
namespace {

class FusionMapleModelGraph final : public FusionArchGraphContext {
public:
    FusionMapleModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                          const std::vector<float>& clamp_exp)
        : FusionArchGraphContext(model, ubatch, cparams), clamp_exp_(clamp_exp) { build(); }

private:
    const std::vector<float>& clamp_exp_;
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_expert = hp.n_expert;

        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "maple graph: head k/v mismatch");
        ARCH_REQUIRE(n_expert > 0, "maple graph: n_expert must be > 0");

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));
        const uint32_t gating_code = hp.expert_gating_func == 0 ? 2u : hp.expert_gating_func; // sigmoid default
        const FusionGatingFunc gating = fusion_gating_from_wire(gating_code);

        FusionTensor inpL = build_inp_embd(model().tok_embd());

        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            // attention pre-normalization
            FusionTensor attn_normed = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(attn_normed, "attn_norm", il);

            // self-attention
            FusionTensor cur;
            {
                auto qkv = build_qkv(layer, attn_normed, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(q, "Qcur_normed", il);
                cb(k, "Kcur_normed", il);

                if (hp.has_rope(static_cast<uint32_t>(il))) {
                    q = build_rope(q, inp_pos, il);
                    k = build_rope(k, inp_pos, il);
                }
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);

                cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                                 FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)));
                cb(cur, "attn_out", il);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            // FFN pre-normalization
            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            {
                const float clamp_limit = il < static_cast<int>(clamp_exp_.size()) ? clamp_exp_[static_cast<size_t>(il)] : 0.0f;
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     FusionTensor::absent(), n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSwigluClamp, true, 1.0f,
                                                     FusionGatingFunc::kSoftmax, il,
                                                     FusionTensor::absent(), FusionTensor::absent(),
                                                     FusionTensor::absent(), FusionTensor::absent(),
                                                     false, 0.0f, clamp_limit);
                cb(moe_out, "ffn_moe_out", il);
                cur = moe_out;
            }

            cur = add(cur, ffn_inp);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;

        cur = mul_mat(model().output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionMapleModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    load_swa_pattern(ml, hp, 4, false, true); // required per-layer array
    hp.rope_pattern = hp.is_swa_impl;
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);

    clamp_exp_.assign(hp.n_layer(), 0.0f);
    if (const FusionKvValue* ce = ml.file.find_kv(ml.key("swiglu_clamp_exp"))) {
        if (ce->kind == FusionKvValue::Kind::kArrF32) {
            for (size_t i = 0; i < clamp_exp_.size(); ++i) {
                if (i < ce->arr_f32.size()) clamp_exp_[i] = ce->arr_f32[i];
            }
        } else if (ce->kind == FusionKvValue::Kind::kF32 || ce->kind == FusionKvValue::Kind::kF64) {
            const float v = static_cast<float>(ce->f64);
            std::fill(clamp_exp_.begin(), clamp_exp_.end(), v);
        }
    }
    set_size_label(hp.n_layer() == 24 ? "20B" : "unknown");
}

void FusionMapleModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv(0);
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_embd_k_gqa = hp.n_embd_k_gqa(0);
    const int64_t n_embd_v_gqa = hp.n_embd_v_gqa(0);
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for this MoE arch");
    if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        (void) hp.n_layer_dense_lead; // Maple routes on every layer

        // attention pre-normalization
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        // attention projections
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));

        // per-head Q/K normalization
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        // FFN pre-normalization
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        {
            if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for Maple");
            if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for Maple");

            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff / hp.n_expert_used;

            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMapleModel::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    return std::make_unique<FusionMapleModelGraph>(*this, ubatch, cparams, clamp_exp_);
}

} // namespace quant

#undef ARCH_REQUIRE
