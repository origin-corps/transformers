// afmoe.cpp - AFMoE hybrid attention-gated MoE decoder arch (W4).
//
// Change notice: ported from pinned upstream src/models/afmoe.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionAfmoeModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; custom attention output gate
// (sigmoid(W_gate x_attn) * attn_core applied before output proj);
// dual attention + FFN pre/post norms; per-head Q/K RMS norms before
// RoPE; embedding output scaled by sqrt(n_embd); per-layer dense lead
// then MoE; routed experts + router correction + shared expert;
// sigmoid default routing + expert_weights_norm/scale; C++20.
//
// Scope note: upstream interleaved-SWA (ISWA) and rope-no-step pattern
// are not expressed by this slice's attention; full causal attention is
// recorded. All tensor roles match upstream.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {
namespace {

class FusionAfmoeModelGraph final : public FusionArchGraphContext {
public:
    FusionAfmoeModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_expert = hp.n_expert;

        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "afmoe graph: head k/v mismatch");
        ARCH_REQUIRE(n_expert > 0, "afmoe graph: n_expert must be > 0");

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));
        const uint32_t gating_code = hp.expert_gating_func == 0 ? 2u : hp.expert_gating_func; // sigmoid default
        const FusionGatingFunc gating = fusion_gating_from_wire(gating_code);

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        inpL = scale(inpL, std::sqrt(static_cast<float>(hp.n_embd))); // MuP embedding scaling
        cb(inpL, "inp_embd_scaled", -1);

        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            // dual attention normalization (pre)
            FusionTensor attn_normed = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(attn_normed, "attn_norm", il);

            // self-attention with output gate before output projection
            FusionTensor cur;
            {
                auto qkv = build_qkv(layer, attn_normed, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                FusionTensor gate = mul_mat(layer.t("wqkv_gate"), attn_normed);
                cb(gate, "attn_gate_proj", il);

                q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(q, "Qcur_normed", il);
                cb(k, "Kcur_normed", il);

                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);

                FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il, true);
                cb(attn_core, "attn_out", il);

                gate = sigmoid(gate);
                cb(gate, "attn_gate_sig", il);
                attn_core = mul(attn_core, gate);
                cb(attn_core, "attn_gated", il);

                cur = mul_mat(layer.t("wo"), attn_core); // output projection after gating
                cb(cur, "attn_o_proj", il);
            }

            // dual attention normalization (post)
            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            // dual FFN normalization (pre)
            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (static_cast<uint32_t>(il) >= hp.n_layer_dense_lead) {
                // MoE layer
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSilu, hp.expert_weights_norm, hp.expert_weights_scale,
                                                     gating, il);
                cb(moe_out, "ffn_moe_out", il);

                if (hp.n_expert_shared > 0 && layer.has("ffn_gate_shexp")) {
                    FusionTensor shexp = build_ffn(ffn_cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                   layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                   layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                   FusionFfnAct::kSilu, il);
                    cb(shexp, "ffn_shexp", il);
                    cur = add(moe_out, shexp);
                    cb(cur, "ffn_out", il);
                } else {
                    cur = moe_out;
                }
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }

            // dual FFN normalization (post)
            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_post_norm", il);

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

void FusionAfmoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    switch (hp.n_layer()) {
        case 56: set_size_label("6B"); break;
        case 32: set_size_label("26B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionAfmoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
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
        const bool moe_layer = static_cast<uint32_t>(i) >= hp.n_layer_dense_lead;

        // dual attention normalization
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        // attention projections
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));

        // per-head Q/K normalization
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        // attention output gate
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_embd_head_k * n_head}, kTensorRequired));

        // dual FFN normalization
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        if (moe_layer) {
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : (n_ff / (hp.n_expert_used != 0 ? hp.n_expert_used : 1));
            const int64_t n_ff_shexp = n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);

            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));

            if (hp.n_expert_shared > 0) {
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            }
        } else {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionAfmoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    return std::make_unique<FusionAfmoeModelGraph>(*this, ubatch, cparams);
}

} // namespace quant

#undef ARCH_REQUIRE
