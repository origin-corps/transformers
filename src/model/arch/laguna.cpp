// laguna.cpp - Laguna attention-gated MoE decoder (softplus gate) (W4).
//
// Change notice: ported from pinned upstream src/models/laguna.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionLagunaModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; custom attention output gate
// (softplus(W_gate x_attn) * attn_core before output proj; per-head
// broadcast or per-element form detected from the gate tensor width,
// exactly as upstream); Q/K RMS norms before RoPE; no dual/post norms;
// per-layer dense lead then MoE; routed experts + router correction +
// always-on shared expert; sigmoid-default routing; optional SWA
// (period 4 dense-first) from sliding-window metadata; C++20.
//
// Scope note: per-layer head counts are probed from attn_q tensor dims
// (common loader is scalar-only); SWA layers run plain RoPE via the
// SWA rope base when recorded. All tensor roles match upstream.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {
namespace {

class FusionLagunaModelGraph final : public FusionArchGraphContext {
public:
    FusionLagunaModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                           const std::vector<int64_t>& head_counts, const std::vector<int64_t>& gate_widths)
        : FusionArchGraphContext(model, ubatch, cparams), head_counts_(head_counts), gate_widths_(gate_widths) { build(); }

private:
    const std::vector<int64_t>& head_counts_;
    const std::vector<int64_t>& gate_widths_;
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_expert = hp.n_expert;

        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "laguna graph: head k/v mismatch");
        ARCH_REQUIRE(n_expert > 0, "afmoe graph: n_expert must be > 0");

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
            const int64_t n_head_il = il < static_cast<int>(head_counts_.size()) ? head_counts_[static_cast<size_t>(il)] : n_head;
            const int64_t gate_w = il < static_cast<int>(gate_widths_.size()) ? gate_widths_[static_cast<size_t>(il)] : 0;

            // attention pre-normalization
            FusionTensor attn_normed = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(attn_normed, "attn_norm", il);

            // self-attention with output gate before output projection
            FusionTensor cur;
            {
                auto qkv = build_qkv(layer, attn_normed, n_embd_head, n_head_il, n_head_kv, il);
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

                FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                                              FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)));
                cb(attn_core, "attn_out", il);

                gate = softplus(gate);
                cb(gate, "attn_gate_softplus", il);
                if (gate_w != 0 && gate_w == n_head_il) {
                    const int64_t n_tokens_g = attn_core.ne_dim(1);
                    attn_core = reshape_3d(attn_core, n_embd_head, n_head_il, n_tokens_g);
                    FusionTensor gate3 = reshape_3d(gate, 1, n_head_il, n_tokens_g);
                    attn_core = mul(attn_core, gate3);
                    attn_core = reshape_2d(attn_core, n_embd_head * n_head_il, n_tokens_g);
                } else {
                    attn_core = mul(attn_core, gate);
                }
                cb(attn_core, "attn_gated", il);

                cur = mul_mat(layer.t("wo"), attn_core); // output projection after gating
                cb(cur, "attn_o_proj", il);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            // FFN pre-normalization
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

void FusionLagunaModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, true);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, false); // raw wire; graph defaults NONE->sigmoid
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    hp.n_expert_shared = 1;
    ml.get_u32("expert_shared_count", hp.n_expert_shared, false);

    hp.n_swa = 0;
    ml.get_u32("attention.sliding_window", hp.n_swa, false);
    if (hp.n_swa > 0) {
        load_swa_pattern(ml, hp, 4, true); // FULL at il%4==0
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    }

    switch (hp.n_layer()) {
        case 40: set_size_label("30B-A3B"); break;
        case 48: set_size_label("118B-A8B"); break;
        case 70: set_size_label("230B-A10B"); break;
        default: set_size_label("unknown"); break;
    }

    // Per-layer head counts + gate widths probed from manifest tensor dims.
    head_counts_.assign(hp.n_layer(), hp.n_head());
    gate_widths_.assign(hp.n_layer(), 0);
    const int64_t head_dim = hp.n_embd_head_k();
    if (manifest_ != nullptr && head_dim > 0) {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            auto qit = manifest_->tensors.find(b + "attn_q.weight");
            if (qit != manifest_->tensors.end() && head_dim > 0) {
                head_counts_[i] = qit->second[1] / head_dim;
            }
            auto git = manifest_->tensors.find(b + "attn_gate.weight");
            if (git != manifest_->tensors.end()) {
                const int64_t gw = git->second[1];
                const int64_t per_head = head_counts_[i];
                const int64_t per_elem = head_dim * head_counts_[i];
                if (gw != per_head && gw != per_elem) {
                    throw std::runtime_error("Laguna: unexpected attention gate width at layer " +
                                             std::to_string(i));
                }
                gate_widths_[i] = gw;
            } else {
                gate_widths_[i] = head_counts_[i]; // upstream fixture fallback: per-head
            }
        }
    }
}

void FusionLagunaModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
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

        // attention pre-normalization
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        // attention projections
        const int64_t n_head_il = i < static_cast<int>(head_counts_.size()) ? head_counts_[static_cast<size_t>(i)] : n_head;
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head_il, n_embd_k_gqa, n_embd_v_gqa, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head_il, n_embd}, kTensorRequired));

        // per-head Q/K normalization
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        // attention output gate (width probed: per-head or per-element)
        const int64_t gate_out = i < static_cast<int>(gate_widths_.size()) && gate_widths_[static_cast<size_t>(i)] > 0
                                     ? gate_widths_[static_cast<size_t>(i)]
                                     : n_head_il;
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, gate_out}, kTensorRequired));

        // FFN pre-normalization
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (moe_layer) {
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : (n_ff / (hp.n_expert_used != 0 ? hp.n_expert_used : 1));
            const int64_t n_ff_shexp = hp.n_ff_shexp > 0 ? static_cast<int64_t>(hp.n_ff_shexp)
                                                           : n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);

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

std::unique_ptr<FusionArchGraphContext> FusionLagunaModel::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    return std::make_unique<FusionLagunaModelGraph>(*this, ubatch, cparams, head_counts_, gate_widths_);
}

} // namespace quant

#undef ARCH_REQUIRE
