// lfm2moe.cpp - LFM2-MoE hybrid shortconv + attention decoder arch (W4).
//
// Change notice: ported from pinned upstream src/models/lfm2moe.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared base
// src/models/lfm-base.cpp). Changed: Fusion naming (FusionLfm2MoeModel);
// loaders over FusionArchLoader; graph recorded on FusionLfmBase;
// per-layer shortconv vs attention pattern read from optional
// attention.recurrent_layers (u32 array; 1=shortconv 0=attention),
// defaulting to conv-first-3-then-attention every 4th layer;
// shortconv l_cache reads shortconv_l_cache (fallback shortconv.l_cache);
// output norm reads token_embd_norm.weight (upstream LFM2 name);
// per-head Q/K RMS norms before RoPE on attention layers; per-layer
// named conv recurrent state; dense or MoE FFN per leading_dense_block_
// count; output.weight kTensorDuplicated fallback; C++20.
//
// Scope note: upstream interleaved-SWA variant is not in this slice;
// full causal attention on attention layers. Expert gating reads
// expert_gating_func (required) and is translated to the Fusion gating
// enum storage used by FusionLfmBase::build_lfm_moe_ffn; wire code 4
// (sqrt-softplus) has no Fusion IR op and fails loudly at load.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionLfm2MoeModelGraph final : public FusionLfmBase {
public:
    FusionLfm2MoeModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                         const std::vector<bool>& recurrent)
        : FusionLfmBase(model, ubatch, cparams), recurrent_(recurrent) { build(); }

private:
    const std::vector<bool>& recurrent_;

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd = hp.n_embd;
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t conv_size = (hp.n_shortconv_l_cache > 0 ? hp.n_shortconv_l_cache - 1 : 0) * n_embd;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;
        (void) n_seq_tokens;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) throw std::runtime_error("lfm2moe graph: head k/v mismatch");
        if (n_embd_head * n_head != n_embd) throw std::runtime_error("lfm2moe graph: n_embd != n_head * head_dim");
        if (hp.n_embd_k_gqa(0) != hp.n_embd_v_gqa(0)) throw std::runtime_error("lfm2moe graph: k/v gqa mismatch");

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp_recr;
        inp_recr.mctx = &st;

        FusionTensor cur = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor prev_cur = cur;
            const bool is_moe_layer = hp.n_expert != 0 && static_cast<uint32_t>(il) >= hp.n_layer_dense_lead;
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor conv_state = FusionTensor::absent();
            if (is_recr) {
                conv_state = input_tensor("lfm2moe_conv_" + std::to_string(il),
                                          conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
            }
            st.r_layers[static_cast<size_t>(il)] = conv_state;

            cur = build_norm(prev_cur, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "operator_norm", il);

            if (is_recr) {
                cur = build_lfm_shortconv(&st, &inp_recr, cur, il);
            } else {
                // attention block
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);

                cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true);
                cb(cur, "attn_out", il);
            }

            cur = add(prev_cur, cur);

            FusionTensor ffn_normed = build_norm(cur, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_normed, "ffn_norm", il);

            FusionTensor ffn_out = is_moe_layer ? build_lfm_moe_ffn(ffn_normed, il) : build_lfm_dense_ffn(ffn_normed, il);
            cb(ffn_out, "ffn_out", il);

            cur = add(cur, ffn_out);
            cb(cur, "l_out", il);
        }

        FusionTensor result = build_norm(cur, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionLfm2MoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("shortconv_l_cache", hp.n_shortconv_l_cache, false);
    if (hp.n_shortconv_l_cache == 0) {
        ml.get_u32("shortconv.l_cache", hp.n_shortconv_l_cache, false);
    }
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false); // LFM2-MoE
    ml.get_bool("causal_attn", hp.causal_attn, false);
    hp.causal_attn = true; // LFM2 shortconv uses causal conv in this slice
    if (hp.n_shortconv_l_cache == 0) throw std::runtime_error("lfm2moe: shortconv_l_cache must be > 0");
    if (hp.n_shortconv_l_cache == 1) throw std::runtime_error("lfm2moe: shortconv_l_cache must exceed 1");
    // Expert gating is required on LFM2-MoE files; translate wire code
    // to Fusion gating storage (FusionLfmBase casts the field directly).
    {
        uint32_t wire_gating = 0;
        ml.get_u32("expert_gating_func", wire_gating, true);
        if (wire_gating == 4) {
            throw std::runtime_error(
                "lfm2moe: expert gating sqrt-softplus (wire 4) has no Fusion IR op in this slice");
        }
        hp.expert_gating_func = static_cast<uint32_t>(fusion_gating_from_wire(wire_gating));
    }
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    if (hp.n_layer_dense_lead < hp.n_layer() && hp.n_expert == 0) {
        throw std::runtime_error("lfm2moe: expert_count must be > 0 when MoE layers exist");
    }

    recurrent_.assign(hp.n_layer(), false);
    // Per-layer pattern: optional u32 array; 1 = shortconv, 0 = attention.
    if (const FusionKvValue* arr = ml.file.find_kv(ml.key("attention.recurrent_layers"))) {
        if (arr->kind == FusionKvValue::Kind::kArrU32) {
            for (size_t i = 0; i < recurrent_.size(); ++i) {
                if (i < arr->arr_u32.size()) recurrent_[i] = arr->arr_u32[i] != 0;
            }
            set_size_label(hp.n_layer() == 24 ? "8B-A1B" : (hp.n_layer() == 40 ? "24B-A2B" : "unknown"));
            return;
        }
    }
    // Default hybrid pattern: conv, conv, conv, attention (repeating);
    // layer 0 conv. Real LFM2 files carry per-layer n_head_kv arrays.
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        recurrent_[i] = (i % 4) != 3;
    }
    set_size_label(hp.n_layer() == 24 ? "8B-A1B" : (hp.n_layer() == 40 ? "24B-A2B" : "unknown"));
}

void FusionLfm2MoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv(0);
    const int64_t n_embd_head = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_shortconv = hp.n_shortconv_l_cache;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("token_embd_norm", "weight"), {n_embd}, kTensorRequired); // upstream LFM2 name
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    const bool any_moe = hp.n_expert != 0 && hp.n_layer_dense_lead < hp.n_layer();
    if (any_moe) {
        if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for LFM2-MoE");
        if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for LFM2-MoE");
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const bool is_recr = i < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(i)] : false;
        const bool is_moe_layer = hp.n_expert != 0 && static_cast<uint32_t>(i) >= hp.n_layer_dense_lead;

        // FFN (dense or MoE) shared across conv/attention layers
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (is_moe_layer) {
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff; // LFM2-MoE expert_feed_forward_length
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorRequired));
        } else {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        }

        // operator norm (shared name across conv/attention)
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (is_recr) {
            // shortconv.* wire names (upstream LFM2)
            layer.set("shortconv_conv", create_tensor(tn("shortconv.conv", "weight", i), {n_shortconv, n_embd}, kTensorRequired));
            layer.set("shortconv_in_proj", create_tensor(tn("shortconv.in_proj", "weight", i), {n_embd, 3 * n_embd}, kTensorRequired));
            layer.set("shortconv_out_proj", create_tensor(tn("shortconv.out_proj", "weight", i), {n_embd, n_embd}, kTensorRequired));
        } else {
            // attention layers
            create_qkv_tensors(layer, i, n_embd, n_embd, n_embd_head * n_head_kv, n_embd_head * n_head_kv, kTensorRequired);
            layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head}, kTensorRequired));
            layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head}, kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionLfm2MoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    return std::make_unique<FusionLfm2MoeModelGraph>(*this, ubatch, cparams, recurrent_);
}

} // namespace quant
