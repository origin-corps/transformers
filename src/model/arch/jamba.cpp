// jamba.cpp - Jamba hybrid Mamba1 + attention decoder arch (W4).
//
// Change notice: ported from pinned upstream src/models/jamba.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared builder
// src/models/mamba-base.cpp). Changed: Fusion naming (FusionJambaModel);
// loaders over FusionArchLoader; graph recorded on FusionMambaBase;
// per-layer Mamba1 vs attention pattern from optional
// attention.recurrent_layers (u32 array), falling back to probing the
// manifest tensor table for blk.<il>.ssm_in.weight; attention layers
// apply NO RoPE; per-layer dense vs MoE FFN probed by ffn_gate_inp
// presence (expert width = feed_forward_length); Mamba1 branch carries
// ssm_dt_norm/ssm_b_norm/ssm_c_norm RMS norms; expansion factor 2
// enforced (2*n_embd == ssm.inner_size); named per-layer conv/SSM
// recurrent states (jamba_conv_N / jamba_ssm_N); C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionJambaModelGraph final : public FusionMambaBase {
public:
    FusionJambaModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                          const std::vector<bool>& recurrent)
        : FusionMambaBase(model, ubatch, cparams), recurrent_(recurrent) { build(); }

private:
    const std::vector<bool>& recurrent_;

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t conv_len = hp.ssm_d_conv > 0 ? static_cast<int64_t>(hp.ssm_d_conv) - 1 : 0;
        const int64_t conv_size = conv_len * static_cast<int64_t>(hp.ssm_d_inner);
        const int64_t ssm_size = static_cast<int64_t>(hp.ssm_d_state) * static_cast<int64_t>(hp.ssm_d_inner);

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            if (is_recr) {
                FusionTensor conv_state = input_tensor("jamba_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("jamba_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_mamba_layer(&inp, cur, ubatch_, il);
            } else {
                // Attention (no RoPE in Jamba)
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                cb(qkv.q, "Qcur", il);
                cb(qkv.k, "Kcur", il);
                cb(qkv.v, "Vcur", il);
                cur = build_attn(layer.t("wo"), FusionTensor::absent(), qkv.q, qkv.k, qkv.v, kq_scale, il, true);
                cb(cur, "attn_out", il);
            }

            FusionTensor ffn_inp = add(inpL, cur);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                cur = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                    layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                    FusionTensor::absent(), hp.n_expert, hp.n_expert_used,
                                    FusionFfnAct::kSilu, false, hp.expert_weights_scale,
                                    FusionGatingFunc::kSoftmax, il);
                cb(cur, "ffn_moe_out", il);
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }

            cur = add(ffn_inp, cur);
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionJambaModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    set_size_label("unknown");

    recurrent_.assign(hp.n_layer(), false);
    if (const FusionKvValue* arr = ml.file.find_kv(ml.key("attention.recurrent_layers"))) {
        if (arr->kind == FusionKvValue::Kind::kArrU32) {
            for (size_t i = 0; i < recurrent_.size(); ++i) {
                if (i < arr->arr_u32.size()) recurrent_[i] = arr->arr_u32[i] != 0;
            }
            return;
        }
    }
    // Fallback: probe the manifest tensor table (Mamba layers carry ssm_in).
    if (manifest_ != nullptr) {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = manifest_->tensors.count(tn("ssm_in", "weight", static_cast<int>(i))) != 0;
        }
    }
}

void FusionJambaModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head_kv = hp.n_head_kv(0);

    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t dt_rank = hp.ssm_dt_rank;

    if (2 * n_embd != d_inner) throw std::runtime_error("jamba: only an expansion factor of 2 is supported");
    if (d_conv == 0 || d_inner == 0 || d_state == 0 || dt_rank == 0) {
        throw std::runtime_error("jamba: ssm.conv_kernel/inner_size/state_size/time_step_rank must be > 0");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const bool is_recr = i < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(i)] : false;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (is_recr) {
            layer.set("ssm_in", create_tensor(tn("ssm_in", "weight", i), {n_embd, 2 * d_inner}, kTensorRequired));
            layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i), {d_conv, d_inner}, kTensorRequired));
            layer.set("ssm_conv1d_b", create_tensor(tn("ssm_conv1d", "bias", i), {d_inner}, kTensorRequired));
            layer.set("ssm_x", create_tensor(tn("ssm_x", "weight", i), {d_inner, dt_rank + 2 * d_state}, kTensorRequired));
            layer.set("ssm_dt_norm", create_tensor(tn("ssm_dt_norm", "weight", i), {dt_rank}, kTensorRequired));
            layer.set("ssm_dt", create_tensor(tn("ssm_dt", "weight", i), {dt_rank, d_inner}, kTensorRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {d_inner}, kTensorRequired));
            layer.set("ssm_b_norm", create_tensor(tn("ssm_b_norm", "weight", i), {d_state}, kTensorRequired));
            layer.set("ssm_c_norm", create_tensor(tn("ssm_c_norm", "weight", i), {d_state}, kTensorRequired));
            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {d_state, d_inner}, kTensorRequired));
            layer.set("ssm_d", create_tensor(tn("ssm_d", "", i), {d_inner}, kTensorRequired));
            layer.set("ssm_out", create_tensor(tn("ssm_out", "weight", i), {d_inner, n_embd}, kTensorRequired));
        } else {
            create_qkv_tensors(layer, i, n_embd, n_embd,
                               static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))),
                               static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        }
        (void) n_head_kv;

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        // Dense vs MoE FFN probed by router tensor presence (upstream rule).
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, hp.n_expert}, kTensorNotRequired));
        if (layer.has("ffn_gate_inp")) {
            if (hp.n_expert == 0) throw std::runtime_error("jamba: n_expert must be > 0 for MoE layers");
            if (hp.n_expert_used == 0) throw std::runtime_error("jamba: n_expert_used must be > 0 for MoE layers");
            const int64_t n_ff = hp.n_ff; // upstream expert width is n_ff for Jamba
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff, hp.n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff, n_embd, hp.n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff, hp.n_expert}, kTensorRequired));
        } else {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, hp.n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {hp.n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, hp.n_ff}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionJambaModel::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    return std::make_unique<FusionJambaModelGraph>(*this, ubatch, cparams, recurrent_);
}

} // namespace quant
