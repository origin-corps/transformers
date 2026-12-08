// granite_hybrid.cpp - Granite hybrid Mamba2 + attention decoder (W4).
//
// Change notice: ported from pinned upstream src/models/granite-hybrid.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared builder
// src/models/mamba-base.cpp). Changed: Fusion naming
// (FusionGraniteHybridModel); loaders over FusionArchLoader; graph
// recorded on FusionMambaBase; per-layer Mamba2 vs attention pattern
// from optional attention.recurrent_layers (fallback: manifest ssm_in
// probe); Granite scales (embedding_scale on the embedding output,
// residual_scale applied to branch and FFN outputs before residual
// adds, logit_scale dividing logits, attention.scale as kq scale);
// rope.scaling.finetuned switches RoPE on attention layers (default
// true); whole-file dense or MoE FFN (expert width = n_ff, softmax,
// norm-w) with optional plain shared expert (feed_forward_length_
// shexp); named per-layer conv/SSM recurrent states
// (granitehybrid_conv_N / granitehybrid_ssm_N); C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionGraniteHybridModelGraph final : public FusionMambaBase {
public:
    FusionGraniteHybridModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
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
        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t d_inner = hp.ssm_d_inner;
        const int64_t d_state = hp.ssm_d_state;
        const int64_t n_group = hp.ssm_n_group;
        const int64_t conv_dim = d_inner + 2 * n_group * d_state;
        const int64_t conv_len = d_conv > 0 ? d_conv - 1 : 0;
        const int64_t conv_size = conv_len * conv_dim;
        const int64_t ssm_size = d_state * d_inner;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("granitehybrid graph: head k/v mismatch");
        }

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        if (hp.f_embedding_scale != 0.0f) {
            inpL = scale(inpL, hp.f_embedding_scale);
        }
        FusionTensor inp_pos = (hp.rope_enabled ? build_inp_pos() : FusionTensor::absent());
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        const float kq_scale = hp.f_attention_scale == 0.0f
                                   ? 1.0f / std::sqrt(static_cast<float>(n_embd_head))
                                   : hp.f_attention_scale;

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            if (is_recr) {
                FusionTensor conv_state = input_tensor("granitehybrid_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("granitehybrid_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_mamba2_layer(&inp, cur, ubatch_, il);
            } else {
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;
                if (hp.rope_enabled) {
                    q = build_rope(q, inp_pos, il);
                    k = build_rope(k, inp_pos, il);
                }
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);
                cur = build_attn(layer.t("wo"), layer.t("wo_b"), q, k, v, kq_scale, il, true);
                cb(cur, "attn_out", il);
            }

            // Granite residual scaling on the branch output
            if (hp.f_residual_scale != 0.0f) {
                cur = scale(cur, hp.f_residual_scale);
            }
            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     FusionTensor::absent(), hp.n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                                     FusionGatingFunc::kSoftmax, il);
                cb(moe_out, "ffn_moe_out", il);
                if (layer.has("ffn_gate_shexp")) {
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
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_up_b"),
                                layer.t("ffn_gate"), layer.t("ffn_gate_b"),
                                layer.t("ffn_down"), layer.t("ffn_down_b"),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }

            if (hp.f_residual_scale != 0.0f) {
                cur = scale(cur, hp.f_residual_scale);
            }
            cur = add(cur, ffn_inp);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        if (hp.f_logit_scale != 0.0f) {
            result = scale(result, 1.0f / hp.f_logit_scale);
        }
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionGraniteHybridModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("logit_scale", hp.f_logit_scale, false);
    ml.get_f32("residual_scale", hp.f_residual_scale, false);
    ml.get_f32("embedding_scale", hp.f_embedding_scale, false);
    ml.get_f32("attention.scale", hp.f_attention_scale, false);

    bool rope_finetuned = true;
    ml.get_bool("rope.scaling.finetuned", rope_finetuned, false);
    hp.rope_enabled = rope_finetuned;

    switch (hp.n_embd) {
        case 768: set_size_label("350M"); break;
        case 1536: set_size_label(hp.n_ff == 512 ? "7B-A1B" : "1B"); break;
        case 2048:
        case 2560: set_size_label("3B"); break;
        case 4096: set_size_label("32B-A9B"); break;
        default: set_size_label("unknown"); break;
    }

    recurrent_.assign(hp.n_layer(), false);
    if (const FusionKvValue* arr = ml.file.find_kv(ml.key("attention.recurrent_layers"))) {
        if (arr->kind == FusionKvValue::Kind::kArrU32) {
            for (size_t i = 0; i < recurrent_.size(); ++i) {
                if (i < arr->arr_u32.size()) recurrent_[i] = arr->arr_u32[i] != 0;
            }
            return;
        }
    }
    if (manifest_ != nullptr) {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = manifest_->tensors.count(tn("ssm_in", "weight", static_cast<int>(i))) != 0;
        }
    }
}

void FusionGraniteHybridModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t n_ssm_head = hp.ssm_dt_rank;
    const int64_t n_group = hp.ssm_n_group;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_ssm_head;

    if (2 * n_embd != d_inner) throw std::runtime_error("granitehybrid: only an expansion factor of 2 is supported");
    if (d_conv == 0 || d_inner == 0 || d_state == 0 || n_ssm_head == 0 || n_group == 0) {
        throw std::runtime_error("granitehybrid: ssm.conv_kernel/inner_size/state_size/time_step_rank/group_count must be > 0");
    }
    if (n_expert > 0 && hp.n_expert_used == 0) {
        throw std::runtime_error("granitehybrid: n_expert_used must be > 0 for MoE files");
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
            layer.set("ssm_in", create_tensor(tn("ssm_in", "weight", i), {n_embd, d_in_proj}, kTensorRequired));
            layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i), {d_conv, conv_dim}, kTensorRequired));
            layer.set("ssm_conv1d_b", create_tensor(tn("ssm_conv1d", "bias", i), {conv_dim}, kTensorNotRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {n_ssm_head}, kTensorRequired));
            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {1, n_ssm_head}, kTensorRequired));
            layer.set("ssm_d", create_tensor(tn("ssm_d", "", i), {1, n_ssm_head}, kTensorRequired));
            layer.set("ssm_norm", create_tensor(tn("ssm_norm", "weight", i), {d_inner / n_group, n_group}, kTensorRequired));
            layer.set("ssm_out", create_tensor(tn("ssm_out", "weight", i), {d_inner, n_embd}, kTensorRequired));
        } else {
            create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                               static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                               static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
            layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        }

        // Whole-file dense or MoE FFN (upstream rule: n_expert > 0)
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (n_expert > 0) {
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorRequired));
            if (hp.n_ff_shexp > 0) {
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {hp.n_ff_shexp, n_embd}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
            }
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

std::unique_ptr<FusionArchGraphContext> FusionGraniteHybridModel::build_arch_graph(FusionUbatch ubatch,
                                                                                   FusionArchCparams cparams) const {
    return std::make_unique<FusionGraniteHybridModelGraph>(*this, ubatch, cparams, recurrent_);
}

} // namespace quant
