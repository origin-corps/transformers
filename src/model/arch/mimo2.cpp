// mimo2.cpp - MiMo2 SWA MoE decoder with value scaling (W7).
//
// Change notice: ported from pinned upstream src/models/mimo2.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionMimo2Model); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; fused or separate QKV views
// with distinct K/V head dims; attention sink logits; optional
// attention-output value scale (attention.value_scale, default 1);
// required per-layer SWA pattern with SWA rope base; dense/MoE FFN
// probed by ffn_gate_inp presence (sigmoid routing, norm-w); C++20.
//
// Scope note: upstream NextN/MTP draft graph is not recorded (trunk
// layers only).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionMimo2ModelGraph final : public FusionArchGraphContext {
public:
    FusionMimo2ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t head_k = hp.n_embd_head_k();
        const int64_t head_v = hp.n_embd_head_v();
        const int64_t n_expert = hp.n_expert;

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k));
        const float v_scale = hp.f_attn_value_scale;

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model().layer(il);

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            const int64_t n_tokens = cur.ne_dim(1);

            FusionTensor q, k, v;
            if (layer.has("wqkv")) {
                FusionTensor qkv = mul_mat(layer.t("wqkv"), cur);
                if (layer.t("wqkv_b").present) {
                    qkv = add(qkv, layer.t("wqkv_b"));
                }
                const int64_t row_k = arch_row_size(qkv.type, head_k);
                const int64_t row_v = arch_row_size(qkv.type, head_v);
                const int64_t row_full = qkv.nb_dim(1);
                const int64_t k_off = row_k * n_head;
                const int64_t v_off = k_off + row_k * n_head_kv;
                q = view_3d(qkv, head_k, n_head, n_tokens, row_k, row_full, 0);
                k = view_3d(qkv, head_k, n_head_kv, n_tokens, row_k, row_full, k_off);
                v = view_3d(qkv, head_v, n_head_kv, n_tokens, row_v, row_full, v_off);
            } else {
                q = reshape_3d(mul_mat(layer.t("wq"), cur), head_k, n_head, n_tokens);
                k = reshape_3d(mul_mat(layer.t("wk"), cur), head_k, n_head_kv, n_tokens);
                v = reshape_3d(mul_mat(layer.t("wv"), cur), head_v, n_head_kv, n_tokens);
            }
            cb(q, "Qcur", il);
            cb(k, "Kcur", il);
            cb(v, "Vcur", il);

            if (hp.has_rope(static_cast<uint32_t>(il))) {
                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
            }

            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                             layer.has("attn_sinks") ? layer.t("attn_sinks") : FusionTensor::absent(),
                             hp.swa_window(static_cast<uint32_t>(il)));
            cb(cur, "attn_out", il);
            if (v_scale != 0.0f && v_scale != 1.0f) {
                cur = scale(cur, v_scale);
                cb(cur, "attn_out_scaled", il);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                cur = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                    layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                    layer.t("ffn_exp_probs_b"), n_expert, hp.n_expert_used,
                                    FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                    FusionGatingFunc::kSigmoid, il);
                cb(cur, "ffn_moe_out", il);
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_up_b"),
                                layer.t("ffn_gate"), layer.t("ffn_gate_b"),
                                layer.t("ffn_down"), layer.t("ffn_down_b"),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }

            cur = add(cur, ffn_inp);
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

void FusionMimo2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    load_swa_pattern(ml, hp, 4, false, true); // required per-layer array
    hp.rope_pattern = hp.is_swa_impl;
    float value_scale = 0.0f;
    if (ml.get_f32("attention.value_scale", value_scale, false) && value_scale != 1.0f) {
        hp.f_attn_value_scale = value_scale;
    }
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    set_size_label(hp.n_layer() == 48 ? "310B-A15B" : "unknown");
}

void FusionMimo2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_k = hp.n_embd_head_k();
    const int64_t head_v = hp.n_embd_head_v();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_v * n_head, n_embd}, kTensorRequired));
        layer.set("attn_sinks", create_tensor(tn("attn_sinks", "weight", i), {n_head}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorNotRequired));
        if (layer.has("ffn_gate_inp")) {
            if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for this MoE arch");
            if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");

            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff / hp.n_expert_used;

            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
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

std::unique_ptr<FusionArchGraphContext> FusionMimo2Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionMimo2ModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
