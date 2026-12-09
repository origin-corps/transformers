// step35.cpp - Step35 hybrid SWA MoE decoder (W7).
//
// Change notice: ported from pinned upstream src/models/step35.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionStep35Model); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; optional per-head Q/K RMS
// norms before RoPE; optional per-head sigmoid attention gate before
// output projection; required per-layer SWA pattern; dense/MoE FFN
// probed by ffn_gate_inp presence with optional per-layer swiglu
// clamp on routed experts and plain shared expert; C++20.
//
// Scope note: upstream per-layer partial RoPE dims (n_rot(i), full
// layers halved) are not carried by the common loader, so full-width
// RoPE (rope.dimension_count) is recorded on every layer; NextN/MTP
// trailing blocks are not loaded (trunk layers only).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionStep35ModelGraph final : public FusionArchGraphContext {
public:
    FusionStep35ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_expert = hp.n_expert;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("step35 graph: head k/v mismatch");
        }

        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            FusionTensor inpSA = inpL;
            FusionTensor cur = build_norm(inpL, model().layer(il).t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            const auto& layer = model().layer(il);

            {
                FusionTensor attn_inp = cur;
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                if (layer.has("attn_q_norm")) {
                    q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                    cb(q, "Qcur_normed", il);
                }
                if (layer.has("attn_k_norm")) {
                    k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                    cb(k, "Kcur_normed", il);
                }

                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);

                FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                                                    FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)));
                cb(attn_core, "attn_out", il);

                if (layer.has("wqkv_gate")) {
                    FusionTensor gate = mul_mat(layer.t("wqkv_gate"), attn_inp);
                    cb(gate, "attn_gate", il);
                    gate = sigmoid(gate);
                    cb(gate, "attn_gate_sigmoid", il);
                    const int64_t n_tokens = attn_core.ne_dim(1);
                    FusionTensor core3 = reshape_3d(attn_core, n_embd_head, n_head, n_tokens);
                    FusionTensor gate3 = reshape_3d(gate, 1, n_head, n_tokens);
                    attn_core = reshape_2d(mul(core3, gate3), n_embd_head * n_head, n_tokens);
                    cb(attn_core, "attn_gated", il);
                }

                cur = mul_mat(layer.t("wo"), attn_core);
                cb(cur, "attn_proj", il);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                const float clamp_exp = hp.swiglu_clamp_at(static_cast<uint32_t>(il));
                const bool use_clamp = clamp_exp > 1e-6f;
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), n_expert, hp.n_expert_used,
                                                     use_clamp ? FusionFfnAct::kSwigluClamp : FusionFfnAct::kSilu,
                                                     hp.expert_weights_norm, hp.expert_weights_scale,
                                                     gating, il,
                                                     FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                                                     FusionTensor::absent(), false, 0.0f,
                                                     use_clamp ? clamp_exp : 0.0f);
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

void FusionStep35Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("feed_forward_length_shexp", hp.n_ff_shexp, false);
    uint32_t wire_gating = 0;
    ml.get_u32("expert_gating_func", wire_gating, false);
    if (wire_gating == 0) wire_gating = 2; // upstream: NONE defaults to SIGMOID
    hp.expert_gating_func = wire_gating; // raw wire code; translated at graph build
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    load_swa_pattern(ml, hp, 4, false, true); // required per-layer array

    if (const FusionKvValue* ce = ml.file.find_kv(ml.key("swiglu_clamp_exp"))) {
        if (ce->kind == FusionKvValue::Kind::kArrF32) {
            hp.swiglu_clamp_arr = ce->arr_f32;
        } else if (ce->kind == FusionKvValue::Kind::kF32 || ce->kind == FusionKvValue::Kind::kF64) {
            hp.swiglu_clamp_arr = {static_cast<float>(ce->f64)};
        }
    }
    set_size_label(hp.n_layer() == 45 ? "196B-A11B" : "unknown");
}

void FusionStep35Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_embd_head_v = hp.n_embd_head_v();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorNotRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorNotRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_v * n_head, n_embd}, kTensorRequired));
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_head}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        // Dense vs MoE probed by router tensor presence (upstream rule).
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
            if (hp.n_ff_shexp > 0) {
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, hp.n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {hp.n_ff_shexp, n_embd}, kTensorRequired));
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

std::unique_ptr<FusionArchGraphContext> FusionStep35Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionStep35ModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
