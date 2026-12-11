// k2_horizon.cpp - K2 Horizon decoder with MoVA routed values (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, k2-horizon).
// Changed: Fusion naming (FusionK2HorizonModel); loaders over
// FusionArchLoader; graph recorded directly (shared backbone has no
// group-norm/MoVA form): group-RMS norms over n_norm_groups slices,
// optional per-head Q/K norms (flat file weights reshaped to
// [head_dim, n_head]), optional softplus output gate before o-proj,
// dense-lead then MoE + plain shared expert, and MoVA routed values
// on MoE layers (router probs gathered by biased-score argsort ids,
// silu value experts via raw mul_mat_id, weighted sum over used
// experts). moe_every_n_layers is recorded but upstream layer
// selection uses leading_dense_block_count only; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace quant {
namespace {

class FusionK2HorizonModelGraph final : public FusionArchGraphContext {
public:
    FusionK2HorizonModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        build();
    }

private:
    // RMS norm over n_groups equal slices of dim 0, then full-width weight.
    FusionTensor group_rms_norm(FusionTensor cur, FusionTensor w) {
        const auto& hp = model().hparams();
        const int64_t groups = hp.n_norm_groups;
        const int64_t dim0 = cur.ne_dim(0);
        const int64_t tokens = cur.ne_dim(1);
        if (groups <= 0 || dim0 % groups != 0) {
            throw std::runtime_error("k2-horizon graph: bad group norm slice count");
        }
        FusionTensor x = reshape_3d(cur, dim0 / groups, groups, tokens);
        x = rms_norm(x, hp.f_norm_rms_eps);
        x = reshape_2d(x, dim0, tokens);
        return w.present ? mul(x, w) : x;
    }

    // MoVA: route each token to n_value_expert_used value experts,
    // V = sum_k w_k * silu(W_k x) (weights from unbiased probs;
    // optional bias affects selection only).
    FusionTensor build_routed_value(const FusionArchLayer& layer, FusionTensor cur, int il) {
        const auto& hp = model().hparams();
        const int64_t n_values = hp.n_value_expert;
        const int64_t n_used = hp.n_value_expert_used;
        const int64_t tokens = cur.ne_dim(1);

        FusionTensor logits = build_lora_mm(layer.t("attn_v_gate"), cur);
        FusionTensor probs;
        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);
        if (gating == FusionGatingFunc::kSoftmax) {
            probs = softmax(logits);
        } else if (gating == FusionGatingFunc::kSigmoid) {
            probs = sigmoid(logits);
        } else {
            throw std::runtime_error("k2-horizon graph: unsupported value-router gating function");
        }

        FusionTensor selection = probs;
        if (layer.has("attn_v_gate_b")) {
            selection = add(probs, layer.t("attn_v_gate_b"));
            cb(selection, "v_moe_probs_biased", il);
        }
        FusionTensor ids = argsort_top_k(selection, n_used);
        FusionTensor weights = get_rows(reshape_3d(probs, 1, n_values, tokens), ids); // [1, used, tokens]
        if (hp.expert_weights_norm) {
            FusionTensor w2 = reshape_2d(weights, n_used, tokens);
            FusionTensor sum = clamp(sum_rows(w2), 6.103515625e-5f, std::numeric_limits<float>::infinity());
            weights = reshape_3d(div(w2, sum), 1, n_used, tokens);
            cb(weights, "v_moe_weights_norm", il);
        }
        if (hp.expert_weights_scale != 0.0f && hp.expert_weights_scale != 1.0f) {
            weights = scale(weights, hp.expert_weights_scale);
        }
        cb(weights, "v_moe_weights", il);

        FusionTensor values = silu(mul_mat_id(layer.t("attn_v_exps"), reshape_3d(cur, cur.ne_dim(0), 1, tokens), ids));
        values = mul(values, weights);
        cb(values, "v_moe_weighted", il);

        FusionTensor out = FusionTensor::absent();
        for (int64_t i = 0; i < n_used; ++i) {
            FusionTensor view = view_3d(values, values.ne_dim(0), 1, tokens, values.nb_dim(1),
                                        values.nb_dim(2), i * values.nb_dim(1));
            out = out.present ? add(out, view) : view;
        }
        if (n_used == 1) {
            out = cont(out);
        }
        cb(out, "Vcur_routed", il);
        return out;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t head = hp.n_embd_head_k();
        const int64_t n_head = hp.n_head();
        const int64_t n_kv = hp.n_head_kv(0);
        const int64_t tokens = n_tokens();
        if (hp.n_embd_head_k() != hp.n_embd_head_v()) {
            throw std::runtime_error("k2-horizon graph: requires equal k/v head sizes");
        }
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();

        for (int il = 0; il < n_layer; ++il) {
            if (il < static_cast<int>(t_layer_inp.size())) {
                t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            }
            const auto& layer = model().layer(il);
            const bool is_moe = hp.n_expert > 0 && static_cast<uint32_t>(il) >= hp.n_layer_dense_lead;
            const bool is_mova = is_moe && hp.n_value_expert > 0;

            FusionTensor inpSA = inpL;
            FusionTensor cur = group_rms_norm(inpL, layer.t("attn_norm"));
            cb(cur, "attn_norm", il);
            FusionTensor attn_inp = cur;

            FusionTensor Qcur = reshape_3d(build_lora_mm(layer.t("wq"), cur), head, n_head, tokens);
            FusionTensor Kcur = reshape_3d(build_lora_mm(layer.t("wk"), cur), head, n_kv, tokens);
            FusionTensor Vcur = is_mova ? build_routed_value(layer, cur, il)
                                        : build_lora_mm(layer.t("wv"), cur);
            Vcur = reshape_3d(Vcur, head, n_kv, tokens);

            if (layer.has("attn_q_norm")) {
                FusionTensor w = reshape_2d(layer.t("attn_q_norm"), head, n_head);
                Qcur = build_norm(Qcur, w, FusionTensor::absent(), FusionNormType::kRms, il);
            }
            if (layer.has("attn_k_norm")) {
                FusionTensor w = reshape_2d(layer.t("attn_k_norm"), head, n_kv);
                Kcur = build_norm(Kcur, w, FusionTensor::absent(), FusionNormType::kRms, il);
            }

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            const bool gated = layer.has("wqkv_gate");
            if (!gated) {
                cur = build_attn(layer.t("wo"), FusionTensor::absent(), Qcur, Kcur, Vcur, kq_scale, il, true);
            } else {
                cur = build_attn(FusionTensor::absent(), FusionTensor::absent(), Qcur, Kcur, Vcur, kq_scale, il, true);
                // Softplus output gate with beta = ln(2): log2(1 + 2^x).
                constexpr float ln2 = 0.6931471805599453f;
                FusionTensor gate = scale(build_lora_mm(layer.t("wqkv_gate"), attn_inp), ln2);
                gate = scale(softplus(gate), 1.4426950408889634f);
                cur = mul(cur, gate);
                cur = build_lora_mm(layer.t("wo"), cur);
            }
            cb(cur, "attn_out", il);

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);
            cur = group_rms_norm(ffn_inp, layer.t("ffn_norm"));
            cb(cur, "ffn_norm", il);

            if (is_moe) {
                const auto absent = FusionTensor::absent();
                FusionTensor moe_out = build_moe_ffn(
                    cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"), layer.t("ffn_gate_exps"),
                    layer.t("ffn_down_exps"), layer.t("exp_probs_b"), hp.n_expert, hp.n_expert_used,
                    FusionFfnAct::kSilu, hp.expert_weights_norm, hp.expert_weights_scale,
                    fusion_gating_from_wire(hp.expert_gating_func), il);
                if (layer.has("ffn_gate_shexp")) {
                    FusionTensor shexp = build_ffn(cur, layer.t("ffn_up_shexp"), absent,
                                                   layer.t("ffn_gate_shexp"), absent,
                                                   layer.t("ffn_down_shexp"), absent, FusionFfnAct::kSilu, il);
                    cur = add(moe_out, shexp);
                } else {
                    cur = moe_out;
                }
            } else {
                cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                                FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
            }
            cb(cur, "ffn_out", il);
            cur = add(cur, ffn_inp);
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = group_rms_norm(inpL, model().output_norm());
        cb(cur, "result_norm", -1);
        t_embd = cur;
        t_logits = build_lora_mm(model().output(), cur);
        cb(t_logits, "result_output", -1);
    }
};

} // namespace

void FusionK2HorizonModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.group_norm_groups", hp.n_norm_groups, false);
    if (hp.n_norm_groups == 0) {
        hp.n_norm_groups = 1;
    }
    if (hp.n_expert > 0) {
        ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
        ml.get_u32("moe_every_n_layers", hp.moe_every_n_layers, false);
        ml.get_u32("expert_shared_count", hp.n_expert_shared, false);
        ml.get_u32("expert_shared_feed_forward_length", hp.n_ff_shexp, false);
        ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
        ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
        ml.get_u32("expert_gating_func", hp.expert_gating_func, false);
        if (hp.expert_gating_func == 0) {
            hp.expert_gating_func = 2; // NONE -> SIGMOID wire (upstream remap)
        }
        // expert_feed_forward_length array is read by the generic loader.
    }
    ml.get_u32("attention.value_expert_count", hp.n_value_expert, false);
    ml.get_u32("attention.value_expert_used_count", hp.n_value_expert_used, false);
    if (hp.n_value_expert > 0) {
        if (hp.n_value_expert_used == 0 || hp.n_value_expert_used > hp.n_value_expert) {
            throw std::runtime_error("k2-horizon: value_expert_used_count must be in (0, value_expert_count]");
        }
    } else if (hp.n_value_expert_used != 0) {
        throw std::runtime_error("k2-horizon: value_expert_used_count requires value_expert_count > 0");
    }
    switch (hp.n_layer()) {
        case 28: set_size_label("1B"); break;
        case 36:
            if (hp.n_embd == 2560) set_size_label("4B");
            else if (hp.n_embd == 4096) set_size_label("7B");
            else set_size_label("unknown");
            break;
        case 48: set_size_label("36B"); break;
        case 64: set_size_label("32B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionK2HorizonModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t head_k = hp.n_embd_head_k();
    const int64_t head_v = hp.n_embd_head_v();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        const uint32_t il = static_cast<uint32_t>(i);
        auto& layer = layers_.at(static_cast<size_t>(i));
        const bool is_moe = n_expert > 0 && il >= hp.n_layer_dense_lead;
        const bool is_mova = is_moe && hp.n_value_expert > 0;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("wq", create_tensor(tn("attn_q", "weight", i), {n_embd, head_k * n_head}, kTensorRequired));
        layer.set("wk", create_tensor(tn("attn_k", "weight", i), {n_embd, head_k * n_head_kv}, kTensorRequired));
        // Flat per-head norm weights (upstream ALLOW_RESHAPE to [head, n_head]).
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {head_k * n_head},
                                               kTensorNotRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {head_k * n_head_kv},
                                               kTensorNotRequired));
        if (is_mova) {
            layer.set("attn_v_gate", create_tensor(tn("attn_v_gate", "weight", i),
                                                   {n_embd, static_cast<int64_t>(hp.n_value_expert)},
                                                   kTensorRequired));
            layer.set("attn_v_gate_b", create_tensor(tn("attn_v_gate", "bias", i),
                                                     {static_cast<int64_t>(hp.n_value_expert)},
                                                     kTensorNotRequired));
            layer.set("attn_v_exps", create_tensor(tn("attn_v_exps", "weight", i),
                                                   {n_embd, head_v * n_head_kv,
                                                    static_cast<int64_t>(hp.n_value_expert)},
                                                   kTensorRequired));
        } else {
            layer.set("wv", create_tensor(tn("attn_v", "weight", i), {n_embd, head_v * n_head_kv},
                                          kTensorRequired));
        }
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_v * n_head, n_embd},
                                      kTensorRequired));
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, head_v * n_head},
                                             kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (is_moe) {
            uint32_t n_ff_exp_u = 0;
            if (!hp.ff_exp_at(il, n_ff_exp_u) || n_ff_exp_u == 0) {
                throw std::runtime_error("k2-horizon: MoE layer requires expert_feed_forward_length");
            }
            const int64_t n_ff_exp = n_ff_exp_u;
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                    kTensorRequired));
            layer.set("exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert},
                                                   kTensorNotRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                                  {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                     {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                     {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            if (hp.n_expert_shared > 0) {
                const int64_t n_ff_shexp = hp.n_ff_shexp > 0
                    ? static_cast<int64_t>(hp.n_ff_shexp)
                    : n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i),
                                                        {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i),
                                                          {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i),
                                                          {n_ff_shexp, n_embd}, kTensorRequired));
            }
        } else {
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionK2HorizonModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionK2HorizonModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
