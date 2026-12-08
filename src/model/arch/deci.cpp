// deci.cpp - Deci decoder with per-layer attention/FFN shapes (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, deci). Changed:
// Fusion naming (FusionDeciModel); loaders over FusionArchLoader;
// direct graph (not the shared backbone) because layers may be
// attention-free, linear-attention, or FFN-free per metadata arrays;
// per-layer head/ff shapes come from attention.head_count[_kv] and
// feed_forward_length arrays (scalar fallbacks in the common loader);
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionDeciModelGraph final : public FusionArchGraphContext {
public:
    FusionDeciModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        const auto& hp = model.hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head_dim = hp.n_embd_head_k();
        const float kq_scale = hp.f_attention_scale == 0.0f
                                   ? 1.0f / std::sqrt(static_cast<float>(n_head_dim))
                                   : hp.f_attention_scale;

        FusionTensor inpL = build_inp_embd(model.tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model.layer(il);
            const uint32_t il_u = static_cast<uint32_t>(il);
            const int64_t n_head_i = hp.n_head_at(il_u);
            const int64_t n_head_kv_i = hp.n_head_kv_at(il_u);
            const int64_t n_ff_i = hp.n_ff_at(il_u);

            FusionTensor cur;
            if (n_head_i == 0) {
                cur = inpL;
            } else {
                cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(cur, "attn_norm", il);
            }
            if (n_head_i > 0 && n_head_kv_i == 0) {
                cur = build_lora_mm(layer.t("wo"), cur);
                cb(cur, "wo", il);
            } else if (n_head_i > 0) {
                auto qkv = build_qkv(layer, cur, n_head_dim, n_head_i, n_head_kv_i, il);
                FusionTensor q = build_rope(qkv.q, inp_pos, il);
                FusionTensor k = build_rope(qkv.k, inp_pos, il);
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(qkv.v, "Vcur", il);
                cur = build_attn(layer.t("wo"), layer.t("wo_b"), q, k, qkv.v, kq_scale, il, true,
                                 FusionTensor::absent(), hp.swa_window(il_u), hp.f_attn_logit_softcapping,
                                 0.0f);
                cb(cur, "attn_out", il);
            }
            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
            }
            if (n_ff_i == 0) {
                continue;
            }
            FusionTensor ffn_inp = cur;
            if (n_head_i > 0) {
                ffn_inp = add(cur, inpSA);
                cb(ffn_inp, "ffn_inp", il);
            }
            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            cur = build_ffn(cur, layer.t("ffn_up"), layer.t("ffn_up_b"), layer.t("ffn_gate"),
                            layer.t("ffn_gate_b"), layer.t("ffn_down"), layer.t("ffn_down_b"),
                            FusionFfnAct::kSilu, il);
            cb(cur, "ffn_out", il);
            cur = add(cur, ffn_inp);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = build_norm(inpL, model.output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;
        cur = build_lora_mm(model.output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionDeciModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    switch (hp.n_layer()) {
        case 32: set_size_label("7B"); break;
        case 80: set_size_label("70B"); break;
        case 162: set_size_label("405B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionDeciModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_embd_head_v = hp.n_embd_head_v();
    const int64_t n_rot = hp.n_rot();

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);
        const int64_t n_head_i = hp.n_head_at(il);
        const int64_t n_head_kv_i = hp.n_head_kv_at(il);
        const int64_t n_ff_i = hp.n_ff_at(il);

        if (n_head_i > 0 && n_head_kv_i == 0) {
            layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        } else if (n_head_i > 0) {
            layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
            create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head_i,
                               n_embd_head_k * n_head_kv_i, n_embd_head_v * n_head_kv_i, kTensorRequired);
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head_i, n_embd},
                                          kTensorRequired));
        }
        if (n_head_i > 0) {
            layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        }

        if (hp.rope_scaling_type_train == FusionArchHyperparams::kRopeScalingLongrope) {
            layer.set("rope_long", create_tensor(tn("rope_factors_long", "weight", i), {n_rot / 2},
                                                 kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
            layer.set("rope_short", create_tensor(tn("rope_factors_short", "weight", i), {n_rot / 2},
                                                  kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        } else {
            layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {n_rot / 2},
                                                  kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        }

        if (n_ff_i > 0) {
            layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff_i}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff_i, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff_i}, kTensorRequired));
            layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff_i}, kTensorNotRequired));
            layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
            layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff_i}, kTensorNotRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionDeciModel::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    return std::make_unique<FusionDeciModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
