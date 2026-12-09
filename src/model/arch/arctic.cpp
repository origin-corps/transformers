// arctic.cpp - Arctic hybrid dense+MoE decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, arctic). Changed:
// Fusion naming (FusionArcticModel); loaders over FusionArchLoader;
// direct graph (not the shared backbone): every block runs a dense
// SwiGLU FFN (width n_embd) and a routed MoE branch reading the
// layer input; outputs sum with the residual stream; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionArcticModelGraph final : public FusionArchGraphContext {
public:
    FusionArcticModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        const auto& hp = model.hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head_dim = hp.n_embd_head_k();
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_head_dim));

        if (hp.n_expert == 0 || hp.n_expert_used == 0) {
            throw std::runtime_error("arctic graph: n_expert/n_expert_used must be > 0");
        }

        FusionTensor inpL = build_inp_embd(model.tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model.layer(il);

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(),
                                          FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            auto qkv = build_qkv(layer, cur, n_head_dim, hp.n_head(), hp.n_head_kv(static_cast<uint32_t>(il)), il);
            FusionTensor q = build_rope(qkv.q, inp_pos, il);
            FusionTensor k = build_rope(qkv.k, inp_pos, il);
            cb(q, "Qcur", il);
            cb(k, "Kcur", il);
            cb(qkv.v, "Vcur", il);
            cur = build_attn(layer.t("wo"), layer.t("wo_b"), q, k, qkv.v, kq_scale, il, true);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
            }
            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                            FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                            FusionFfnAct::kSilu, il);
            cb(cur, "ffn_out", il);
            FusionTensor ffn_out = add(cur, ffn_inp);
            cb(ffn_out, "ffn_out", il);

            FusionTensor moe_in = build_norm(inpSA, layer.t("ffn_norm_exps"), FusionTensor::absent(),
                                             FusionNormType::kRms, il);
            cb(moe_in, "ffn_norm_exps", il);
            FusionTensor moe_out = build_moe_ffn(moe_in, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                 layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                 FusionTensor::absent(), hp.n_expert, hp.n_expert_used,
                                                 FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                                 FusionGatingFunc::kSoftmax, il);
            cb(moe_out, "ffn_moe_out", il);
            cur = add(moe_out, ffn_out);
            cb(cur, "ffn_out", il);
            cur = build_cvec(cur, il);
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

void FusionArcticModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    if (hp.n_expert == 128) {
        switch (hp.n_layer()) {
            case 35: set_size_label("10B-128x3-66B"); break;
            default: set_size_label("unknown"); break;
        }
    } else {
        set_size_label("unknown");
    }
}

void FusionArcticModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t n_embd_head = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) throw std::runtime_error("arctic: n_expert must be > 0");
    if (hp.n_expert_used == 0) throw std::runtime_error("arctic: n_expert_used must be > 0");

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd, n_embd_head * n_head_kv, n_embd_head * n_head_kv,
                           kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                kTensorRequired));
        layer.set("ffn_norm_exps", create_tensor(tn("ffn_norm_exps", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff, n_expert},
                                                 kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff, n_embd, n_expert},
                                                 kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff, n_expert},
                                               kTensorRequired));
    }
    (void) n_head;
}

std::unique_ptr<FusionArchGraphContext> FusionArcticModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionArcticModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
