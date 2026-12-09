// bitnet.cpp - BitNet dense decoder with sub-norms (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, bitnet). Changed:
// Fusion naming (FusionBitnetModel); loaders over FusionArchLoader;
// direct graph (not the shared backbone): attention core is normalized
// by attn_sub_norm before the output projection, and the SwiGLU
// activation is normalized by ffn_sub_norm before the down projection;
// lm_head tied to the token embedding; C++20.

#include <quant/arch_models.h>

#include <cmath>

namespace quant {
namespace {

class FusionBitnetModelGraph final : public FusionArchGraphContext {
public:
    FusionBitnetModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        const auto& hp = model.hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head_dim = hp.n_embd_head_k();
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_head_dim));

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
            cur = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, qkv.v, kq_scale, il, true);
            cur = build_norm(cur, layer.t("attn_sub_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_sub_norm", il);
            cur = mul_mat(layer.t("wo"), cur);
            if (layer.t("wo_b").present) {
                cur = add(cur, layer.t("wo_b"));
            }
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
            }
            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            FusionTensor gate = mul_mat(layer.t("ffn_gate"), cur);
            FusionTensor up = mul_mat(layer.t("ffn_up"), cur);
            cur = mul(silu(gate), up);
            cb(cur, "ffn_sub_out", il);
            cur = build_norm(cur, layer.t("ffn_sub_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_sub_norm", il);
            cur = mul_mat(layer.t("ffn_down"), cur);
            cb(cur, "ffn_down", il);
            cur = add(cur, ffn_inp);
            cb(cur, "l_out", il);
            cur = build_cvec(cur, il);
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

void FusionBitnetModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    switch (hp.n_layer()) {
        case 26: set_size_label("3B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionBitnetModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    // Tied lm_head: the pinned graph multiplies by tok_embd directly.
    output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_sub_norm", create_tensor(tn("attn_sub_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_sub_norm", create_tensor(tn("ffn_sub_norm", "weight", i), {n_ff}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionBitnetModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionBitnetModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
