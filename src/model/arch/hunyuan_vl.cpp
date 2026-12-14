// hunyuan_vl.cpp - Hunyuan-VL text decoder (vision wave).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, hunyuan-vl). Changed:
// Fusion naming (FusionHunyuanVlModel); loaders over
// FusionArchLoader; XDRoPE frequency base scaled by
// alpha^(dim/(dim-2)) when rope.scaling.alpha is recorded; RoPE type
// follows upstream use_mrope() (M-RoPE mode 8 when the first two
// dimension-section slots are positive, else NeoX mode 2); per-head
// Q/K norms applied after RoPE; SwiGLU FFN. Vision tower rows arrive
// through the embedding-input path as upstream. C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionHunyuanVlGraph final : public FusionArchGraphContext {
public:
    FusionHunyuanVlGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("hunyuan-vl graph: head k/v mismatch");
        }
        if (n_embd_head != static_cast<int64_t>(hp.n_rot())) {
            throw std::runtime_error("hunyuan-vl graph: head/rot mismatch");
        }

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model().layer(il);
            const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
            FusionTensor q = build_rope(qkv.q, inp_pos, il);
            FusionTensor k = build_rope(qkv.k, inp_pos, il);
            cb(q, "Qcur", il);
            cb(k, "Kcur", il);
            cb(qkv.v, "Vcur", il);
            k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(k, "Kcur_norm", il);
            q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(q, "Qcur_norm", il);

            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, qkv.v,
                             1.0f / std::sqrt(static_cast<float>(n_embd_head)), il, true);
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

            cur = add(cur, ffn_inp);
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

void FusionHunyuanVlModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    // XDRoPE / NTK-aware scaling of the frequency base.
    float alpha = 0.0f;
    if (ml.get_f32("rope.scaling.alpha", alpha, false) && alpha > 0.0f) {
        const int dim = static_cast<int>(hp.n_embd_head_k());
        if (dim > 2) {
            hp.rope_freq_base_train *=
                std::pow(alpha, static_cast<float>(dim) / static_cast<float>(dim - 2));
        }
    }
    hp.rope_mode = (hp.rope_mrope_sections[0] > 0 && hp.rope_mrope_sections[1] > 0) ? 8 : 2;
    switch (hp.n_embd) {
        case 1024: set_size_label("0.5B"); break;
        case 2048: set_size_label("1.8B"); break;
        case 3072: set_size_label("4B"); break;
        case 4096: set_size_label("7B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionHunyuanVlModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;

    if (hp.n_embd_head_k() != hp.n_embd_head_v()) {
        throw std::runtime_error("hunyuan-vl: head k/v mismatch");
    }
    if (hp.n_embd_head_k() != hp.n_rot()) {
        throw std::runtime_error("hunyuan-vl: head/rot mismatch");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, static_cast<int64_t>(hp.n_embd_head_k()) * hp.n_head(),
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i),
                                      {static_cast<int64_t>(hp.n_embd_head_k()) * hp.n_head(), n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i),
                                               {static_cast<int64_t>(hp.n_embd_head_k())}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i),
                                               {static_cast<int64_t>(hp.n_embd_head_k())}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionHunyuanVlModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionHunyuanVlGraph>(*this, ubatch, cparams);
}

} // namespace quant
