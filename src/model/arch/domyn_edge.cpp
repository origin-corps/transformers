// domyn_edge.cpp - Domyn Edge dense decoder with sliding-window
// layers of distinct head/rope geometry (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, domyn-edge). Changed:
// Fusion naming (FusionDomynEdgeModel); loaders over FusionArchLoader;
// direct graph (not the shared backbone): SWA layers carry their own
// head dims and rope dims (attention.key_length_swa /
// rope.dimension_count_swa), Q norm is weightless while K norm has a
// learnable weight, pre+post norms on both branches; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionDomynEdgeModelGraph final : public FusionArchGraphContext {
public:
    FusionDomynEdgeModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        const auto& hp = model.hparams();
        const int64_t n_layer = hp.n_layer();

        FusionTensor inpL = build_inp_embd(model.tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int ilu = 0; ilu < n_layer; ++ilu) {
            const uint32_t il = static_cast<uint32_t>(ilu);
            t_layer_inp.at(static_cast<size_t>(ilu)) = inpL;
            FusionTensor residual = inpL;
            const auto& layer = model.layer(ilu);
            const int64_t head_k = hp.head_k_at(il);
            const int64_t n_head = hp.n_head();
            const int64_t n_head_kv = hp.n_head_kv(il);
            const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k));

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(),
                                          FusionNormType::kRms, ilu);
            cb(cur, "attn_norm", ilu);

            auto qkv = build_qkv(layer, cur, head_k, n_head, n_head_kv, ilu);
            FusionTensor q = build_norm(qkv.q, FusionTensor::absent(), FusionTensor::absent(),
                                        FusionNormType::kRms, ilu);
            cb(q, "Qcur_normed", ilu);
            FusionTensor k = build_norm(qkv.k, layer.t("attn_k_norm"), FusionTensor::absent(),
                                        FusionNormType::kRms, ilu);
            cb(k, "Kcur_normed", ilu);
            if (hp.has_rope(il)) {
                q = build_rope(q, inp_pos, ilu);
                cb(q, "Qcur_rope", ilu);
                k = build_rope(k, inp_pos, ilu);
                cb(k, "Kcur_rope", ilu);
            }
            cb(qkv.v, "Vcur", il);
            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, qkv.v, kq_scale, ilu, true,
                             FusionTensor::absent(), hp.swa_window(il));
            cb(cur, "attn_out", ilu);

            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, ilu);
            cb(cur, "attn_post_norm", ilu);

            if (ilu == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                residual = get_rows(residual, inp_out_ids);
            }
            FusionTensor ffn_inp = add(cur, residual);
            cb(ffn_inp, "ffn_inp", ilu);

            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, ilu);
            cb(cur, "ffn_norm", ilu);
            cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                            FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                            FusionFfnAct::kSilu, ilu);
            cb(cur, "ffn_out", ilu);
            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, ilu);
            cb(cur, "ffn_post_norm", ilu);
            cur = add(cur, ffn_inp);
            cur = build_cvec(cur, ilu);
            cb(cur, "l_out", ilu);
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

void FusionDomynEdgeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    ml.get_u32("rope.dimension_count_swa", hp.n_rot_swa_, true);
    ml.get_u32("attention.key_length_swa", hp.n_embd_head_k_swa_, true);
    ml.get_u32("attention.value_length_swa", hp.n_embd_head_v_swa_, true);
    if (hp.n_rot_swa_ > hp.n_embd_head_k_swa_) {
        throw std::runtime_error("domyn-edge: rope.dimension_count_swa exceeds attention.key_length_swa");
    }

    load_swa_pattern(ml, hp, 0, /*dense_first=*/false, /*required=*/true);
    std::vector<uint32_t> rope_arr;
    if (ml.get_u32_arr("attention.rope_pattern", rope_arr, false)) {
        hp.rope_pattern.assign(hp.n_layer(), 0);
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            hp.rope_pattern[il] = (il < rope_arr.size() && rope_arr[il] != 0) ? 1 : 0;
        }
    } else {
        hp.rope_pattern = hp.is_swa_impl;
    }

    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;

    switch (hp.n_layer()) {
        case 36: set_size_label("4B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionDomynEdgeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);
        const int64_t head_k = hp.head_k_at(il);
        const int64_t head_v = hp.head_v_at(il);
        const int64_t n_head_kv = hp.n_head_kv(il);

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, head_k * n_head, head_k * n_head_kv, head_v * n_head_kv,
                           kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_k * n_head, n_embd}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {head_k}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionDomynEdgeModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionDomynEdgeModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
