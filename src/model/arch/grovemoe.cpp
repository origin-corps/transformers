// grovemoe.cpp - GroveMoE decoder arch with chunk experts (W4).
//
// Change notice: ported from pinned upstream src/models/grovemoe.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionGrovemoeModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; per-head Q/K RMS norms before
// RoPE; routed experts applied twice through one shared router score
// tensor (main experts and chunk experts both read the shared FFN
// input; chunk output scaled by expert_group_scale and summed).
// Chunk selection maps global top-k ids into chunk ids by integer
// division by experts_per_group (chunk_remap_divisor, clamped k),
// matching upstream grovemoe selection remap;
// softmax routing, norm-w; expert widths from
// expert_feed_forward_length (fallback n_ff/n_expert_used) and
// expert_chunk_feed_forward_length (fallback head dim); output
// fallback via token_embd duplication; C++20.

#include <quant/arch_models.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionGrovemoeModelGraph final : public FusionArchGraphContext {
public:
    FusionGrovemoeModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_expert = hp.n_expert;
        const int64_t n_chunk_expert = hp.n_group_experts > 0 ? n_expert / hp.n_group_experts : 0;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("grovemoe graph: head k/v mismatch");
        }
        if (n_embd_head != static_cast<int64_t>(hp.n_rot())) {
            throw std::runtime_error("grovemoe graph: head/rot mismatch");
        }
        if (n_expert <= 0 || n_chunk_expert <= 0) throw std::runtime_error("grovemoe graph: expert counts must be > 0");

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));
        const int64_t n_used_chunk = std::min<int64_t>(hp.n_expert_used, n_chunk_expert);

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            {
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(q, "Qcur_normed", il);
                q = build_rope(q, inp_pos, il);

                k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(k, "Kcur_normed", il);
                k = build_rope(k, inp_pos, il);

                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);

                cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true);
                cb(cur, "attn_out", il);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            FusionTensor probs = mul_mat(layer.t("ffn_gate_inp"), ffn_cur);
            cb(probs, "ffn_moe_logits", il);

            FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                 layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                 FusionTensor::absent(), n_expert, hp.n_expert_used,
                                                 FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                                 FusionGatingFunc::kSoftmax, il,
                                                 FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                                                 probs);
            cb(moe_out, "ffn_moe_out", il);

            FusionTensor chunk_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_chexps"),
                                                   layer.t("ffn_gate_chexps"), layer.t("ffn_down_chexps"),
                                                   FusionTensor::absent(), n_chunk_expert, n_used_chunk,
                                                   FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                                   FusionGatingFunc::kSoftmax, il,
                                                   FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                                                   probs, false, static_cast<float>(hp.n_group_experts));
            cb(chunk_out, "ffn_adj_moe_out", il);

            cur = add(moe_out, scale(chunk_out, hp.expert_group_scale));
            cb(cur, "ffn_final_moe_out", il);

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

void FusionGrovemoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("expert_chunk_feed_forward_length", hp.n_ff_chexp, false);
    ml.get_f32("expert_group_scale", hp.expert_group_scale, true);
    ml.get_u32("experts_per_group", hp.n_group_experts, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    set_size_label(hp.n_layer() == 48 ? "30B-A3B" : "unknown");
}

void FusionGrovemoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for GROVEMOE");
    if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for GROVEMOE");
    if (hp.n_group_experts == 0) throw std::runtime_error("experts_per_group must be > 0 for GROVEMOE");
    if (n_expert % hp.n_group_experts != 0) {
        throw std::runtime_error("grovemoe: expert_count must be divisible by experts_per_group");
    }

    const int64_t n_chunk_expert = n_expert / hp.n_group_experts;
    uint32_t n_ff_exp_u32 = 0;
    const int64_t n_ff_exp = hp.ff_exp_at(0, n_ff_exp_u32)
                                 ? static_cast<int64_t>(n_ff_exp_u32)
                                 : static_cast<int64_t>(hp.n_ff) / hp.n_expert_used;
    const int64_t n_ff_chexp = hp.n_ff_chexp != 0 ? static_cast<int64_t>(hp.n_ff_chexp) : n_embd_head_k;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
        layer.set("ffn_gate_chexps", create_tensor(tn("ffn_gate_chexps", "weight", i), {n_embd, n_ff_chexp, n_chunk_expert}, kTensorRequired));
        layer.set("ffn_down_chexps", create_tensor(tn("ffn_down_chexps", "weight", i), {n_ff_chexp, n_embd, n_chunk_expert}, kTensorRequired));
        layer.set("ffn_up_chexps", create_tensor(tn("ffn_up_chexps", "weight", i), {n_embd, n_ff_chexp, n_chunk_expert}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGrovemoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                              FusionArchCparams cparams) const {
    return std::make_unique<FusionGrovemoeModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
