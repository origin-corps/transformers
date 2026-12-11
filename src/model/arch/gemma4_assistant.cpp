// gemma4_assistant.cpp - Gemma4 next-token-prediction assistant (segment-6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, gemma4-assistant).
// Changed: Fusion naming (FusionGemma4AssistantModel); loaders over
// FusionArchLoader; graph recorded directly on FusionArchGraphContext
// IR: target hidden state h (post-final-norm output of the target
// model, fed as the "inp_h" input row set) is concatenated with the
// scaled token embedding and projected by nextn.pre_projection into
// the assistant stream; Q-only attention reuses the target KV cache
// (no K/V projections exist); per-layer out_scale; final logits plus
// the post-projection h_nextn stream. The input row set is the
// bundle's inp_embd path: when the caller supplies embedding rows
// (cparams.inp_embd), the token row comes from "inp_embd" instead of
// being gathered from the target tok_embd; the hidden rows always
// arrive as the "inp_h" input. C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionGemma4AssistantGraph final : public FusionArchGraphContext {
public:
    FusionGemma4AssistantGraph(FusionGemma4AssistantModel& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams), model_(model) { build(); }

private:
    FusionGemma4AssistantModel& model_;

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer_nextn = hp.n_layer();
        const int64_t n_embd_backbone = hp.n_embd_inp_impl > 0 ? hp.n_embd_inp_impl
                                                               : static_cast<int64_t>(hp.n_embd_out());
        const int64_t nt = n_tokens();

        if (n_layer_nextn <= 0) throw std::runtime_error("gemma4-assistant graph: no nextn layers");

        // The pre-projection contracts the concatenation of the token
        // embedding (assistant width n_embd) and the target hidden
        // state (backbone width): w.ne0 = n_embd + n_embd_backbone.
        // With equal-width files the token half is the gather limited
        // to the common width; the general case keeps both halves at
        // their recorded widths (contract checked by mul_mat).
        FusionTensor x = build_inp_embd(model().tok_embd());
        x = scale(x, std::sqrt(static_cast<float>(n_embd_backbone)));
        cb(x, "inp_embd_target", -1);

        if (x.ne_dim(0) == n_embd_backbone) {
            FusionTensor inp_h = input_tensor("inp_h", n_embd_backbone, nt);
            cb(inp_h, "inp_h", -1);
            FusionTensor xh = concat(x, inp_h, 0);
            cb(xh, "inp_xh", -1);
            FusionTensor inpL = mul_mat(model_.nextn_proj_pre(), xh);
            cb(inpL, "pre_proj", -1);
            build_tail(inpL);
            return;
        }
        // Unequal widths: token half keeps its own width; the file
        // contract (w.ne0 = n_embd + n_embd_backbone) is enforced by
        // mul_mat below, which fails loudly on a mismatched file.
        FusionTensor inp_h = input_tensor("inp_h", n_embd_backbone, nt);
        cb(inp_h, "inp_h", -1);
        FusionTensor xh = concat(x, inp_h, 0);
        cb(xh, "inp_xh", -1);

        FusionTensor inpL = mul_mat(model_.nextn_proj_pre(), xh);
        cb(inpL, "pre_proj", -1);
        build_tail(inpL);
    }

    void build_tail(FusionTensor inpL) {
        const auto& hp = model().hparams();
        const int64_t n_layer_nextn = hp.n_layer();
        const int64_t nt = n_tokens();
        FusionTensor inp_pos = build_inp_pos();

        for (int il = 0; il < n_layer_nextn; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            const auto& layer = model().layer(il);
            const int64_t n_head = hp.n_head();
            const int64_t n_embd_head = hp.n_embd_head_k(static_cast<uint32_t>(il));

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            FusionTensor q = mul_mat(layer.t("wq"), cur);
            q = reshape_3d(q, n_embd_head, n_head, nt);
            q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(q, "Qcur_normed", il);
            if (hp.has_rope(static_cast<uint32_t>(il))) {
                q = build_rope(q, inp_pos, il);
            }
            cb(q, "Qcur_pos", il);

            // Q-only attention against the target KV cache (upstream
            // passes null K/V; the executor reuses the cached rows).
            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, FusionTensor::absent(),
                             FusionTensor::absent(), hp.f_attention_scale, il, true,
                             FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)),
                             0.0f, 0.0f, FusionTensor::absent(), false, true,
                             FusionTensor::absent(), 0);
            cb(cur, "attn_out", il);

            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);

            FusionTensor attn_out = add(cur, inpL);
            cb(attn_out, "attn_out", il);

            cur = build_norm(attn_out, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                            FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                            FusionFfnAct::kGelu, il);
            cb(cur, "ffn_out", il);

            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_post_norm", il);

            cur = add(cur, attn_out);
            cur = mul(cur, layer.t("out_scale"));
            cb(cur, "out_scaled", il);

            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        FusionTensor logits = build_lora_mm(model().output(), result);
        cb(logits, "result_output", -1);
        t_logits = logits;

        model_.set_h_nextn(mul_mat(model_.nextn_proj_post(), result));
    }
};

} // namespace

void FusionGemma4AssistantModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    hp.n_embd_inp_impl = hp.n_embd_out();
    hp.swa_type = FusionArchHyperparams::kSwaStandard;
    hp.f_attention_scale = 1.0f;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.key_length_swa", hp.n_embd_head_k_swa_, false);
    ml.get_u32("attention.value_length_swa", hp.n_embd_head_v_swa_, false);
    if (const FusionKvValue* pat = ml.file.find_kv(ml.key("attention.sliding_window_pattern"));
        pat != nullptr && pat->kind == FusionKvValue::Kind::kArrU32) {
        load_swa_pattern(ml, hp, 0, false, false);
    }
    set_size_label("assistant");
}

void FusionGemma4AssistantModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer_nextn = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_embd_backbone = hp.n_embd_inp_impl > 0 ? hp.n_embd_inp_impl
                                                           : static_cast<int64_t>(hp.n_embd_out());

    if (n_embd_head_k != static_cast<int64_t>(hp.n_embd_head_v())) {
        throw std::runtime_error("gemma4-assistant: head k/v mismatch");
    }
    if (static_cast<int64_t>(hp.n_embd_head_k_swa_) != static_cast<int64_t>(hp.n_embd_head_v_swa_)) {
        throw std::runtime_error("gemma4-assistant: SWA head k/v mismatch");
    }
    if (static_cast<int64_t>(hp.n_embd_out()) == n_embd) {
        throw std::runtime_error("gemma4-assistant: embedding_length_out must carry the target hidden size");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);

    // Optional masked-embedding calibration tensors (upstream loads them
    // NOT_REQUIRED and never consumes them in the graph).
    (void) create_tensor("masked_embd_centroids", {}, kTensorNotRequired);
    (void) create_tensor("masked_embd_ordering", {}, kTensorNotRequired);

    nextn_proj_pre_ = create_tensor("nextn.pre_projection", {n_embd + n_embd_backbone, n_embd}, kTensorRequired);
    nextn_proj_post_ = create_tensor("nextn.post_projection", {n_embd, n_embd_backbone}, kTensorRequired);

    for (int i = 0; i < n_layer_nextn; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("wq", create_tensor(tn("attn_q", "weight", i), {n_embd, n_embd_head_k * n_head}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("out_scale", create_tensor(tn("layer_output_scale", "", i), {1}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGemma4AssistantModel::build_arch_graph(FusionUbatch ubatch,
                                                                                     FusionArchCparams cparams) const {
    auto& self = const_cast<FusionGemma4AssistantModel&>(*this);
    return std::make_unique<FusionGemma4AssistantGraph>(self, ubatch, cparams);
}

} // namespace quant
