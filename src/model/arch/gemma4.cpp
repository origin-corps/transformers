// gemma4.cpp - Gemma4 dense/MoE decoder with per-layer embeddings
// (segment-6 PLE builder).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, gemma4). Changed:
// Fusion naming (FusionGemma4Model); loaders over FusionArchLoader;
// per-layer embedding input path recorded exactly as upstream's
// get_per_layer_inputs / project_per_layer_inputs (token gather from
// per_layer_token_embd scaled by sqrt(n_embd_per_layer), model
// projection scaled by 1/sqrt(n_embd), RMS norm with the folded eps,
// sum with the gathered rows scaled by 1/sqrt(2), permuted to
// [n_embd_per_layer, n_tokens, n_layer]); shared-KV tail layers reuse
// the last own-KV layer of the same SWA type (kv_source) by recording
// cache-less attention on the shared cache ordinal; dual-norm MoE
// layers (shared dense MLP + routed experts with the custom
// router-logit path); per-layer output scale; final soft-capping;
// h_nextn stream. The upstream prune-shared token-row optimization
// (llm_graph_input_gemma4_prune) is a row-compaction optimization
// only: this builder keeps every token row, so outputs are identical
// and the extra compute on shared layers is the documented cost.
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionGemma4Graph final : public FusionArchGraphContext {
public:
    FusionGemma4Graph(FusionGemma4Model& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams), model_(model) { build(); }

private:
    FusionGemma4Model& model_;

    // hparams().n_layer_kv_from_start() equivalent: layers at/after the
    // returned index share KV with an earlier own-KV layer.
    int32_t kv_from_start() const { return model_.n_layer_kv_from_start(); }
    bool has_kv(int il) const { return il < kv_from_start(); }
    // Cache ordinal of the source layer for shared-KV layer il
    // (upstream kv_source_impl: last own-KV layer, stepping back one
    // more own-KV layer when the SWA type differs).
    int32_t kv_source(int il) const {
        const auto& hp = model().hparams();
        const int32_t from = kv_from_start();
        const bool swa = hp.is_swa(static_cast<uint32_t>(il));
        int32_t src = from - (swa ? 2 : 1);
        if (src < 0) src = 0;
        return src;
    }

    FusionTensor ple_slice(FusionTensor x, int il) const {
        const int64_t stride = x.ne_dim(1) * x.row_size();
        return view_2d(x, x.ne_dim(0), x.ne_dim(1), x.nb_dim(2), static_cast<int64_t>(il) * stride);
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd = hp.n_embd;
        const int64_t n_embd_per_layer = hp.n_embd_per_layer;
        const int64_t nt = n_tokens();

        if (hp.n_embd_head_k(0) != hp.n_embd_head_v(0)) {
            throw std::runtime_error("gemma4 graph: head k/v mismatch");
        }
        if (kv_from_start() < 2) {
            throw std::runtime_error("gemma4 graph: at least 2 own-KV layers required");
        }

        // ---- per-layer embedding input (upstream build_inp_per_layer) ----
        FusionTensor inp_per_layer;
        const bool has_ple = n_embd_per_layer > 0 && model_.per_layer_tok_embd().present;
        if (has_ple) {
            // Token-mode gather; embedding-mode (multimodal rows) uses
            // the padding token row 0, mirroring upstream.
            FusionTensor gathered;
            if (!cparams_.inp_embd) {
                gathered = get_rows(model_.per_layer_tok_embd(), input_tensor("inp_tokens", nt));
            } else {
                FusionTensor zero = input_tensor("inp_token0", 1);
                gathered = get_rows(model_.per_layer_tok_embd(), zero);
            }
            cb(gathered, "inp_per_layer_selected", -1);
            inp_per_layer = reshape_3d(gathered, n_embd_per_layer, n_layer, nt);
            inp_per_layer = scale(inp_per_layer, std::sqrt(static_cast<float>(n_embd_per_layer)));
        }

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        inpL = scale(inpL, std::sqrt(static_cast<float>(n_embd)));
        cb(inpL, "inp_scaled", -1);
        FusionTensor inp_pos = build_inp_pos();

        // ---- projection of the layer inputs (upstream
        // project_per_layer_inputs, CPU-folded form) ----
        if (has_ple) {
            const float tok_scale = std::sqrt(static_cast<float>(n_embd_per_layer)) / std::sqrt(2.0f);
            inp_per_layer = scale(inp_per_layer, tok_scale / std::sqrt(static_cast<float>(n_embd_per_layer)));
            FusionTensor proj = build_lora_mm(model_.per_layer_model_proj(), inpL);
            proj = reshape_3d(proj, n_embd_per_layer, n_layer, nt);
            const float proj_scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
            const float proj_eps = hp.f_norm_rms_eps / (proj_scale * proj_scale);
            proj = mul(rms_norm(proj, proj_eps),
                      scale(model_.per_layer_proj_norm(), 1.0f / std::sqrt(2.0f)));
            cb(proj, "per_layer_proj", -1);
            inp_per_layer = add(proj, inp_per_layer);
            cb(inp_per_layer, "inp_per_layer", -1);
            inp_per_layer = permute(inp_per_layer, 0, 2, 1, 3); // [ple, nt, n_layer]
        }

        const float kq_scale = 1.0f; // upstream f_attention_scale = 1.0

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            const auto& layer = model().layer(il);
            const int64_t n_head = hp.n_head();
            const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));
            const int64_t n_embd_head = hp.n_embd_head_k(static_cast<uint32_t>(il));
            const bool swa = hp.is_swa(static_cast<uint32_t>(il));

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            // Q projection (shared by KV and shared-cache layers).
            FusionTensor q;
            FusionTensor k_pro;
            FusionTensor v_pro;
            bool has_kv_layer = has_kv(il);
            if (layer.has("wqkv")) {
                FusionTensor qkv = build_lora_mm(layer.t("wqkv"), cur);
                cb(qkv, "wqkv", il);
                const int64_t q_dim = n_embd_head * n_head;
                const int64_t k_dim = n_embd_head * n_head_kv;
                q = cont(view_2d(qkv, q_dim, nt, qkv.nb_dim(1), 0));
                if (has_kv_layer) {
                    const int64_t esize = qkv.element_size();
                    k_pro = cont(view_2d(qkv, k_dim, nt, qkv.nb_dim(1), q_dim * esize));
                    v_pro = cont(view_2d(qkv, n_embd_head * n_head_kv, nt, qkv.nb_dim(1),
                                         (q_dim + k_dim) * esize));
                }
            } else {
                q = build_lora_mm(layer.t("wq"), cur);
                if (has_kv_layer) {
                    k_pro = build_lora_mm(layer.t("wk"), cur);
                    v_pro = layer.has("wv") ? build_lora_mm(layer.t("wv"), cur) : k_pro;
                }
            }
            cb(q, "Qcur", il);
            q = reshape_3d(q, n_embd_head, n_head, nt);
            q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(q, "Qcur_normed", il);
            q = build_rope(q, inp_pos, il);
            cb(q, "Qcur_pos", il);

            if (has_kv_layer) {
                cb(k_pro, "Kcur", il);
                cb(v_pro, "Vcur", il);
                FusionTensor k = reshape_3d(k_pro, n_embd_head, n_head_kv, nt);
                FusionTensor v = reshape_3d(v_pro, n_embd_head, n_head_kv, nt);
                k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                v = rms_norm(v, hp.f_norm_rms_eps);
                cb(k, "Kcur_normed", il);
                cb(v, "Vcur_normed", il);
                k = build_rope(k, inp_pos, il);
                cb(k, "Kcur_pos", il);
                cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                                 FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)));
            } else {
                // Reuse the source layer's KV cache: cache-less node
                // whose cache ordinal is the source layer's ordinal.
                const int32_t src = kv_source(il);
                const int64_t window = swa ? hp.swa_window(static_cast<uint32_t>(il)) : 0;
                cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, FusionTensor::absent(),
                                 FusionTensor::absent(), kq_scale, il, false,
                                 FusionTensor::absent(), window, 0.0f, 0.0f, FusionTensor::absent(), false,
                                 true, FusionTensor::absent(), static_cast<int64_t>(src));
            }

            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);

            FusionTensor attn_out = add(cur, inpL);
            cb(attn_out, "attn_out", il);

            if (layer.has("ffn_gate_inp")) {
                // Shared dense MLP branch.
                FusionTensor cur_mlp = build_norm(attn_out, layer.t("ffn_norm"), FusionTensor::absent(),
                                                  FusionNormType::kRms, il);
                cb(cur_mlp, "ffn_norm_1", il);
                cur_mlp = build_ffn(cur_mlp, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                                    FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                                    FusionFfnAct::kGelu, il);
                cur_mlp = build_norm(cur_mlp, layer.t("ffn_post_norm_1"), FusionTensor::absent(),
                                     FusionNormType::kRms, il);
                cb(cur_mlp, "ffn_mlp", il);

                // Routed expert branch with custom router logits.
                FusionTensor cur_moe = build_norm(attn_out, layer.t("ffn_pre_norm_2"), FusionTensor::absent(),
                                                  FusionNormType::kRms, il);
                cb(cur_moe, "ffn_norm_2", il);
                FusionTensor tmp = rms_norm(attn_out, hp.f_norm_rms_eps);
                tmp = scale(tmp, 1.0f / std::sqrt(static_cast<float>(n_embd)));
                tmp = mul(tmp, layer.t("ffn_gate_inp_s"));
                FusionTensor logits = build_lora_mm(layer.t("ffn_gate_inp"), tmp);
                cb(logits, "ffn_moe_logits", il);

                cur_moe = build_moe_ffn(cur_moe, FusionTensor::absent(), layer.t("ffn_up_exps"),
                                        layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                        FusionTensor::absent(), hp.n_expert, hp.n_expert_used,
                                        FusionFfnAct::kGelu, true, 1.0f, FusionGatingFunc::kSoftmax, il,
                                        FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                                        logits, false, 0.0f, 0.0f, FusionTensor::absent(), 0.0f, 0.0f,
                                        0.0f, 0.0f, 0.0f, FusionTensor::absent());
                cur_moe = build_norm(cur_moe, layer.t("ffn_post_norm_2"), FusionTensor::absent(),
                                     FusionNormType::kRms, il);
                cb(cur_moe, "ffn_moe", il);

                cur = add(cur_mlp, cur_moe);
                cb(cur, "ffn_moe_combined", il);
            } else {
                cur = build_norm(attn_out, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(cur, "ffn_norm", il);
                cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                                FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kGelu, il);
                cb(cur, "ffn_out", il);
            }
            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_post_norm", il);

            cur = add(cur, attn_out);

            if (has_ple) {
                FusionTensor pe_in = cur;
                cb(cur, "pe_in", il);
                cur = build_lora_mm(layer.t("per_layer_inp_gate"), cur);
                cur = gelu(cur);
                cur = mul(cur, ple_slice(inp_per_layer, il));
                cur = build_lora_mm(layer.t("per_layer_proj"), cur);
                cur = build_norm(cur, layer.t("per_layer_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(cur, "per_layer_embd_out", il);
                cur = add(pe_in, cur);
            }

            if (layer.has("out_scale")) {
                cur = mul(cur, layer.t("out_scale"));
                cb(cur, "out_scaled", il);
            }

            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        model_.set_h_nextn(result);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        if (hp.f_final_logit_softcapping != 0.0f) {
            result = scale(result, 1.0f / hp.f_final_logit_softcapping);
            result = tanh(result);
            result = scale(result, hp.f_final_logit_softcapping);
        }
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionGemma4Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    hp.swa_type = FusionArchHyperparams::kSwaStandard;
    load_swa_pattern(ml, hp, 0, false, false);

    uint32_t n_kv_shared_layers = 0;
    ml.get_u32("attention.shared_kv_layers", n_kv_shared_layers, false);
    n_layer_kv_from_start_ = static_cast<int32_t>(hp.n_layer()) - static_cast<int32_t>(n_kv_shared_layers);
    if (n_layer_kv_from_start_ < 2) {
        throw std::runtime_error("gemma4: at least 2 layers must own KV");
    }
    hp.f_attention_scale = 1.0f;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("embedding_length_per_layer_input", hp.n_embd_per_layer, true);
    ml.get_u32("attention.key_length_swa", hp.n_embd_head_k_swa_, false);
    ml.get_u32("attention.value_length_swa", hp.n_embd_head_v_swa_, false);
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);
    set_size_label("unknown");
}

void FusionGemma4Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_embd_per_layer = hp.n_embd_per_layer;

    if (hp.n_embd_head_k() != hp.n_embd_head_v()) {
        throw std::runtime_error("gemma4: head k/v mismatch");
    }
    if (hp.n_embd_head_k_swa_ != hp.n_embd_head_v_swa_) {
        throw std::runtime_error("gemma4: SWA head k/v mismatch");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    if (n_embd_per_layer > 0) {
        per_layer_tok_embd_ = create_tensor("per_layer_token_embd.weight",
                                            {n_embd_per_layer * n_layer, n_vocab}, kTensorRequired);
        per_layer_model_proj_ = create_tensor("per_layer_model_proj.weight",
                                              {n_embd, n_embd_per_layer * n_layer}, kTensorRequired);
        per_layer_proj_norm_ = create_tensor("per_layer_proj_norm.weight",
                                             {n_embd_per_layer}, kTensorRequired);
    }

    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const int64_t n_head = hp.n_head();
        const int64_t n_embd_head = hp.n_embd_head_k(static_cast<uint32_t>(i));
        const int64_t n_embd_k = hp.n_embd_k_gqa(static_cast<uint32_t>(i));
        const int64_t n_embd_v = hp.n_embd_v_gqa(static_cast<uint32_t>(i));
        const int32_t kv_flags = (i < n_layer_kv_from_start_) ? kTensorRequired : kTensorNotRequired;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i),
                                        {n_embd, n_embd_head * n_head + n_embd_k + n_embd_v}, kTensorNotRequired));
        if (!layer.has("wqkv")) {
            layer.set("wq", create_tensor(tn("attn_q", "weight", i), {n_embd, n_embd_head * n_head}, kTensorRequired));
            layer.set("wk", create_tensor(tn("attn_k", "weight", i), {n_embd, n_embd_k}, kv_flags));
            layer.set("wv", create_tensor(tn("attn_v", "weight", i), {n_embd, n_embd_v}, kv_flags));
        }
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head}, kv_flags));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("out_scale", create_tensor(tn("layer_output_scale", "", i), {1}, kTensorNotRequired));

        const int64_t n_ff_cur = hp.n_ff_at(static_cast<uint32_t>(i));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff_cur}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff_cur}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff_cur, n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i),
                                                {n_embd, static_cast<int64_t>(hp.n_expert)}, kTensorNotRequired));
        if (layer.has("ffn_gate_inp")) {
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff_cur;
            layer.set("ffn_gate_inp_s", create_tensor(tn("ffn_gate_inp", "scale", i), {n_embd}, kTensorRequired));
            layer.set("ffn_pre_norm_2", create_tensor(tn("ffn_pre_norm_2", "weight", i), {n_embd}, kTensorRequired));
            layer.set("ffn_post_norm_1", create_tensor(tn("ffn_post_norm_1", "weight", i), {n_embd}, kTensorRequired));
            layer.set("ffn_post_norm_2", create_tensor(tn("ffn_post_norm_2", "weight", i), {n_embd}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                    {n_embd, n_ff_exp, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                                  {n_embd, n_ff_exp, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                    {n_ff_exp, n_embd, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
        }

        if (n_embd_per_layer > 0) {
            layer.set("per_layer_inp_gate", create_tensor(tn("inp_gate", "weight", i), {n_embd, n_embd_per_layer}, kTensorRequired));
            layer.set("per_layer_proj", create_tensor(tn("proj", "weight", i), {n_embd_per_layer, n_embd}, kTensorRequired));
            layer.set("per_layer_post_norm", create_tensor(tn("post_norm", "weight", i), {n_embd}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGemma4Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    auto& self = const_cast<FusionGemma4Model&>(*this);
    return std::make_unique<FusionGemma4Graph>(self, ubatch, cparams);
}

} // namespace quant
