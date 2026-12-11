// dflash.cpp - DFlash speculative-draft decoder trunk (W7).
//
// Change notice: ported from pinned upstream src/models/dflash.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionDflashModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; C++20.
//
// Scope note: DFlash is a draft (speculative-decoding) model with
// three upstream graphs: the encoder (target-feature fusion), the
// KV-cache injection graph, and the token-batch trunk. The token
// trunk is recorded here in full. The encoder/inject graphs need a
// second model input and a shared cache with the target; the Fusion
// IR has no such input, so those paths are intentionally absent
// (the ctx_mix per-layer variant is likewise not recorded). Only the
// plain DFlash variant is accepted: DSpark (markov_w1), DFlash2
// (selector_hidden) and LiliCorr variants fail loudly, as do the
// DeepSeek-V4 and MistralLarge4 backbones (their layer loaders live
// in their own builders; the plain base backbone is recorded here).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionDflashModelGraph final : public FusionArchGraphContext {
public:
    FusionDflashModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                           FusionFfnAct ffn_act)
        : FusionArchGraphContext(model, ubatch, cparams), ffn_act_(ffn_act) { build(); }

private:
    FusionFfnAct ffn_act_;

    FusionTensor build_swiglu_oai_ffn(FusionTensor x, FusionTensor up, FusionTensor gate, FusionTensor down, int il) {
        // swiglu-oai == limited swiglu spelled out for the sequential
        // path (build_ffn rejects kLimitedSwiglu there), as in
        // minimax_m3.cpp: silu(1.702*min(g,7))/1.702 * (clamp(u,-7,7)+1).
        constexpr float kAlpha = 1.702f;
        constexpr float kLimit = 7.0f;
        FusionTensor g = build_lora_mm(gate, x);
        FusionTensor u = build_lora_mm(up, x);
        FusionTensor gc = clamp(g, -std::numeric_limits<float>::infinity(), kLimit);
        FusionTensor ga = scale(silu(scale(gc, kAlpha)), 1.0f / kAlpha);
        FusionTensor uc = add(clamp(u, -kLimit, kLimit), fill(u, 1.0f));
        return build_lora_mm(down, mul(ga, uc));
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_embd_head = hp.n_embd_head_k();
        const float kq_scale = hp.f_attention_scale != 0.0f ? hp.f_attention_scale
                                                            : 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        const FusionDflashModel& dm = static_cast<const FusionDflashModel&>(model());
        if (dm.tok_norm().present) {
            inpL = build_norm(inpL, dm.tok_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        }
        if (hp.f_embedding_scale != 0.0f) {
            inpL = scale(inpL, hp.f_embedding_scale);
        }
        cb(inpL, "inp_noise_embd", -1);

        FusionTensor inp_pos = build_inp_pos();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model().layer(il);

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "noise_norm", il);

            auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
            FusionTensor q = qkv.q;
            FusionTensor k = qkv.k;
            FusionTensor v = qkv.v;

            // shared K/V drafts (no wv): V reuses K, weightless RMS norm
            const bool shared_kv = !layer.has("wv");
            q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            if (shared_kv) {
                v = rms_norm(v, hp.f_norm_rms_eps);
            }
            cb(q, "Qcur_normed", il);
            cb(k, "Kcur_normed", il);

            if (hp.has_rope(static_cast<uint32_t>(il))) {
                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
            }
            cb(q, "Qcur", il);
            cb(k, "Kcur", il);
            cb(v, "Vcur", il);

            FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il,
                                                true, layer.t("attn_sinks"),
                                                hp.swa_window(static_cast<uint32_t>(il)));
            cb(attn_core, "attn_out", il);

            if (hp.f_attn_value_scale != 0.0f) {
                attn_core = scale(attn_core, hp.f_attn_value_scale);
                cb(attn_core, "attn_out_scaled", il);
            }

            cur = mul_mat(layer.t("wo"), attn_core);
            cb(cur, "attn_o_proj", il);

            if (layer.has("attn_post_norm")) {
                cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(cur, "attn_post_norm", il);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (ffn_act_ == FusionFfnAct::kLimitedSwiglu) {
                cur = build_swiglu_oai_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_gate"), layer.t("ffn_down"), il);
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(), ffn_act_, il);
            }
            cb(cur, "ffn_out", il);

            if (layer.has("ffn_post_norm")) {
                cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(cur, "ffn_post_norm", il);
            }

            cur = add(cur, ffn_inp);
            if (layer.has("out_scale")) {
                cur = mul(cur, layer.t("out_scale"));
            }
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        if (hp.f_logit_scale != 0.0f) {
            result = scale(result, hp.f_logit_scale);
        }
        if (hp.f_final_logit_softcapping > 0.0f) {
            result = scale(result, 1.0f / hp.f_final_logit_softcapping);
            result = tanh(result);
            result = scale(result, hp.f_final_logit_softcapping);
        }
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionDflashModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("embedding_scale", hp.f_embedding_scale, false);
    ml.get_f32("attention_scale", hp.f_attention_scale, false);
    ml.get_f32("attention.value_scale", hp.f_attn_value_scale, false);

    ffn_act_ = FusionFfnAct::kSilu;
    std::string hidden_act;
    if (ml.get_str("hidden_activation", hidden_act, false)) {
        if (hidden_act == "gelu" || hidden_act == "gelu_pytorch_tanh") {
            ffn_act_ = FusionFfnAct::kGelu;
        } else if (hidden_act == "swigluoai") {
            ffn_act_ = FusionFfnAct::kLimitedSwiglu;
        } else if (hidden_act != "silu") {
            throw std::runtime_error("dflash: unsupported hidden activation: " + hidden_act);
        }
    }

    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("logit_scale", hp.f_logit_scale, false);
    hp.f_final_logit_softcapping = 0.0f;
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);

    // variant probes (plain DFlash only)
    const bool has_markov = manifest_ != nullptr && manifest_->tensors.count("markov_w1.weight") != 0;
    const bool has_selector = manifest_ != nullptr && manifest_->tensors.count("selector_hidden.weight") != 0;
    uint32_t lilicorr = 0;
    const bool has_lilicorr = ml.get_u32("lilicorr.hidden_size", lilicorr, false);
    if (has_markov) {
        throw std::runtime_error("dflash: DSpark variant (markov_w1) is not recorded by this builder");
    }
    if (has_selector) {
        throw std::runtime_error("dflash: DFlash2 variant (selector_hidden) is not recorded by this builder");
    }
    if (has_lilicorr) {
        throw std::runtime_error("dflash: LiliCorr variant is not recorded by this builder");
    }

    // DFlash requires target_layers metadata (the encoder taps; the
    // trunk itself runs on the draft tokens alone).
    if (!ml.get_u32_arr("target_layers", hp.target_layer_ids, false) || hp.target_layer_ids.empty()) {
        throw std::runtime_error("dflash: requires 'target_layers' in GGUF metadata");
    }

    // backbone probes: HC / MLA backbones are out of scope here
    uint32_t hc_mult = 0;
    if (ml.get_u32("hyper_connection_count", hc_mult, false)) {
        throw std::runtime_error("dflash: DeepSeek-V4 backbone drafts are not recorded by this builder");
    }
    (void) hc_mult;
    if (ml.file.find_kv(ml.key("attention.kv_lora_rank")) != nullptr) {
        throw std::runtime_error("dflash: MistralLarge4 backbone drafts are not recorded by this builder");
    }

    // optional interleaved sliding window (single rope for the draft)
    uint32_t swa = 0;
    if (ml.get_u32("attention.sliding_window", swa, false) && swa > 0) {
        hp.n_swa = swa;
        hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
        std::vector<uint32_t> pattern;
        if (ml.get_u32_arr("attention.sliding_window_pattern", pattern, false)) {
            hp.is_swa_impl.assign(hp.n_layer(), 0);
            for (uint32_t i = 0; i < hp.n_layer() && i < pattern.size(); ++i) {
                hp.is_swa_impl[i] = pattern[i] != 0 ? 1 : 0;
            }
        }
    }
    set_size_label("draft");
}

void FusionDflashModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_dim = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);

    tok_norm_ = create_tensor(tn("token_embd_norm", "weight", 0), {n_embd}, kTensorNotRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, head_dim * n_head,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_dim * n_head, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {head_dim}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {head_dim}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorNotRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorNotRequired));
        layer.set("out_scale", create_tensor(tn("layer_out_scale", "weight", i), {1}, kTensorNotRequired));
        layer.set("attn_sinks", create_tensor(tn("attn_sinks", "weight", i), {n_head}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionDflashModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionDflashModelGraph>(*this, ubatch, cparams, ffn_act_);
}

} // namespace quant
