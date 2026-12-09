// ricursive.cpp - Ricursive decoder with SWA-only RoPE, optional
// elementwise attention gate and value residual (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, ricursive). Changed:
// Fusion naming (FusionRicursiveModel); loaders over FusionArchLoader;
// direct graph (not the shared backbone): per-head Q/K norms before
// rope, optional all-layers sigmoid attention gate, optional value
// residual lerp from the scaled embedding, SwiGLU clamp per layer,
// pre+post norms; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionRicursiveModelGraph final : public FusionArchGraphContext {
public:
    FusionRicursiveModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        const auto& hp = model.hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head_dim = hp.n_embd_head_k();
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_head_dim));

        FusionTensor inpL = build_inp_embd(model.tok_embd());
        if (hp.f_embedding_scale != 0.0f) {
            inpL = scale(inpL, hp.f_embedding_scale);
        }
        // Value residual source: the (scaled) embedding output.
        FusionTensor inp_vres = inpL;
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int ilu = 0; ilu < n_layer; ++ilu) {
            const uint32_t il = static_cast<uint32_t>(ilu);
            t_layer_inp.at(static_cast<size_t>(ilu)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model.layer(ilu);

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(),
                                          FusionNormType::kRms, ilu);
            cb(cur, "attn_norm", ilu);
            FusionTensor attn_in = cur;

            FusionTensor q = mul_mat(layer.t("wq"), attn_in);
            FusionTensor k = mul_mat(layer.t("wk"), attn_in);
            FusionTensor v_in = attn_in;
            if (layer.has("attn_vres_lambda")) {
                FusionTensor mix = sigmoid(layer.t("attn_vres_lambda"));
                v_in = add(inp_vres, mul(sub(attn_in, inp_vres), mix));
                cb(v_in, "vres_in", ilu);
            }
            FusionTensor v = mul_mat(layer.t("wv"), v_in);

            const int64_t n_tok = cur.ne_dim(1);
            q = reshape_3d(q, n_head_dim, hp.n_head(), n_tok);
            k = reshape_3d(k, n_head_dim, hp.n_head_kv(il), n_tok);
            v = reshape_3d(v, hp.n_embd_head_v(), hp.n_head_kv(il), n_tok);
            q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, ilu);
            k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, ilu);
            cb(q, "Qcur_normed", ilu);
            cb(k, "Kcur_normed", ilu);
            if (hp.has_rope(il)) {
                q = build_rope(q, inp_pos, ilu);
                k = build_rope(k, inp_pos, ilu);
            }
            cb(q, "Qcur", ilu);
            cb(k, "Kcur", ilu);
            cb(v, "Vcur", ilu);

            cur = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, ilu, true,
                             FusionTensor::absent(), hp.swa_window(il));
            cb(cur, "attn_out", ilu);

            if (ilu == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
                if (layer.has("wqkv_gate")) {
                    attn_in = get_rows(attn_in, inp_out_ids);
                }
            }

            if (layer.has("wqkv_gate")) {
                FusionTensor gate = sigmoid(mul_mat(layer.t("wqkv_gate"), attn_in));
                cb(gate, "attn_gate", ilu);
                cur = mul(cur, gate);
                cb(cur, "attn_gated", ilu);
            }
            cur = mul_mat(layer.t("wo"), cur);

            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, ilu);
            cb(cur, "attn_post_norm", ilu);
            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", ilu);

            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, ilu);
            cb(cur, "ffn_norm", ilu);
            FusionTensor gate = mul_mat(layer.t("ffn_gate"), cur);
            FusionTensor up = mul_mat(layer.t("ffn_up"), cur);
            const float clamp_limit = hp.swiglu_clamp_at(il);
            cur = clamp_limit > 0.0f ? swiglu_clamp(gate, up, clamp_limit) : swiglu_split(gate, up);
            cb(cur, "ffn_swiglu", ilu);
            cur = mul_mat(layer.t("ffn_down"), cur);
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

void FusionRicursiveModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    float emb_scale = 0.0f;
    if (ml.get_f32("embedding_scale", emb_scale, false)) {
        hp.f_embedding_scale = emb_scale;
    }

    // SwiGLU clamp: scalar (broadcast) or per-layer float array.
    {
        const uint32_t n_layer = hp.n_layer();
        hp.swiglu_clamp_arr.assign(n_layer, 0.0f);
        if (const FusionKvValue* v = ml.file.find_kv(ml.key("swiglu_clamp"))) {
            if (v->kind == FusionKvValue::Kind::kF32 || v->kind == FusionKvValue::Kind::kF64) {
                hp.swiglu_clamp_arr.assign(n_layer, static_cast<float>(v->f64));
            } else if (v->kind == FusionKvValue::Kind::kArrF32) {
                if (v->arr_f32.size() != n_layer) {
                    throw std::runtime_error("ricursive: swiglu_clamp array length mismatch");
                }
                hp.swiglu_clamp_arr = v->arr_f32;
            } else {
                throw std::runtime_error("ricursive: swiglu_clamp must be float or float array");
            }
        }
        for (uint32_t il = 0; il < n_layer; ++il) {
            const float c = hp.swiglu_clamp_arr[il];
            if (!std::isfinite(c) || c < 0.0f) {
                throw std::runtime_error("ricursive: swiglu_clamp must be finite and non-negative");
            }
        }
    }

    if (hp.n_embd_head_k() != hp.n_embd_head_v()) {
        throw std::runtime_error("ricursive: key_length and value_length must be equal");
    }

    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    if (hp.n_swa == 0) {
        throw std::runtime_error("ricursive: sliding_window must be > 0");
    }
    if (const FusionKvValue* pat = ml.file.find_kv(ml.key("attention.sliding_window_pattern"));
        pat != nullptr && pat->kind == FusionKvValue::Kind::kArrU32) {
        if (pat->arr_u32.size() != hp.n_layer()) {
            throw std::runtime_error("ricursive: sliding_window_pattern length mismatch");
        }
        hp.is_swa_impl.assign(hp.n_layer(), 0);
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            hp.is_swa_impl[il] = pat->arr_u32[il] != 0 ? 1 : 0;
        }
    } else {
        load_swa_pattern(ml, hp, 5);
    }
    bool any_swa = false;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) any_swa = any_swa || hp.is_swa(il);
    if (!any_swa) {
        throw std::runtime_error("ricursive: no sliding window layer (no positional encoding)");
    }

    hp.rope_pattern = hp.is_swa_impl;
    std::vector<uint32_t> rope_arr;
    if (ml.get_u32_arr("attention.rope_pattern", rope_arr, false)) {
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            const bool has = il < rope_arr.size() && rope_arr[il] != 0;
            if (has != hp.is_swa(il)) {
                throw std::runtime_error("ricursive: rope_pattern must match sliding_window_pattern");
            }
        }
    }

    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);

    switch (hp.n_layer()) {
        case 80: set_size_label("65B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionRicursiveModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_embd_q = static_cast<int64_t>(hp.n_embd_head_k()) * hp.n_head();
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
        const int64_t head_k = hp.n_embd_head_k();
        const int64_t head_v = hp.n_embd_head_v();

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("wq", create_tensor(tn("attn_q", "weight", i), {n_embd, n_embd_q}, kTensorRequired));
        layer.set("wk", create_tensor(tn("attn_k", "weight", i),
                                      {n_embd, static_cast<int64_t>(hp.n_embd_k_gqa(il))}, kTensorRequired));
        layer.set("wv", create_tensor(tn("attn_v", "weight", i),
                                      {n_embd, static_cast<int64_t>(hp.n_embd_v_gqa(il))}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_q, n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {head_k}, kTensorRequired));
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_embd_q}, kTensorNotRequired));
        layer.set("attn_vres_lambda", create_tensor(tn("attn_vres_lambda", "weight", i), {1}, kTensorNotRequired));
        (void) head_v;
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
    }

    // Gate and value-residual are per-model switches: all layers or none.
    if (n_layer > 1) {
        const bool gate0 = layers_.at(0).has("wqkv_gate");
        const bool vres0 = layers_.at(0).has("attn_vres_lambda");
        for (int i = 1; i < n_layer; ++i) {
            if (layers_.at(static_cast<size_t>(i)).has("wqkv_gate") != gate0 ||
                layers_.at(static_cast<size_t>(i)).has("attn_vres_lambda") != vres0) {
                throw std::runtime_error("ricursive: attn_gate/attn_vres_lambda must be present "
                                         "in all layers or none");
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionRicursiveModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionRicursiveModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
