// glm_dsa.cpp - GLM-DSA (GLM-5.x) MLA + lightning-indexer decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, glm-dsa). Changed:
// Fusion naming (FusionGlmDsaModel); loaders over FusionArchLoader;
// graph recorded in decompressed MLA form (as the DeepSeek2 builder):
// LoRA Q path, compressed KV latent + shared rope key, per-head
// decompressed K/V, rope on q/k rope slices; full-indexer layers run
// the lightning indexer (NEOX rope + synthesized Hadamard rotation,
// indexer-K cache threaded through kv_in/kv_out) and pass top-k rows
// to sparse attention, shared layers reuse the previous full layer's
// rows; dense lead then MoE with plain shared expert; trailing
// NextN/MTP blocks excluded via nextn_predict_layers; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionGlmDsaModelGraph final : public FusionArchGraphContext {
public:
    FusionGlmDsaModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                           int64_t head_k_mla, int64_t head_v_mla, int64_t indexer_n_head,
                           int64_t indexer_head_size, int64_t indexer_top_k,
                           const std::vector<bool>& indexer_full)
        : FusionArchGraphContext(model, ubatch, cparams),
          head_k_(head_k_mla),
          head_v_(head_v_mla),
          indexer_n_head_(indexer_n_head),
          indexer_head_size_(indexer_head_size),
          indexer_top_k_(indexer_top_k),
          indexer_full_(indexer_full) {
        build();
    }

private:
    int64_t head_k_;
    int64_t head_v_;
    int64_t indexer_n_head_;
    int64_t indexer_head_size_;
    int64_t indexer_top_k_;
    const std::vector<bool>& indexer_full_;

    FusionTensor decompress_per_head(const FusionArchLayer& layer, const char* role, FusionTensor latent,
                                     int64_t n_head) {
        const FusionTensor w = layer.t(role);
        const int64_t tokens = latent.ne_dim(1);
        FusionTensor acc = FusionTensor::absent();
        for (int64_t h = 0; h < n_head; ++h) {
            FusionTensor wh = view_2d(w, w.ne_dim(0), w.ne_dim(1), w.nb_dim(1), h * w.nb_dim(2));
            if (wh.ne_dim(0) != latent.ne_dim(0)) {
                wh = transpose(wh);
            }
            FusionTensor prod = mul_mat(wh, latent);
            FusionTensor part = reshape_3d(prod, prod.ne_dim(0), 1, tokens);
            acc = acc.present ? concat(acc, part, 1) : part;
        }
        return acc;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t kv_lora = hp.n_lora_kv;
        const int64_t rope_dim = hp.n_rot();
        const int64_t nope_dim = head_k_ - rope_dim;

        if (head_k_ <= 0 || head_v_ <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1 ||
            indexer_n_head_ <= 0 || indexer_head_size_ <= 0 || indexer_top_k_ <= 0 ||
            rope_dim > indexer_head_size_) {
            throw std::runtime_error("glm_dsa graph: bad MLA/indexer dims");
        }

        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k_));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();
        (void) inp_out_ids;

        FusionTensor prev_top_k = FusionTensor::absent();
        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            const int64_t n_tokens = cur.ne_dim(1);

            FusionTensor qr = build_lora_mm(layer.t("wq_a"), cur);
            cb(qr, "qr", il);
            qr = build_norm(qr, layer.t("attn_q_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(qr, "qr", il);

            FusionTensor top_k_rows = FusionTensor::absent();
            const bool is_full = il < static_cast<int>(indexer_full_.size()) &&
                                   indexer_full_[static_cast<size_t>(il)];
            if (is_full) {
                if (!layer.has("indexer_attn_q_b") || !layer.has("indexer_attn_k") ||
                    !layer.has("indexer_proj")) {
                    throw std::runtime_error("glm_dsa graph: full indexer layer missing indexer tensors");
                }
                FusionTensor iq = build_lora_mm(layer.t("indexer_attn_q_b"), qr);
                iq = reshape_3d(iq, indexer_head_size_, indexer_n_head_, n_tokens);
                iq = build_rope(iq, inp_pos, il, 0.0f, 2); // indexer rope: NEOX
                cb(iq, "indexer_q", il);
                FusionTensor ik = build_lora_mm(layer.t("indexer_attn_k"), cur);
                ik = build_norm(ik, layer.t("indexer_k_norm"), layer.t("indexer_k_norm_b"),
                                FusionNormType::kLayer, il);
                ik = reshape_3d(ik, indexer_head_size_, 1, n_tokens);
                ik = build_rope(ik, inp_pos, il, 0.0f, 2);
                cb(ik, "indexer_k", il);
                iq = hadamard_rot(iq);
                ik = hadamard_rot(ik);
                cb(iq, "indexer_q", il);
                cb(ik, "indexer_k", il);
                FusionTensor iw = build_lora_mm(layer.t("indexer_proj"), cur);
                iw = scale(iw, 1.0f / std::sqrt(static_cast<float>(indexer_head_size_ * indexer_n_head_)));
                cb(iw, "indexer_weights", il);
                FusionTensor scores = lightning_indexer(iq, ik, iw);
                cb(scores, "indexer_score", il);
                const int64_t kc = std::min<int64_t>(indexer_top_k_, scores.ne_dim(0));
                top_k_rows = top_k(scores, kc, /*causal=*/true);
                cb(top_k_rows, "top_k", il);
                prev_top_k = top_k_rows;
            } else {
                if (!prev_top_k.present) {
                    throw std::runtime_error("glm_dsa graph: shared indexer layer has no previous full layer");
                }
                top_k_rows = prev_top_k;
                cb(top_k_rows, "top_k", il);
            }

            FusionTensor q = build_lora_mm(layer.t("wq_b"), qr);
            q = reshape_3d(q, head_k_, n_head, n_tokens);
            cb(q, "q", il);

            FusionTensor kv_full = build_lora_mm(layer.t("wkv_a_mqa"), cur);
            cb(kv_full, "kv_cmpr_pe", il);
            const int64_t kv_row = kv_full.row_size();
            FusionTensor kv_cmpr = view_2d(kv_full, kv_lora, n_tokens, kv_full.nb_dim(1), 0);
            FusionTensor k_pe = view_3d(kv_full, rope_dim, 1, n_tokens, kv_row, kv_full.nb_dim(1),
                                        kv_lora * kv_full.element_size());
            k_pe = build_rope(k_pe, inp_pos, il);
            cb(k_pe, "k_pe", il);
            kv_cmpr = build_norm(kv_cmpr, layer.t("attn_kv_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);

            FusionTensor k_nope;
            FusionTensor v;
            if (layer.has("wkv_b")) {
                FusionTensor kv = build_lora_mm(layer.t("wkv_b"), kv_cmpr);
                const int64_t kv_head_row = arch_row_size(kv.type, nope_dim + head_v_);
                k_nope = view_3d(kv, nope_dim, n_head, n_tokens, kv_head_row, kv.nb_dim(1), 0);
                v = view_3d(kv, head_v_, n_head, n_tokens, kv_head_row, kv.nb_dim(1),
                            arch_row_size(kv.type, nope_dim));
            } else {
                k_nope = decompress_per_head(layer, "wk_b", kv_cmpr, n_head);
                v = decompress_per_head(layer, "wv_b", kv_cmpr, n_head);
            }
            v = cont(v);
            cb(v, "v_states", il);

            FusionTensor q_nope = view_3d(q, nope_dim, n_head, n_tokens, q.row_size(), q.nb_dim(1), 0);
            FusionTensor q_pe = view_3d(q, rope_dim, n_head, n_tokens, q.row_size(), q.nb_dim(1),
                                        nope_dim * q.element_size());
            q_pe = build_rope(q_pe, inp_pos, il);
            FusionTensor q_states = concat(q_nope, q_pe, 0);
            cb(q_states, "q_states", il);

            FusionTensor k_rep = repeat(k_pe, q_pe);
            FusionTensor k_states = concat(k_nope, k_rep, 0);
            cb(k_states, "k_states", il);

            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q_states, k_states, v, kq_scale, il, true,
                             FusionTensor::absent(), 0, 0.0f, 0.0f, FusionTensor::absent(), false, true,
                             top_k_rows);
            cb(cur, "attn_out", il);

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);
            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(),
                                              FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSilu, hp.expert_weights_norm,
                                                     hp.expert_weights_scale, gating, il);
                cb(moe_out, "ffn_moe_out", il);
                if (layer.has("ffn_gate_shexp")) {
                    FusionTensor shexp = build_ffn(ffn_cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                    layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                    layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                    FusionFfnAct::kSilu, il);
                    cb(shexp, "ffn_shexp", il);
                    cur = add(moe_out, shexp);
                    cb(cur, "ffn_out", il);
                } else {
                    cur = moe_out;
                }
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }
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

void FusionGlmDsaModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, true);
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("attention.key_length_mla", head_k_mla_, false);
    ml.get_u32("attention.value_length_mla", head_v_mla_, false);
    if (head_k_mla_ == 0) head_k_mla_ = hp.n_embd_head_k();
    if (head_v_mla_ == 0) head_v_mla_ = hp.n_embd_head_v();
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    uint32_t wire_gating = 0;
    ml.get_u32("expert_gating_func", wire_gating, false);
    if (wire_gating == 0) wire_gating = 2; // sigmoid default
    hp.expert_gating_func = wire_gating;

    ml.get_u32("attention.indexer_head_count", indexer_n_head_, true);
    ml.get_u32("attention.indexer_key_length", indexer_head_size_, true);
    ml.get_u32("attention.indexer_top_k", indexer_top_k_, true);

    indexer_full_.assign(hp.n_layer(), false);
    const bool pre_5_2 = hp.n_ctx_train < 1048576;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        indexer_full_[il] = pre_5_2 ? true : (il < 3 || (il >= 3 && il < 78 && (il - 2) % 4 == 0));
    }
    std::vector<uint32_t> types_arr;
    if (ml.get_u32_arr("attention.indexer_types", types_arr, false)) {
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            indexer_full_[il] = il < types_arr.size() && types_arr[il] != 0;
        }
    }

    uint32_t n_nextn = 0;
    if (ml.get_u32("nextn_predict_layers", n_nextn, false) && n_nextn > 0) {
        if (n_nextn >= hp.n_layer_all) {
            throw std::runtime_error("glm_dsa: nextn_predict_layers must be < block_count");
        }
        hp.n_layer_all -= n_nextn;
    }

    switch (hp.n_layer()) {
        case 78: set_size_label("744B-A40B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionGlmDsaModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hp.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hp.n_embd_head_v();
    const int64_t rope_dim = hp.n_rot();
    const int64_t nope_dim = head_k - rope_dim;
    const int64_t q_lora = hp.n_lora_q;
    const int64_t kv_lora = hp.n_lora_kv;

    if (head_k <= 0 || head_v <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1 || q_lora <= 0) {
        throw std::runtime_error("glm_dsa: bad MLA dims (head/lora/rope)");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const std::string b = "blk." + std::to_string(i) + ".";
        const uint32_t il = static_cast<uint32_t>(i);

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_q_a_norm", create_tensor(tn("attn_q_a_norm", "weight", i), {q_lora}, kTensorRequired));
        layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));
        layer.set("wq_a", create_tensor(tn("attn_q_a", "weight", i), {n_embd, q_lora}, kTensorRequired));
        layer.set("wq_b", create_tensor(tn("attn_q_b", "weight", i), {q_lora, n_head * head_k}, kTensorRequired));
        layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i), {n_embd, kv_lora + rope_dim},
                                             kTensorRequired));
        if (manifest_ != nullptr && manifest_->tensors.count(b + "attn_kv_b.weight") != 0) {
            layer.set("wkv_b", create_tensor(b + "attn_kv_b.weight", {kv_lora, n_head * (nope_dim + head_v)},
                                             kTensorRequired));
        } else {
            layer.set("wk_b", create_tensor(tn("attn_k_b", "weight", i), {nope_dim, kv_lora, n_head},
                                            kTensorRequired));
            layer.set("wv_b", create_tensor(tn("attn_v_b", "weight", i), {kv_lora, head_v, n_head},
                                            kTensorRequired));
        }
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * head_v, n_embd}, kTensorRequired));

        layer.set("indexer_k_norm", create_tensor(tn("indexer.k_norm", "weight", i),
                                                  {static_cast<int64_t>(indexer_head_size_)}, kTensorNotRequired));
        layer.set("indexer_k_norm_b", create_tensor(tn("indexer.k_norm", "bias", i),
                                                    {static_cast<int64_t>(indexer_head_size_)}, kTensorNotRequired));
        layer.set("indexer_proj", create_tensor(tn("indexer.proj", "weight", i),
                                                {n_embd, static_cast<int64_t>(indexer_n_head_)}, kTensorNotRequired));
        layer.set("indexer_attn_k", create_tensor(tn("indexer.attn_k", "weight", i),
                                                  {n_embd, static_cast<int64_t>(indexer_head_size_)},
                                                  kTensorNotRequired));
        layer.set("indexer_attn_q_b", create_tensor(tn("indexer.attn_q_b", "weight", i),
                                                    {q_lora, static_cast<int64_t>(indexer_n_head_) *
                                                                 static_cast<int64_t>(indexer_head_size_)},
                                                    kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (il < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("glm_dsa: n_expert must be > 0");
            if (hp.n_expert_used == 0) throw std::runtime_error("glm_dsa: n_expert_used must be > 0");
            uint32_t n_ff_exp_u = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u) ? static_cast<int64_t>(n_ff_exp_u)
                                                                  : n_ff / hp.n_expert_used;
            const int64_t n_ff_shexp = n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                    kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert},
                                                       kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                     {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                     {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                                   {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            if (hp.n_expert_shared > 0) {
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i),
                                                          {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i),
                                                          {n_ff_shexp, n_embd}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i),
                                                        {n_embd, n_ff_shexp}, kTensorRequired));
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGlmDsaModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hparams_.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hparams_.n_embd_head_v();
    return std::make_unique<FusionGlmDsaModelGraph>(*this, ubatch, cparams, head_k, head_v,
                                                    static_cast<int64_t>(indexer_n_head_),
                                                    static_cast<int64_t>(indexer_head_size_),
                                                    static_cast<int64_t>(indexer_top_k_), indexer_full_);
}

} // namespace quant
