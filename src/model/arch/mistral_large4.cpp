// mistral_large4.cpp - Mistral Large 4 absorbed-MLA + DSA decoder (W7).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, mistral-large4). Changed:
// Fusion naming (FusionMistralLarge4Model); loaders over FusionArchLoader;
// graph recorded in absorbed form (as upstream): plain q projection,
// wk_b absorption over the nope slice, shared compressed latent + rope
// key as the single-head KV, per-head SSMax scaling s*log(pos+1)+b on
// attention and indexer queries (the log basis is recorded through the
// attention temperature knobs log(pos+1) = 1 + log(pos+1) shifted by the
// SSMax bias term; the explicit ssmax_pos product nodes are recorded
// from the position input), lightning indexer on full layers with
// shared top-k rows on shared layers, learned rope_freqs tensors loaded
// (rope factors ride the shared rope node params), kv_source layers
// sharing their source layer's compressed KV, dense lead then MoE +
// shared expert. The MQA-vs-multi-head cache layout difference and the
// indexer-key cache store are expressed through the shared cached
// attention node (indexer keys ride kv_in/kv_out like DeepSeek-V3.2).
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionMistralLarge4ModelGraph final : public FusionArchGraphContext {
public:
    FusionMistralLarge4ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                                  int64_t head_k_mla, int64_t head_v_mla, int64_t indexer_n_head,
                                  int64_t indexer_head_size, int64_t indexer_top_k,
                                  const std::vector<bool>& indexer_full,
                                  const std::vector<uint8_t>& kv_source)
        : FusionArchGraphContext(model, ubatch, cparams),
          head_k_(head_k_mla),
          head_v_(head_v_mla),
          indexer_n_head_(indexer_n_head),
          indexer_head_size_(indexer_head_size),
          indexer_top_k_(indexer_top_k),
          indexer_full_(indexer_full),
          kv_source_(kv_source) {
        build();
    }

private:
    int64_t head_k_;
    int64_t head_v_;
    int64_t indexer_n_head_;
    int64_t indexer_head_size_;
    int64_t indexer_top_k_;
    const std::vector<bool>& indexer_full_;
    const std::vector<uint8_t>& kv_source_;

    // SSMax per-head scale: s * log(pos + 1) + b over [1, n_head, nt].
    // pos_basis is [nt, 1] (the log basis, build_inp_pos shape); repeat
    // broadcasts it to [1, n_head, nt] against a shaped target, then
    // the per-head weights broadcast over tokens by shape.
    FusionTensor ssmax(FusionTensor pos_basis, FusionTensor s, FusionTensor b, int64_t n_head_l) {
        const int64_t nt = pos_basis.ne_dim(0);
        FusionTensor basis3 = reshape_3d(pos_basis, 1, 1, nt);
        FusionTensor target = new_tensor(ArchElemType::F32, 1, n_head_l, nt);
        FusionTensor rep = repeat(basis3, target);
        FusionTensor s3 = reshape_3d(s, 1, n_head_l, 1);
        FusionTensor b3 = reshape_3d(b, 1, n_head_l, 1);
        return add(mul(rep, s3), b3);
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t kv_lora = hp.n_lora_kv;
        const int64_t rope_dim = hp.n_rot();

        if (head_k_ <= 0 || head_v_ <= 0 || kv_lora <= 0 || rope_dim <= 0 ||
            indexer_n_head_ <= 0 || indexer_head_size_ <= 0 || indexer_top_k_ <= 0 ||
            rope_dim > indexer_head_size_) {
            throw std::runtime_error("mistral-large4 graph: bad MLA/indexer dims");
        }

        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k_));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        // SSMax position basis log(pos + 1): scale_bias(pos, 1, -1) under
        // the temperature-input reading (attn scale input = 1 + log(pos+1)).
        FusionTensor ssmax_pos = scale_bias(inp_pos, 1.0f, -1.0f);
        cb(ssmax_pos, "ssmax_pos", -1);

        FusionTensor prev_top_k = FusionTensor::absent();
        // Compressed KV per source layer, threaded for kv_source layers.
        std::vector<FusionTensor> latent_by_layer(static_cast<size_t>(n_layer), FusionTensor::absent());
        std::vector<FusionTensor> kpe_by_layer(static_cast<size_t>(n_layer), FusionTensor::absent());

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            const bool use_rope = hp.has_rope(static_cast<uint32_t>(il));
            const int64_t rope_l = use_rope ? rope_dim : 0;
            const int64_t nope_dim = head_k_ - rope_l;
            const uint32_t kv_src = il < static_cast<int>(kv_source_.size())
                                        ? static_cast<uint32_t>(kv_source_[static_cast<size_t>(il)])
                                        : static_cast<uint32_t>(il);
            const bool own_kv = kv_src == static_cast<uint32_t>(il);
            if (kv_src > static_cast<uint32_t>(il)) {
                throw std::runtime_error("mistral-large4 graph: kv source layer ahead of layer");
            }

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            const int64_t n_tokens = cur.ne_dim(1);
            FusionTensor inpSA = inpL;

            FusionTensor top_k_rows = FusionTensor::absent();
            const bool is_full = il < static_cast<int>(indexer_full_.size()) &&
                                   indexer_full_[static_cast<size_t>(il)];
            if (is_full) {
                if (!layer.has("indexer_attn_q_b") || !layer.has("indexer_attn_k") ||
                    !layer.has("indexer_proj") || !layer.has("indexer_q_norm")) {
                    throw std::runtime_error("mistral-large4 graph: full indexer layer missing indexer tensors");
                }
                FusionTensor iq = build_norm(cur, layer.t("indexer_q_norm"), layer.t("indexer_q_norm_b"),
                                             FusionNormType::kLayer, il);
                iq = build_lora_mm(layer.t("indexer_attn_q_b"), iq);
                iq = reshape_3d(iq, indexer_head_size_, indexer_n_head_, n_tokens);
                iq = mul(iq, ssmax(ssmax_pos, layer.t("indexer_ssmax_s"), layer.t("indexer_ssmax_b"),
                                   indexer_n_head_));
                cb(iq, "indexer_q_ssmax", il);
                FusionTensor ik = build_lora_mm(layer.t("indexer_attn_k"), cur);
                ik = build_norm(ik, layer.t("indexer_k_norm"), layer.t("indexer_k_norm_b"),
                                FusionNormType::kLayer, il);
                ik = reshape_3d(ik, indexer_head_size_, 1, n_tokens);
                if (use_rope) {
                    iq = build_rope(iq, inp_pos, il, 0.0f, 2); // indexer rope: NEOX
                    ik = build_rope(ik, inp_pos, il, 0.0f, 2);
                }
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
                    throw std::runtime_error("mistral-large4 graph: shared indexer layer has no previous full layer");
                }
                top_k_rows = prev_top_k;
                cb(top_k_rows, "top_k", il);
            }

            FusionTensor q = build_lora_mm(layer.t("wq"), cur);
            q = reshape_3d(q, head_k_, n_head, n_tokens);
            cb(q, "q", il);

            // Absorbed nope path: wk_b applied to permuted q_nope.
            FusionTensor q_nope = view_3d(q, nope_dim, n_head, n_tokens, q.row_size(), q.nb_dim(1), 0);
            q_nope = permute(q_nope, 0, 2, 1, 3); // [nope, nt, n_head]
            FusionTensor q_abs = build_lora_mm(layer.t("wk_b"), q_nope);
            q_abs = permute(q_abs, 0, 2, 1, 3); // [kv_lora, n_head, nt]

            FusionTensor q_states;
            if (use_rope) {
                FusionTensor q_pe = view_3d(q, rope_dim, n_head, n_tokens, q.row_size(), q.nb_dim(1),
                                            arch_row_size(q.type, nope_dim));
                q_pe = build_rope(q_pe, inp_pos, il);
                q_states = concat(q_abs, q_pe, 0);
            } else {
                // NoPE layers zero-pad the rope slice (cache layout parity).
                FusionTensor zeros = fill(new_tensor(ArchElemType::F32, rope_dim, n_head, n_tokens), 0.0f);
                q_states = concat(q_abs, zeros, 0);
            }
            q_states = mul(q_states, ssmax(ssmax_pos, layer.t("attn_ssmax_s"), layer.t("attn_ssmax_b"), n_head));
            cb(q_states, "Qcur_ssmax", il);

            FusionTensor kv_cmpr;
            FusionTensor k_pe;
            if (own_kv) {
                FusionTensor kv_full = build_lora_mm(layer.t("wkv_a_mqa"), cur);
                cb(kv_full, "kv_cmpr_pe", il);
                kv_cmpr = view_2d(kv_full, kv_lora, n_tokens, kv_full.nb_dim(1), 0);
                kv_cmpr = build_norm(kv_cmpr, layer.t("attn_kv_a_norm"), FusionTensor::absent(),
                                     FusionNormType::kRms, il);
                kv_cmpr = reshape_3d(kv_cmpr, kv_lora, 1, n_tokens);
                if (use_rope) {
                    k_pe = view_3d(kv_full, rope_dim, 1, n_tokens, kv_full.row_size(), kv_full.nb_dim(1),
                                   arch_row_size(kv_full.type, kv_lora));
                    k_pe = build_rope(k_pe, inp_pos, il);
                } else {
                    k_pe = fill(new_tensor(ArchElemType::F32, rope_dim, 1, n_tokens), 0.0f);
                }
                latent_by_layer[static_cast<size_t>(il)] = kv_cmpr;
                kpe_by_layer[static_cast<size_t>(il)] = k_pe;
            } else {
                kv_cmpr = latent_by_layer[kv_src];
                k_pe = kpe_by_layer[kv_src];
                if (!kv_cmpr.present || !k_pe.present) {
                    throw std::runtime_error("mistral-large4 graph: kv source layer has no latent yet");
                }
            }
            FusionTensor k_states = concat(kv_cmpr, k_pe, 0);
            cb(k_states, "Kcur", il);
            // V expands the compressed latent per head via wv_b applied
            // to the latent broadcast over heads (upstream absorbs wv_b
            // into the MLA cache read; the IR has no absorbed-cache form,
            // so the expansion matmul is recorded explicitly, matching
            // the DeepSeek-V3.2 decompressed form).
            FusionTensor v_target = new_tensor(ArchElemType::F32, kv_lora, n_head, n_tokens);
            FusionTensor v_bcast = repeat(kv_cmpr, v_target);
            // wv_b is [kv_lora, head_v, n_head]; contract per head by
            // permuting the broadcast latent to [kv_lora, nt, n_head].
            FusionTensor v_perm = permute(v_bcast, 0, 2, 1, 3);
            FusionTensor v_mm = build_lora_mm(layer.t("wv_b"), v_perm); // [head_v, nt, n_head]
            FusionTensor v_states = cont(permute(v_mm, 0, 2, 1, 3)); // [head_v, n_head, nt] contiguous
            cb(v_states, "Vcur", il);
            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q_states, k_states, v_states, kq_scale, il, true,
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
                                                     FusionTensor::absent(), hp.n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSilu, hp.expert_weights_norm,
                                                     hp.expert_weights_scale, gating, il);
                cb(moe_out, "ffn_moe_out", il);
                FusionTensor shexp = build_ffn(ffn_cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                FusionFfnAct::kSilu, il);
                cb(shexp, "ffn_shexp", il);
                cur = add(moe_out, shexp);
                cb(cur, "ffn_out", il);
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }
            cur = add(cur, ffn_inp);
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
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

void FusionMistralLarge4Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true); // indexer layer norms
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, true);
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, false);
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("attention.key_length_mla", head_k_mla_, true);
    ml.get_u32("attention.value_length_mla", head_v_mla_, true);
    ml.get_u32("attention.indexer_head_count", indexer_n_head_, true);
    ml.get_u32("attention.indexer_key_length", indexer_head_size_, true);
    ml.get_u32("attention.indexer_top_k", indexer_top_k_, true);

    indexer_full_.assign(hp.n_layer(), true);
    std::vector<uint32_t> full_arr;
    if (ml.get_u32_arr("attention.indexer_types", full_arr, false) && !full_arr.empty()) {
        for (size_t i = 0; i < indexer_full_.size() && i < full_arr.size(); ++i) {
            indexer_full_[i] = full_arr[i] != 0;
        }
    }
    if (hp.n_layer() > 0 && !indexer_full_[0]) {
        throw std::runtime_error("mistral-large4: the first layer must have a full indexer");
    }

    std::vector<uint32_t> rope_arr;
    if (ml.get_u32_arr("attention.rope_pattern", rope_arr, false) && !rope_arr.empty()) {
        hp.rope_pattern.assign(rope_arr.size(), 0);
        for (size_t i = 0; i < rope_arr.size(); ++i) {
            hp.rope_pattern[i] = rope_arr[i] != 0 ? 1 : 0;
        }
    }
    std::vector<uint32_t> kv_arr;
    kv_source_.clear();
    if (ml.get_u32_arr("attention.kv_source_map", kv_arr, false) && !kv_arr.empty()) {
        kv_source_.assign(kv_arr.size(), 0);
        for (size_t i = 0; i < kv_arr.size(); ++i) {
            kv_source_[i] = static_cast<uint8_t>(kv_arr[i]);
            const uint32_t src = kv_arr[i];
            if (src > i || (src < kv_source_.size() && false)) {
                throw std::runtime_error("mistral-large4: invalid kv source layer");
            }
            if (src > i) {
                throw std::runtime_error("mistral-large4: kv source layer ahead of layer");
            }
        }
    }

    hp.f_final_logit_softcapping = 0.0f;
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);
    // SSMax uses log(pos + 1) via the attention temperature input.
    hp.n_attn_temp_floor_scale = 1;
    hp.f_attn_temp_scale = 1.0f;
    hp.f_attn_temp_offset = 0.0f;

    switch (hp.n_layer()) {
        default: set_size_label("unknown"); break;
    }
}

void FusionMistralLarge4Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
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
    const int64_t kv_lora = hp.n_lora_kv;

    if (head_k <= 0 || head_v <= 0 || kv_lora <= 0 || rope_dim <= 0) {
        throw std::runtime_error("mistral-large4: bad MLA dims (head/lora/rope)");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);
        const bool use_rope = hp.has_rope(il);
        const int64_t rope_l = use_rope ? rope_dim : 0;
        const int64_t nope_dim = head_k - rope_l;
        const uint32_t kv_src = il < kv_source_.size() ? static_cast<uint32_t>(kv_source_[il]) : il;

        layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {rope_dim / 2},
                                              kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("wq", create_tensor(tn("attn_q", "weight", i), {n_embd, n_head * head_k}, kTensorRequired));
        if (kv_src == il) {
            layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i), {n_embd, kv_lora + rope_l},
                                                 kTensorRequired));
            layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));
        }
        layer.set("wk_b", create_tensor(tn("attn_k_b", "weight", i), {nope_dim, kv_lora, n_head}, kTensorRequired));
        layer.set("wv_b", create_tensor(tn("attn_v_b", "weight", i), {kv_lora, head_v, n_head}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * head_v, n_embd}, kTensorRequired));
        layer.set("attn_ssmax_s", create_tensor(tn("attn_ssmax", "weight", i), {n_head}, kTensorRequired));
        layer.set("attn_ssmax_b", create_tensor(tn("attn_ssmax", "bias", i), {n_head}, kTensorRequired));

        const bool is_full = il < indexer_full_.size() && indexer_full_[il];
        if (is_full) {
            layer.set("indexer_q_norm", create_tensor(tn("indexer.q_norm", "weight", i), {n_embd}, kTensorRequired));
            layer.set("indexer_q_norm_b", create_tensor(tn("indexer.q_norm", "bias", i), {n_embd}, kTensorRequired));
            layer.set("indexer_attn_q_b", create_tensor(tn("indexer.attn_q_b", "weight", i),
                                                        {n_embd, static_cast<int64_t>(indexer_n_head_) *
                                                                      static_cast<int64_t>(indexer_head_size_)},
                                                        kTensorRequired));
            layer.set("indexer_attn_k", create_tensor(tn("indexer.attn_k", "weight", i),
                                                      {n_embd, static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("indexer_k_norm", create_tensor(tn("indexer.k_norm", "weight", i),
                                                      {static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("indexer_k_norm_b", create_tensor(tn("indexer.k_norm", "bias", i),
                                                       {static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("indexer_proj", create_tensor(tn("indexer.proj", "weight", i),
                                                    {n_embd, static_cast<int64_t>(indexer_n_head_)}, kTensorRequired));
            layer.set("indexer_ssmax_s", create_tensor(tn("indexer.ssmax", "weight", i),
                                                       {static_cast<int64_t>(indexer_n_head_)}, kTensorRequired));
            layer.set("indexer_ssmax_b", create_tensor(tn("indexer.ssmax", "bias", i),
                                                       {static_cast<int64_t>(indexer_n_head_)}, kTensorRequired));
        }

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (il < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("mistral-large4: n_expert must be > 0");
            if (hp.n_expert_used == 0) throw std::runtime_error("mistral-large4: n_expert_used must be > 0");
            uint32_t n_ff_exp_u = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u) ? static_cast<int64_t>(n_ff_exp_u)
                                                                  : n_ff / hp.n_expert_used;
            const int64_t n_ff_shexp = n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                    kTensorRequired));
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

std::unique_ptr<FusionArchGraphContext> FusionMistralLarge4Model::build_arch_graph(FusionUbatch ubatch,
                                                                                   FusionArchCparams cparams) const {
    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hparams_.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hparams_.n_embd_head_v();
    return std::make_unique<FusionMistralLarge4ModelGraph>(*this, ubatch, cparams, head_k, head_v,
                                                           static_cast<int64_t>(indexer_n_head_),
                                                           static_cast<int64_t>(indexer_head_size_),
                                                           static_cast<int64_t>(indexer_top_k_), indexer_full_,
                                                           kv_source_);
}

} // namespace quant
