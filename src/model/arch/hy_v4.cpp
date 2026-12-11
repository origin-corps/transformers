// hy_v4.cpp - Hunyuan-V4 iHC + absorbed-MLA decoder (W7).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, hy-v4). Changed:
// Fusion naming (FusionHyV4Model); loaders over FusionArchLoader;
// graph recorded on the Fusion IR: independent hyper-connection
// streams (pre-reduce / post-distribute round trip, no sinkhorn comb;
// hc_fn makes only 2*hc coefficients), absorbed MLA (wk_b absorption
// over the nope slice, shared compressed latent + rope key as
// single-head KV, wv_b expansion recorded explicitly as in the
// DeepSeek-V3.2 decompressed form), per-head sigmoid output gate
// before wo, optional DSA lightning indexer (full layers own it,
// shared layers reuse top-k rows; indexer keys ride the cached
// attention like DeepSeek-V3.2), dense lead then MoE + shared expert
// with routed-only SwiGLU clamp limits, hc head collapse. C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionHyV4ModelGraph final : public FusionArchGraphContext {
public:
    FusionHyV4ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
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

    // iHC pre: mixes [2*hc, nt] -> pre collapse weights + post gate.
    void hc_pre_mixes(FusionTensor x, FusionTensor fn, FusionTensor scale_w, FusionTensor base, int il,
                      FusionTensor& pre, FusionTensor& post) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = x.ne_dim(2);
        const float eps = hp.dsv4_hc_eps;
        FusionTensor flat = reshape_2d(x, hc * hp.n_embd, nt);
        FusionTensor flat_norm = rms_norm(flat, hp.f_norm_rms_eps);
        FusionTensor mixes = build_lora_mm(fn, flat_norm);
        cb(mixes, "hc_mixes", il);
        auto affine = [&](int64_t offset, int64_t si) {
            FusionTensor z = view_2d(mixes, hc, nt, mixes.nb_dim(1), offset * mixes.nb_dim(0));
            FusionTensor a = view_1d(scale_w, 1, si * scale_w.element_size());
            FusionTensor b = view_1d(base, hc, offset * base.element_size());
            return add(mul(z, a), b);
        };
        pre = scale_bias(sigmoid(affine(0, 0)), 1.0f, eps);
        cb(pre, "hc_pre", il);
        post = scale_bias(scale(sigmoid(affine(hc, 1)), hp.hc_magnitude), 1.0f, eps);
        cb(post, "hc_post_gate", il);
    }

    // iHC post: each stream = residual_i + post_i * branch.
    FusionTensor hc_post_i(FusionTensor branch, FusionTensor residual, FusionTensor post) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = branch.ne_dim(1);
        FusionTensor out = FusionTensor::absent();
        for (int64_t i = 0; i < hc; ++i) {
            FusionTensor res_i = view_2d(residual, hp.n_embd, nt, residual.nb_dim(2), i * residual.nb_dim(1));
            FusionTensor post_i = view_2d(post, 1, nt, post.nb_dim(1), i * post.element_size());
            FusionTensor cur = add(res_i, mul(branch, post_i));
            cur = reshape_3d(cur, hp.n_embd, 1, nt);
            out = out.present ? concat(out, cur, 1) : cur;
        }
        return out;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t kv_lora = hp.n_lora_kv;
        const int64_t rope_dim = hp.n_rot();
        const int64_t nope_dim = head_k_ - rope_dim;
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = n_tokens();
        const bool is_dsa = indexer_top_k_ > 0;

        if (head_k_ <= 0 || head_v_ <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1 || hc <= 0) {
            throw std::runtime_error("hy-v4 graph: bad MLA/HC dims");
        }
        if (is_dsa && (indexer_n_head_ <= 0 || indexer_head_size_ <= rope_dim)) {
            throw std::runtime_error("hy-v4 graph: bad indexer dims");
        }
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k_));
        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);

        FusionTensor inp = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor streams = reshape_3d(inp, hp.n_embd, 1, nt);
        {
            FusionTensor target = new_tensor(ArchElemType::F32, hp.n_embd, hc, nt);
            streams = repeat(streams, target);
        }
        cb(streams, "hc_init", -1);

        FusionTensor prev_top_k = FusionTensor::absent();

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            if (il < static_cast<int>(t_layer_inp.size())) {
                t_layer_inp.at(static_cast<size_t>(il)) = streams;
            }

            FusionTensor residual = streams;
            FusionTensor pre, post;
            hc_pre_mixes(streams, layer.t("hc_attn_fn"), layer.t("hc_attn_scale"), layer.t("hc_attn_base"), il,
                         pre, post);
            FusionTensor cur = hc_pre(streams, pre);
            cur = build_norm(cur, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            FusionTensor qr = build_lora_mm(layer.t("wq_a"), cur);
            qr = build_norm(qr, layer.t("attn_q_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(qr, "qr_norm", il);

            FusionTensor top_k_rows = FusionTensor::absent();
            if (is_dsa) {
                const bool is_full = il < static_cast<int>(indexer_full_.size()) &&
                                       indexer_full_[static_cast<size_t>(il)];
                if (is_full) {
                    if (!layer.has("indexer_attn_q_b") || !layer.has("indexer_attn_k") ||
                        !layer.has("indexer_proj")) {
                        throw std::runtime_error("hy-v4 graph: full indexer layer missing indexer tensors");
                    }
                    FusionTensor iq = build_lora_mm(layer.t("indexer_attn_q_b"), qr);
                    iq = reshape_3d(iq, indexer_head_size_, indexer_n_head_, nt);
                    iq = build_rope(iq, inp_pos, il, 0.0f, 2);
                    cb(iq, "indexer_q", il);
                    FusionTensor ik = build_lora_mm(layer.t("indexer_attn_k"), cur);
                    ik = build_norm(ik, layer.t("indexer_k_norm"), layer.t("indexer_k_norm_b"),
                                   FusionNormType::kLayer, il);
                    ik = reshape_3d(ik, indexer_head_size_, 1, nt);
                    ik = build_rope(ik, inp_pos, il, 0.0f, 2);
                    cb(ik, "indexer_k", il);
                    // Upstream skips the Hadamard rotation (orthogonal);
                    // recorded here for parity with DeepSeek-V3.2.
                    iq = hadamard_rot(iq);
                    ik = hadamard_rot(ik);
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
                        throw std::runtime_error("hy-v4 graph: shared indexer layer has no previous full layer");
                    }
                    top_k_rows = prev_top_k;
                    cb(top_k_rows, "top_k", il);
                }
            }

            FusionTensor q = build_lora_mm(layer.t("wq_b"), qr);
            q = reshape_3d(q, head_k_, n_head, nt);
            cb(q, "q", il);

            FusionTensor q_nope = view_3d(q, nope_dim, n_head, nt, q.row_size(), q.nb_dim(1), 0);
            FusionTensor q_pe = view_3d(q, rope_dim, n_head, nt, q.row_size(), q.nb_dim(1),
                                        arch_row_size(q.type, nope_dim));
            q_pe = build_rope(q_pe, inp_pos, il);
            cb(q_pe, "q_pe", il);
            q_nope = permute(q_nope, 0, 2, 1, 3);
            FusionTensor q_abs = build_lora_mm(layer.t("wk_b"), q_nope);
            q_abs = permute(q_abs, 0, 2, 1, 3);
            FusionTensor q_states = concat(q_abs, q_pe, 0);
            cb(q_states, "Qcur", il);

            FusionTensor kv_full = build_lora_mm(layer.t("wkv_a_mqa"), cur);
            cb(kv_full, "kv_cmpr_pe", il);
            FusionTensor kv_cmpr = view_2d(kv_full, kv_lora, nt, kv_full.nb_dim(1), 0);
            FusionTensor k_pe = view_3d(kv_full, rope_dim, 1, nt, kv_full.row_size(), kv_full.nb_dim(1),
                                        arch_row_size(kv_full.type, kv_lora));
            k_pe = build_rope(k_pe, inp_pos, il);
            cb(k_pe, "k_pe", il);
            kv_cmpr = build_norm(kv_cmpr, layer.t("attn_kv_a_norm"), FusionTensor::absent(),
                                 FusionNormType::kRms, il);
            kv_cmpr = reshape_3d(kv_cmpr, kv_lora, 1, nt);
            FusionTensor k_states = concat(kv_cmpr, k_pe, 0);
            cb(k_states, "Kcur", il);

            // V expands the latent per head via wv_b (explicit form).
            FusionTensor v_target = new_tensor(ArchElemType::F32, kv_lora, n_head, nt);
            FusionTensor v_bcast = repeat(kv_cmpr, v_target);
            FusionTensor v_perm = permute(v_bcast, 0, 2, 1, 3);
            FusionTensor v_mm = build_lora_mm(layer.t("wv_b"), v_perm);
            FusionTensor v_states = cont(permute(v_mm, 0, 2, 1, 3));
            cb(v_states, "Vcur", il);

            FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q_states,
                                                k_states, v_states, kq_scale, il, true, layer.t("attn_sinks"),
                                                0, 0.0f, 0.0f, FusionTensor::absent(), false, true, top_k_rows);
            cb(attn_core, "attn_kqv", il);

            FusionTensor gate = sigmoid(build_lora_mm(layer.t("wqkv_gate"), cur));
            cb(gate, "attn_gate", il);
            attn_core = mul(attn_core, gate);
            cb(attn_core, "attn_gated", il);
            cur = build_lora_mm(layer.t("wo"), attn_core);
            cb(cur, "attn_out", il);

            streams = hc_post_i(cur, residual, post);
            cb(streams, "hc_attn_out", il);

            residual = streams;
            hc_pre_mixes(streams, layer.t("hc_ffn_fn"), layer.t("hc_ffn_scale"), layer.t("hc_ffn_base"), il,
                         pre, post);
            cur = hc_pre(streams, pre);
            cur = build_norm(cur, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                const float clamp_limit = hp.swiglu_clamp_at(static_cast<uint32_t>(il));
                FusionTensor moe_out = build_moe_ffn(cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSilu, hp.expert_weights_norm,
                                                     hp.expert_weights_scale, gating, il,
                                                     FusionTensor::absent(), FusionTensor::absent(),
                                                     FusionTensor::absent(), FusionTensor::absent(),
                                                     false, 0.0f, clamp_limit);
                cb(moe_out, "ffn_moe_out", il);
                FusionTensor shexp = build_ffn(cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                FusionFfnAct::kSilu, il);
                cb(shexp, "ffn_shexp", il);
                cur = add(moe_out, shexp);
                cb(cur, "ffn_out", il);
            } else {
                cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }
            streams = hc_post_i(cur, residual, post);
            streams = build_cvec(streams, il);
            cb(streams, "l_out", il);
        }

        // HC head collapse, then output norm + projection.
        FusionTensor result;
        {
            FusionTensor flat = reshape_2d(streams, hc * hp.n_embd, nt);
            FusionTensor flat_norm = rms_norm(flat, hp.f_norm_rms_eps);
            FusionTensor mixes = build_lora_mm(model().hc_head_fn(), flat_norm);
            cb(mixes, "hc_head_mixes", -1);
            FusionTensor head_pre = scale_bias(
                sigmoid(add(mul(mixes, view_1d(model().hc_head_scale(), 1, 0)), model().hc_head_base())),
                1.0f, hp.dsv4_hc_eps);
            cb(head_pre, "hc_head_pre", -1);
            result = hc_pre(streams, head_pre);
        }
        cb(result, "hc_head", -1);
        result = build_norm(result, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;
        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionHyV4Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, true);
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("attention.key_length_mla", head_k_mla_, true);
    ml.get_u32("attention.value_length_mla", head_v_mla_, true);
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    uint32_t wire_gating = 0;
    ml.get_u32("expert_gating_func", wire_gating, false);
    hp.expert_gating_func = wire_gating;
    {
        std::vector<float> clamp_arr;
        if (ml.get_f32_arr("swiglu_clamp_exp", clamp_arr, false)) {
            hp.swiglu_clamp_arr = clamp_arr;
            if (hp.swiglu_clamp_arr.size() == 1 && hp.n_layer() > 1) {
                hp.swiglu_clamp_arr.assign(hp.n_layer(), clamp_arr[0]);
            }
        }
    }
    ml.get_u32("hyper_connection_count", hp.dsv4_hc_mult, true);
    ml.get_f32("hyper_connection_epsilon", hp.dsv4_hc_eps, true);
    ml.get_f32("hyper_connection_magnitude", hp.hc_magnitude, true);

    // DSA is absent on all-full-attention checkpoints (top_k stays 0).
    indexer_top_k_ = 0;
    ml.get_u32("attention.indexer_top_k", indexer_top_k_, false);
    if (indexer_top_k_ > 0) {
        hp.f_norm_eps = hp.f_norm_rms_eps;
        ml.get_u32("attention.indexer_head_count", indexer_n_head_, true);
        ml.get_u32("attention.indexer_key_length", indexer_head_size_, true);
        if (indexer_n_head_ == 0 || static_cast<int64_t>(indexer_head_size_) <= hp.n_rot()) {
            throw std::runtime_error("hy-v4: bad indexer head count / key length");
        }
        indexer_full_.assign(hp.n_layer(), true);
        std::vector<uint32_t> full_arr;
        if (ml.get_u32_arr("attention.indexer_types", full_arr, false) && !full_arr.empty()) {
            for (size_t i = 0; i < indexer_full_.size() && i < full_arr.size(); ++i) {
                indexer_full_[i] = full_arr[i] != 0;
            }
        }
        if (hp.n_layer() > 0 && !indexer_full_[0]) {
            throw std::runtime_error("hy-v4: layer 0 must own an indexer");
        }
    }
    switch (hp.n_layer()) {
        default: set_size_label("unknown"); break;
    }
}

void FusionHyV4Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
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
    const int64_t hc = hp.dsv4_hc_mult;
    const bool is_dsa = indexer_top_k_ > 0;

    if (head_k <= 0 || head_v <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1 || q_lora <= 0 || hc <= 0) {
        throw std::runtime_error("hy-v4: bad MLA/HC dims");
    }
    const int64_t n_ff_exp_fallback = n_expert > 0 && hp.n_expert_used > 0 ? n_ff / hp.n_expert_used : n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);
    hc_head_fn_ = create_tensor("output_hc_fn.weight", {hc * n_embd, hc}, kTensorRequired);
    hc_head_base_ = create_tensor("output_hc_base.weight", {hc}, kTensorRequired);
    hc_head_scale_ = create_tensor("output_hc_scale.weight", {1}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_sinks", create_tensor(tn("attn_sinks", "weight", i), {n_head}, kTensorRequired));
        layer.set("wq_a", create_tensor(tn("attn_q_a", "weight", i), {n_embd, q_lora}, kTensorRequired));
        layer.set("attn_q_a_norm", create_tensor(tn("attn_q_a_norm", "weight", i), {q_lora}, kTensorRequired));
        layer.set("wq_b", create_tensor(tn("attn_q_b", "weight", i), {q_lora, n_head * head_k}, kTensorRequired));
        layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i), {n_embd, kv_lora + rope_dim},
                                             kTensorRequired));
        layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));
        layer.set("wk_b", create_tensor(tn("attn_k_b", "weight", i), {nope_dim, kv_lora, n_head}, kTensorRequired));
        layer.set("wv_b", create_tensor(tn("attn_v_b", "weight", i), {kv_lora, head_v, n_head}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * head_v, n_embd}, kTensorRequired));
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_head * head_v}, kTensorRequired));

        if (is_dsa && il < indexer_full_.size() && indexer_full_[il]) {
            layer.set("indexer_attn_q_b", create_tensor(tn("indexer_attn_q_b", "weight", i),
                                                        {q_lora, static_cast<int64_t>(indexer_n_head_) *
                                                                      static_cast<int64_t>(indexer_head_size_)},
                                                        kTensorRequired));
            layer.set("indexer_attn_k", create_tensor(tn("indexer_attn_k", "weight", i),
                                                      {n_embd, static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("indexer_k_norm", create_tensor(tn("indexer_k_norm", "weight", i),
                                                      {static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("indexer_k_norm_b", create_tensor(tn("indexer_k_norm", "bias", i),
                                                        {static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("indexer_proj", create_tensor(tn("indexer_proj", "weight", i),
                                                    {n_embd, static_cast<int64_t>(indexer_n_head_)}, kTensorRequired));
        }

        layer.set("hc_attn_fn", create_tensor(tn("hc_attn_fn", "weight", i), {hc * n_embd, 2 * hc}, kTensorRequired));
        layer.set("hc_attn_base", create_tensor(tn("hc_attn_base", "weight", i), {2 * hc}, kTensorRequired));
        layer.set("hc_attn_scale", create_tensor(tn("hc_attn_scale", "weight", i), {2}, kTensorRequired));
        layer.set("hc_ffn_fn", create_tensor(tn("hc_ffn_fn", "weight", i), {hc * n_embd, 2 * hc}, kTensorRequired));
        layer.set("hc_ffn_base", create_tensor(tn("hc_ffn_base", "weight", i), {2 * hc}, kTensorRequired));
        layer.set("hc_ffn_scale", create_tensor(tn("hc_ffn_scale", "weight", i), {2}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (il < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("hy-v4: n_expert must be > 0");
            if (hp.n_expert_used == 0) throw std::runtime_error("hy-v4: n_expert_used must be > 0");
            uint32_t n_ff_exp_u = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u) ? static_cast<int64_t>(n_ff_exp_u)
                                                                  : n_ff_exp_fallback;
            const int64_t n_ff_shexp = n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                    kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                     {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert},
                                                   kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                     {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            if (hp.n_expert_shared > 0) {
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i),
                                                          {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i),
                                                        {n_embd, n_ff_shexp}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i),
                                                          {n_ff_shexp, n_embd}, kTensorRequired));
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionHyV4Model::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hparams_.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hparams_.n_embd_head_v();
    return std::make_unique<FusionHyV4ModelGraph>(*this, ubatch, cparams, head_k, head_v,
                                                  static_cast<int64_t>(indexer_n_head_),
                                                  static_cast<int64_t>(indexer_head_size_),
                                                  static_cast<int64_t>(indexer_top_k_), indexer_full_);
}

} // namespace quant
