// minimax_m3.cpp - MiniMax-M3 GQA decoder with MSA sparse indexer (W7).
//
// Change notice: ported from pinned upstream src/models/minimax-m3.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionMinimaxM3Model); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; dense lead + routed/shared
// MoE from metadata; C++20.
//
// Scope note: upstream MiniMax Sparse Attention (MSA) selects token
// blocks per query head through an MSA KV cache with position<->cell
// maps. The Fusion IR has no MSA cache or block-gather-attention op,
// so the sparse branch records the indexer projections/norms/rope and
// a lightning-indexer score + top-k node, but attention still runs
// over the full cache (the same fallback upstream takes on backends
// without block-skip support: the kqv product covers the whole cache
// and the mask keeps the result correct). The swiglu-oai activation
// (LLM_FFN_SWIGLU_OAI_MOE) is recorded explicitly as the limited
// swiglu form (a=1.702, L=7) for routed experts and as the identical
// node sequence (clamp/silu/scale/mul) for the dense/shared FFN.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionMinimaxM3ModelGraph final : public FusionArchGraphContext {
public:
    FusionMinimaxM3ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                              uint32_t indexer_n_head, uint32_t indexer_head_size, uint32_t indexer_top_k,
                              const std::vector<bool>& indexer_full)
        : FusionArchGraphContext(model, ubatch, cparams), idx_heads_(indexer_n_head),
          idx_dim_(indexer_head_size), idx_topk_(indexer_top_k), idx_full_(indexer_full) { build(); }

private:
    uint32_t idx_heads_;
    uint32_t idx_dim_;
    uint32_t idx_topk_;
    const std::vector<bool>& idx_full_;

    FusionTensor build_swiglu_oai_ffn(FusionTensor x, FusionTensor up, FusionTensor gate, FusionTensor down, int il) {
        // swiglu-oai == limited swiglu executed explicitly for the
        // sequential path (build_ffn rejects kLimitedSwiglu there):
        //   silu(1.702 * min(gate, 7)) / 1.702 * (clamp(up, -7, 7) + 1)
        constexpr float kAlpha = 1.702f;
        constexpr float kLimit = 7.0f;
        FusionTensor g = build_lora_mm(gate, x);
        FusionTensor u = build_lora_mm(up, x);
        FusionTensor gc = clamp(g, -std::numeric_limits<float>::infinity(), kLimit);
        FusionTensor ga = scale(silu(scale(gc, kAlpha)), 1.0f / kAlpha);
        FusionTensor uc = add(clamp(u, -kLimit, kLimit), ones_like(u));
        return build_lora_mm(down, mul(ga, uc));
    }

    FusionTensor ones_like(FusionTensor x) {
        // scalar fill of ones with x's shape (recorded as a fill node)
        return fill(x, 1.0f);
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_embd_head = hp.n_embd_head_k();
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        (void) build_inp_out_ids();

        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model().layer(il);

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
            FusionTensor q = qkv.q;
            FusionTensor k = qkv.k;
            FusionTensor v = qkv.v;

            // per-head QK RMSNorm (single head_dim vector per head)
            q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(q, "Qcur_normed", il);
            cb(k, "Kcur_normed", il);

            if (hp.has_rope(static_cast<uint32_t>(il))) {
                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
            }
            cb(q, "Qcur", il);
            cb(k, "Kcur", il);
            cb(v, "Vcur", il);

            const bool is_sparse = layer.has("index_q_proj") &&
                                   il < static_cast<int>(idx_full_.size()) && idx_full_[static_cast<size_t>(il)];
            if (is_sparse) {
                // MSA indexer branch: project, norm, partial rope, then
                // score against the full K cache and keep the top-k
                // block indices per head as recorded nodes. Selection
                // itself is a no-op in this IR form (see scope note).
                FusionTensor iq = build_lora_mm(layer.t("index_q_proj"), cur);
                FusionTensor ik = build_lora_mm(layer.t("index_k_proj"), cur);
                const int64_t n_tok = cur.ne_dim(1);
                iq = reshape_3d(iq, static_cast<int64_t>(idx_dim_), static_cast<int64_t>(idx_heads_), n_tok);
                ik = reshape_3d(ik, static_cast<int64_t>(idx_dim_), 1, n_tok);
                iq = build_norm(iq, layer.t("index_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                ik = build_norm(ik, layer.t("index_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                if (hp.has_rope(static_cast<uint32_t>(il))) {
                    iq = build_rope(iq, inp_pos, il);
                    ik = build_rope(ik, inp_pos, il);
                }
                cb(iq, "indexer_q", il);
                cb(ik, "indexer_k", il);

                // Block scores over the current ubatch keys (reference
                // scores in F32). lightning_indexer wants per-head
                // weights w[nh, nt]; MSA has none upstream, so uniform
                // weights are synthesized (selection order is unaffected).
                FusionTensor w = fill(new_tensor(ArchElemType::F32, static_cast<int64_t>(idx_heads_), n_tok), 1.0f);
                FusionTensor scores = lightning_indexer(iq, ik, w);
                cb(scores, "msa_indexer_score", il);
                const int64_t ksel = idx_topk_ > 0 ? static_cast<int64_t>(idx_topk_) : scores.ne_dim(0);
                FusionTensor sel = top_k(scores, ksel);
                cb(sel, "msa_block_sel", il);
            }

            FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il, true);
            cb(attn_core, "attn_out", il);
            cur = mul_mat(layer.t("wo"), attn_core);
            cb(cur, "attn_o_proj", il);

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (static_cast<uint32_t>(il) < hp.n_layer_dense_lead) {
                cur = build_swiglu_oai_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_gate"), layer.t("ffn_down"), il);
                cb(cur, "ffn_out", il);
            } else {
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kLimitedSwiglu, hp.expert_weights_norm,
                                                     hp.expert_weights_scale, gating, il);
                cb(moe_out, "ffn_moe_out", il);

                FusionTensor shexp = build_swiglu_oai_ffn(ffn_cur, layer.t("ffn_up_shexp"), layer.t("ffn_gate_shexp"),
                                                          layer.t("ffn_down_shexp"), il);
                cb(shexp, "ffn_shexp", il);
                cur = add(moe_out, shexp);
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

void FusionMinimaxM3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, true); // raw wire code
    ml.get_u32("attention.indexer_head_count", indexer_n_head_, true);
    ml.get_u32("attention.indexer_key_length", indexer_head_size_, true);
    ml.get_u32("attention.indexer_top_k", indexer_top_k_, true);
    ml.get_u32("attention.indexer_block_size", indexer_block_size_, true);
    ml.get_u32("attention.indexer_local_blocks", indexer_local_blocks_, true);
    if (indexer_block_size_ == 0) {
        throw std::runtime_error("minimax-m3: attention.indexer_block_size must be > 0");
    }

    // BC for GGUFs without indexer_types metadata: leading dense layers
    // have no indexer.
    indexer_full_.assign(hp.n_layer(), false);
    for (uint32_t i = 0; i < hp.n_layer(); ++i) {
        indexer_full_[i] = i >= hp.n_layer_dense_lead;
    }
    std::vector<uint32_t> types;
    if (ml.get_u32_arr("attention.indexer_types", types, false)) {
        for (uint32_t i = 0; i < hp.n_layer() && i < types.size(); ++i) {
            indexer_full_[i] = types[i] != 0;
        }
    }
    set_size_label(hp.n_layer() == 60 ? "428B-A23B" : "unknown");
}

void FusionMinimaxM3Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_dim = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        create_qkv_tensors(layer, i, n_embd, head_dim * n_head,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_dim * n_head, n_embd}, kTensorRequired));
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {head_dim}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {head_dim}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for this MoE arch");
            if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff / hp.n_expert_used;
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            const int64_t n_ff_shexp = n_ff_exp * (hp.n_expert_shared > 0 ? static_cast<int64_t>(hp.n_expert_shared) : 1);
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
        }

        const bool is_indexer = i < static_cast<int>(indexer_full_.size()) && indexer_full_[static_cast<size_t>(i)];
        if (is_indexer) {
            layer.set("index_q_proj", create_tensor(tn("indexer_q_proj", "weight", i),
                                                    {n_embd, static_cast<int64_t>(indexer_n_head_) * static_cast<int64_t>(indexer_head_size_)},
                                                    kTensorRequired));
            layer.set("index_k_proj", create_tensor(tn("indexer_k_proj", "weight", i),
                                                    {n_embd, static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("index_q_norm", create_tensor(tn("indexer_q_norm", "weight", i),
                                                    {static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
            layer.set("index_k_norm", create_tensor(tn("indexer_k_norm", "weight", i),
                                                    {static_cast<int64_t>(indexer_head_size_)}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMinimaxM3Model::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionMinimaxM3ModelGraph>(*this, ubatch, cparams, indexer_n_head_, indexer_head_size_,
                                                       indexer_top_k_, indexer_full_);
}

} // namespace quant
