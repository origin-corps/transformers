// glm5_next.cpp - GLM5-Next hybrid KDA + nope-MLA decoder (W7).
//
// Change notice: ported from pinned upstream src/models/glm5-next.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionGlm5NextModel); loaders over FusionArchLoader; graph
// recorded on FusionDeltaNetBase; recurrent (KDA) layers probed from
// the manifest (ssm_f_a presence, as in kimi_linear.cpp); mHC (hc=4)
// residual trunk via the shared hc helpers (sigmoid pre+eps, post*2,
// sinkhorn comb, dst-first post); KDA with lower-bounded sigmoid decay
// and g_a/g_b output gate; nope-MLA in decompressed form (split
// wk_b/wv_b); named conv/SSM recurrent states (glm5next_conv_N /
// glm5next_ssm_N); C++20.
//
// Scope note: the k-pool DSA indexer selection (pooled key cache,
// pool scoring, top-k cell mask) has no IR equivalent and is recorded
// as indexer projection/score nodes only; attention runs over the
// full cache, matching upstream's non-skipping fallback. NextN/MTP
// blocks are excluded (trunk layers only).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionGlm5NextGraph final : public FusionDeltaNetBase {
public:
    FusionGlm5NextGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                        const std::vector<bool>& recurrent, int64_t head_k_mla, int64_t head_v_mla,
                        int64_t indexer_n_head, int64_t indexer_head_size, int64_t indexer_top_k,
                        const std::vector<bool>& indexer_full)
        : FusionDeltaNetBase(model, ubatch, cparams), recurrent_(recurrent), head_k_(head_k_mla),
          head_v_(head_v_mla), idx_heads_(indexer_n_head), idx_dim_(indexer_head_size),
          idx_topk_(indexer_top_k), idx_full_(indexer_full) { build(); }

private:
    const std::vector<bool>& recurrent_;
    int64_t head_k_;
    int64_t head_v_;
    int64_t idx_heads_;
    int64_t idx_dim_;
    int64_t idx_topk_;
    const std::vector<bool>& idx_full_;

    FusionTensor eps_tensor(float eps) { return fill(new_tensor(ArchElemType::F32, 1), eps); }

    // Hyper-connection mixes (hc=4 asserted by the loader): pre/post/
    // comb from the fn projection, dst-first comb semantics.
    void hc_mixes(FusionTensor x, FusionTensor fn, FusionTensor scale_w, FusionTensor base, int il,
                  FusionTensor& pre, FusionTensor& post, FusionTensor& comb) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = x.ne_dim(2);
        const float eps = hp.dsv4_hc_eps;
        FusionTensor flat = reshape_2d(x, hp.n_embd * hc, nt);
        FusionTensor mixes = build_lora_mm(fn, rms_norm(flat, hp.f_norm_rms_eps));
        cb(mixes, "hc_mixes", il);

        auto affine = [&](int64_t offset, int64_t width, int64_t si) {
            FusionTensor z = view_2d(mixes, width, nt, mixes.nb_dim(1), offset * mixes.nb_dim(0));
            FusionTensor a = view_1d(scale_w, 1, si * scale_w.element_size());
            FusionTensor b = view_1d(base, width, offset * base.element_size());
            return add(mul(z, a), b);
        };
        pre = scale_bias(sigmoid(affine(0, hc, 0)), 1.0f, eps);
        cb(pre, "hc_pre", il);
        post = scale(sigmoid(affine(hc, hc, 1)), 2.0f);
        cb(post, "hc_post", il);
        FusionTensor comb_lin = affine(2 * hc, hc * hc, 2);
        comb = hc_sinkhorn(reshape_3d(comb_lin, hc, hc, nt), eps_tensor(eps),
                           hp.dsv4_hc_sinkhorn_iters > 0 ? hp.dsv4_hc_sinkhorn_iters : 1);
        cb(comb, "hc_comb", il);
    }

    FusionTensor hc_post(FusionTensor branch, FusionTensor residual, FusionTensor post, FusionTensor comb) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = branch.ne_dim(1);
        FusionTensor out = FusionTensor::absent();
        for (int64_t dst = 0; dst < hc; ++dst) {
            FusionTensor post_dst = view_2d(post, 1, nt, post.nb_dim(1), dst * post.element_size());
            FusionTensor cur = mul(branch, post_dst);
            for (int64_t src = 0; src < hc; ++src) {
                FusionTensor res_src = view_2d(residual, hp.n_embd, nt, residual.nb_dim(2),
                                               src * residual.nb_dim(1));
                FusionTensor comb_w = view_2d(comb, 1, nt, comb.nb_dim(2),
                                              dst * comb.nb_dim(0) + src * comb.nb_dim(1));
                cur = add(cur, mul(res_src, comb_w));
            }
            cur = reshape_3d(cur, hp.n_embd, 1, nt);
            out = out.present ? concat(out, cur, 1) : cur;
        }
        return out;
    }

    FusionTensor hc_mean(FusionTensor x) {
        const int64_t hc = x.ne_dim(1);
        FusionTensor acc = view_2d(x, x.ne_dim(0), x.ne_dim(2), x.nb_dim(2), 0);
        for (int64_t s = 1; s < hc; ++s) {
            acc = add(acc, view_2d(x, x.ne_dim(0), x.ne_dim(2), x.nb_dim(2), s * x.nb_dim(1)));
        }
        return scale(acc, 1.0f / static_cast<float>(hc));
    }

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
            FusionTensor part = reshape_3d(mul_mat(wh, latent), w.ne_dim(0), 1, tokens);
            acc = acc.present ? concat(acc, part, 1) : part;
        }
        return acc;
    }

    FusionTensor build_layer_attn_mla(FusionTensor cur, FusionTensor qr, int il, FusionTensor& top_k_rows) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_head = hp.n_head();
        const int64_t rope_dim = hp.n_rot();
        const int64_t nope_dim = head_k_ - rope_dim;
        const int64_t kv_lora = hp.n_lora_kv;
        const int64_t n_tokens = cur.ne_dim(1);

        FusionTensor q_all = build_lora_mm(layer.t("wq_b"), qr);
        FusionTensor q_nope = view_3d(q_all, nope_dim, n_head, n_tokens, q_all.row_size(),
                                      arch_row_size(q_all.type, head_k_), 0);
        FusionTensor q_pe = view_3d(q_all, rope_dim, n_head, n_tokens, q_all.row_size(),
                                    arch_row_size(q_all.type, head_k_),
                                    arch_row_size(q_all.type, nope_dim));

        FusionTensor kv_full = build_lora_mm(layer.t("wkv_a_mqa"), cur);
        FusionTensor kv_cmpr = view_2d(kv_full, kv_lora, n_tokens, kv_full.nb_dim(1), 0);
        FusionTensor k_pe = view_3d(kv_full, rope_dim, 1, n_tokens, kv_full.row_size(),
                                    kv_full.row_size(), kv_lora * kv_full.element_size());
        kv_cmpr = build_norm(kv_cmpr, layer.t("attn_kv_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);

        // DSA k-pool indexer (recorded nodes; selection not applied,
        // see the file scope note).
        const bool is_full = il < static_cast<int>(idx_full_.size()) && idx_full_[static_cast<size_t>(il)];
        if (is_full && layer.has("indexer_attn_k")) {
            FusionTensor iq = build_lora_mm(layer.t("indexer_attn_q_b"), qr);
            iq = reshape_3d(iq, idx_dim_, idx_heads_, n_tokens);
            cb(iq, "indexer_q", il);
            FusionTensor ik = build_lora_mm(layer.t("indexer_attn_k"), cur);
            ik = build_norm(ik, layer.t("indexer_k_norm"), layer.t("indexer_k_norm_b"), FusionNormType::kLayer, il);
            ik = reshape_3d(ik, idx_dim_, 1, n_tokens);
            cb(ik, "indexer_k", il);
            FusionTensor ig = build_lora_mm(layer.t("indexer_kpool_gate"), cur);
            cb(ig, "indexer_gate", il);
            FusionTensor iw = scale(build_lora_mm(layer.t("indexer_proj"), cur),
                                    1.0f / std::sqrt(static_cast<float>(idx_dim_ * idx_heads_)));
            FusionTensor scores = lightning_indexer(iq, ik, iw);
            cb(scores, "indexer_score", il);
            top_k_rows = top_k(scores, idx_topk_ > 0 ? idx_topk_ : scores.ne_dim(0));
            cb(top_k_rows, "indexer_top_k", il);
        }

        FusionTensor k_nope = decompress_per_head(layer, "wk_b", kv_cmpr, n_head);
        FusionTensor v = decompress_per_head(layer, "wv_b", kv_cmpr, n_head);
        v = cont(v);

        FusionTensor q_states = concat(q_nope, q_pe, 0);
        FusionTensor k_rep = repeat(k_pe, q_pe);
        FusionTensor k_states = concat(k_nope, k_rep, 0);
        cb(q_states, "q_states", il);
        cb(k_states, "k_states", il);
        cb(v, "v_states", il);

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k_));
        return build_attn(layer.t("wo"), FusionTensor::absent(), q_states, k_states, v, kq_scale, il, true);
    }

    FusionTensor build_layer_attn_linear(FusionGraphInputRs* inp, FusionTensor cur, FusionRecurrentState* st, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_head = hp.n_head();
        const int64_t head_dim = hp.n_embd_head_kda;
        const int64_t d_inner = head_dim * n_head;
        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;

        const FusionTensor conv_states_all = st->get_r_l(il);
        const FusionTensor conv_state_all = build_rs(inp, conv_states_all, conv_states_all.ne_dim(0), n_seqs);

        FusionTensor q = build_kda_conv1d(inp, conv_states_all, conv_state_all, 0,
                                          mul_mat(layer.t("wq"), cur), layer.t("ssm_q_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        FusionTensor k = build_kda_conv1d(inp, conv_states_all, conv_state_all, 1,
                                          mul_mat(layer.t("wk"), cur), layer.t("ssm_k_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        FusionTensor v = build_kda_conv1d(inp, conv_states_all, conv_state_all, 2,
                                          mul_mat(layer.t("wv"), cur), layer.t("ssm_v_conv"),
                                          d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
        cb(q, "kda_q_conv", il);
        cb(k, "kda_k_conv", il);
        cb(v, "kda_v_conv", il);

        // decay gate: lower-bounded sigmoid form when
        // kda.gate_lower_bound is set (ssm_a holds -exp(A_log)).
        FusionTensor g1 = build_lora_mm(layer.t("ssm_f_b"), build_lora_mm(layer.t("ssm_f_a"), cur));
        g1 = add(g1, layer.t("ssm_dt_b"));
        FusionTensor a_vec = reshape_3d(layer.t("ssm_a"), 1, n_head, 1);
        if (hp.kda_gate_lower_bound < 0.0f) {
            g1 = reshape_3d(g1, head_dim, n_head, cur.ne_dim(1));
            g1 = mul(g1, a_vec);
            g1 = sigmoid(scale(g1, -1.0f));
            g1 = scale(g1, hp.kda_gate_lower_bound);
        } else {
            g1 = softplus(g1);
            g1 = reshape_3d(g1, head_dim, n_head, cur.ne_dim(1));
            g1 = mul(g1, a_vec);
        }
        cb(g1, "kda_g1", il);
        g1 = reshape_4d(g1, head_dim, n_head, n_seq_tokens, n_seqs);

        FusionTensor beta = mul_mat(layer.t("ssm_beta"), cur);
        beta = sigmoid(reshape_4d(beta, 1, n_head, n_seq_tokens, n_seqs));
        cb(beta, "kda_beta", il);

        q = cont(l2_norm(q, hp.f_norm_rms_eps));
        k = cont(l2_norm(k, hp.f_norm_rms_eps));

        const FusionTensor ssm_states_all = st->get_s_l(il);
        FusionTensor state = build_rs(inp, ssm_states_all, hp.n_embd_s(), n_seqs);
        state = reshape_4d(state, head_dim, head_dim, n_head, n_seqs);

        FusionTensor out = build_recurrent_attn(inp, ssm_states_all, q, k, v, g1, beta, state, il);

        // g_a/g_b output gate (kimi-linear style; GLM5-Next keeps the pair)
        FusionTensor g2 = build_lora_mm(layer.t("ssm_g_b"),
                                        build_lora_mm(layer.t("ssm_g_a"), reshape_2d(cur, cur.ne_dim(0), n_seq_tokens * n_seqs)));
        g2 = reshape_3d(g2, head_dim, n_head, n_seq_tokens * n_seqs);

        out = reshape_3d(out, head_dim, n_head, n_seq_tokens * n_seqs);
        out = build_norm(out, layer.t("ssm_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        out = mul(out, sigmoid(g2));
        out = reshape_2d(cont(out), d_inner, cur.ne_dim(1));
        return mul_mat(layer.t("wo"), out);
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t head_dim = hp.n_embd_head_kda;
        const int64_t d_inner = head_dim * hp.n_head();
        const int64_t conv_len = hp.ssm_d_conv > 0 ? static_cast<int64_t>(hp.ssm_d_conv) - 1 : 0;
        const int64_t conv_size = 3 * conv_len * d_inner;
        const int64_t ssm_size = hp.n_embd_s();

        if (hc != 4) {
            throw std::runtime_error("glm5-next graph: mHC hc_mult must be 4");
        }

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inp_embd = build_inp_embd(model().tok_embd());
        const int64_t n_tokens = inp_embd.ne_dim(1);
        FusionTensor streams = reshape_3d(inp_embd, hp.n_embd, 1, n_tokens);
        streams = repeat(streams, new_tensor(ArchElemType::F32, hp.n_embd, hc, n_tokens));
        cb(streams, "hc_init", -1);

        FusionTensor prev_top_k = FusionTensor::absent();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = reshape_2d(streams, hp.n_embd * hc, n_tokens);
            const auto& layer = model().layer(il);
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor residual = streams;
            FusionTensor pre, post, comb;
            hc_mixes(streams, layer.t("hc_attn_fn"), layer.t("hc_attn_scale"), layer.t("hc_attn_base"), il, pre, post, comb);
            FusionTensor cur = hc_pre(streams, pre);
            cb(cur, "hc_attn_pre", il);

            cur = build_norm(cur, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            if (is_recr) {
                FusionTensor conv_state = input_tensor("glm5next_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("glm5next_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_layer_attn_linear(&inp, cur, &st, il);
            } else {
                FusionTensor qr = build_lora_mm(layer.t("wq_a"), cur);
                qr = build_norm(qr, layer.t("attn_q_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                FusionTensor top_k_rows = prev_top_k;
                cur = build_layer_attn_mla(cur, qr, il, top_k_rows);
                prev_top_k = top_k_rows;
            }

            streams = hc_post(cur, residual, post, comb);
            cb(streams, "hc_attn_post", il);

            residual = streams;
            hc_mixes(streams, layer.t("hc_ffn_fn"), layer.t("hc_ffn_scale"), layer.t("hc_ffn_base"), il, pre, post, comb);
            cur = hc_pre(streams, pre);
            cb(cur, "hc_ffn_pre", il);

            cur = build_norm(cur, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);

            if (static_cast<uint32_t>(il) < hp.n_layer_dense_lead) {
                cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            } else {
                const float clamp_lim = hp.swiglu_clamp_at(static_cast<uint32_t>(il));
                const FusionFfnAct moe_act = clamp_lim > 0.0f ? FusionFfnAct::kSwigluClamp : FusionFfnAct::kSilu;
                FusionTensor moe_out = build_moe_ffn(cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                     moe_act, hp.expert_weights_norm, hp.expert_weights_scale,
                                                     fusion_gating_from_wire(hp.expert_gating_func), il,
                                                     FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                                                     FusionTensor::absent(), false, 0.0f, clamp_lim);
                cb(moe_out, "ffn_moe_out", il);
                FusionTensor shexp = build_ffn(cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                               layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                               layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                               FusionFfnAct::kSilu, il);
                cb(shexp, "ffn_shexp", il);
                cur = add(moe_out, shexp);
                cb(cur, "ffn_out", il);
            }

            streams = hc_post(cur, residual, post, comb);
            cb(streams, "l_out", il);
        }

        FusionTensor result = hc_mean(streams);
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

void FusionGlm5NextModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, false);
    uint32_t head_k = 0, head_v = 0;
    ml.get_u32("attention.key_length_mla", head_k, false);
    ml.get_u32("attention.value_length_mla", head_v, false);
    head_k_mla_ = head_k != 0 ? head_k : hp.n_embd_head_k();
    head_v_mla_ = head_v != 0 ? head_v : hp.n_embd_head_v();
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, true);
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("ssm.conv_kernel", hp.ssm_d_conv, true);
    ml.get_u32("kda.head_dim", hp.n_embd_head_kda, true);
    ml.get_f32("kda.gate_lower_bound", hp.kda_gate_lower_bound, false);

    recurrent_.assign(hp.n_layer(), false);
    bool from_array = false;
    if (const FusionKvValue* arr = ml.file.find_kv(ml.key("attention.recurrent_layers"))) {
        if (arr->kind == FusionKvValue::Kind::kArrU32) {
            for (size_t i = 0; i < recurrent_.size(); ++i) {
                if (i < arr->arr_u32.size()) recurrent_[i] = arr->arr_u32[i] != 0;
            }
            from_array = true;
        }
    }
    if (!from_array && manifest_ != nullptr) {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = manifest_->tensors.count(tn("ssm_f_a", "weight", static_cast<int>(i))) != 0;
        }
    }

    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    ml.get_u32("expert_gating_func", hp.expert_gating_func, false);
    if (hp.expert_gating_func == 0) {
        // upstream: NONE wire falls back to SIGMOID for this arch
        hp.expert_gating_func = 1;
    }
    ml.get_f32_arr("swiglu_clamp_exp", hp.swiglu_clamp_arr, false);

    ml.get_u32("attention.indexer_head_count", indexer_n_head_, true);
    ml.get_u32("attention.indexer_key_length", indexer_head_size_, true);
    ml.get_u32("attention.indexer_top_k", indexer_top_k_, true);
    ml.get_u32("attention.indexer_kpool", indexer_kpool_, true);
    bool kpool_tail = false;
    ml.get_bool("attention.indexer_kpool_select_tail", kpool_tail, false);
    indexer_kpool_select_tail_ = kpool_tail;
    if (indexer_kpool_ <= 1 || indexer_top_k_ % indexer_kpool_ != 0) {
        throw std::runtime_error("glm5-next: indexer_kpool must be > 1 and divide indexer_top_k");
    }
    indexer_full_.assign(hp.n_layer(), true);
    std::vector<uint32_t> types;
    if (ml.get_u32_arr("attention.indexer_types", types, false)) {
        for (uint32_t i = 0; i < hp.n_layer() && i < types.size(); ++i) {
            indexer_full_[i] = types[i] != 0;
        }
    }

    ml.get_u32("hyper_connection_count", hp.dsv4_hc_mult, true);
    ml.get_u32("hyper_connection_sinkhorn_iterations", hp.dsv4_hc_sinkhorn_iters, true);
    ml.get_f32("hyper_connection_epsilon", hp.dsv4_hc_eps, true);
    if (hp.dsv4_hc_mult != 4) {
        throw std::runtime_error("glm5-next: mHC with hc_mult != 4 is not supported");
    }
    set_size_label(hp.n_layer() == 45 ? "320B-A18B" : "unknown");
}

void FusionGlm5NextModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;
    const int64_t hc = hp.dsv4_hc_mult;
    const int64_t hc_mix = (2 + hc) * hc;
    const int64_t head_dim = hp.n_embd_head_kda;
    const int64_t d_inner = head_dim * n_head;
    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t kv_lora = hp.n_lora_kv;
    const int64_t q_lora = hp.n_lora_q;
    const int64_t rope_dim = hp.n_rot();
    if (head_dim <= 0 || d_conv <= 0 || kv_lora <= 0 || q_lora <= 0 || rope_dim < 0 || hc != 4) {
        throw std::runtime_error("glm5-next: bad KDA/MLA/mHC dims");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const bool is_recr = i < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(i)] : false;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("hc_attn_fn", create_tensor(tn("hc_attn_fn", "weight", i), {hc * n_embd, hc_mix}, kTensorRequired));
        layer.set("hc_attn_base", create_tensor(tn("hc_attn_base", "weight", i), {hc_mix}, kTensorRequired));
        layer.set("hc_attn_scale", create_tensor(tn("hc_attn_scale", "weight", i), {3}, kTensorRequired));
        layer.set("hc_ffn_fn", create_tensor(tn("hc_ffn_fn", "weight", i), {hc * n_embd, hc_mix}, kTensorRequired));
        layer.set("hc_ffn_base", create_tensor(tn("hc_ffn_base", "weight", i), {hc_mix}, kTensorRequired));
        layer.set("hc_ffn_scale", create_tensor(tn("hc_ffn_scale", "weight", i), {3}, kTensorRequired));

        if (is_recr) {
            auto conv = [&](const char* stem) {
                FusionTensor t = create_tensor(tn(stem, "weight", i), {d_conv, 1, d_inner, 1}, kTensorNotRequired);
                return t.present ? t : create_tensor(tn(stem, "weight", i), {d_conv, 1, d_inner}, kTensorRequired);
            };
            layer.set("ssm_q_conv", conv("ssm_conv1d_q"));
            layer.set("ssm_k_conv", conv("ssm_conv1d_k"));
            layer.set("ssm_v_conv", conv("ssm_conv1d_v"));
            create_qkv_tensors(layer, i, n_embd, d_inner, d_inner, d_inner, kTensorRequired);
            layer.set("ssm_f_a", create_tensor(tn("ssm_f_a", "weight", i), {n_embd, head_dim}, kTensorRequired));
            layer.set("ssm_f_b", create_tensor(tn("ssm_f_b", "weight", i), {head_dim, d_inner}, kTensorRequired));
            layer.set("ssm_beta", create_tensor(tn("ssm_beta", "weight", i), {n_embd, n_head}, kTensorRequired));
            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {n_head}, kTensorRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {d_inner}, kTensorRequired));
            layer.set("ssm_g_a", create_tensor(tn("ssm_g_a", "weight", i), {n_embd, head_dim}, kTensorRequired));
            layer.set("ssm_g_b", create_tensor(tn("ssm_g_b", "weight", i), {head_dim, d_inner}, kTensorRequired));
            layer.set("ssm_norm", create_tensor(tn("ssm_norm", "weight", i), {head_dim}, kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {d_inner, n_embd}, kTensorRequired));
        } else {
            layer.set("wq_a", create_tensor(tn("attn_q_a", "weight", i), {n_embd, q_lora}, kTensorRequired));
            layer.set("attn_q_a_norm", create_tensor(tn("attn_q_a_norm", "weight", i), {q_lora}, kTensorRequired));
            layer.set("wq_b", create_tensor(tn("attn_q_b", "weight", i), {q_lora, n_head * head_k_mla_}, kTensorRequired));
            layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i),
                                                   {n_embd, kv_lora + rope_dim}, kTensorRequired));
            layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));
            layer.set("wk_b", create_tensor(tn("attn_k_b", "weight", i),
                                              {static_cast<int64_t>(head_k_mla_) - rope_dim, kv_lora, n_head}, kTensorRequired));
            layer.set("wv_b", create_tensor(tn("attn_v_b", "weight", i),
                                              {kv_lora, static_cast<int64_t>(head_v_mla_), n_head}, kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i),
                                          {n_head * static_cast<int64_t>(head_v_mla_), n_embd}, kTensorRequired));

            const bool full = i < static_cast<int>(indexer_full_.size()) && indexer_full_[static_cast<size_t>(i)];
            const int32_t idx_flags = full ? kTensorRequired : kTensorNotRequired;
            layer.set("indexer_k_norm", create_tensor(tn("indexer_k_norm", "weight", i),
                                                      {static_cast<int64_t>(indexer_head_size_)}, idx_flags));
            layer.set("indexer_k_norm_b", create_tensor(tn("indexer_k_norm", "bias", i),
                                                        {static_cast<int64_t>(indexer_head_size_)}, idx_flags));
            layer.set("indexer_proj", create_tensor(tn("indexer_proj", "weight", i),
                                                    {n_embd, static_cast<int64_t>(indexer_n_head_)}, idx_flags));
            layer.set("indexer_attn_k", create_tensor(tn("indexer_attn_k", "weight", i),
                                                      {n_embd, static_cast<int64_t>(indexer_head_size_)}, idx_flags));
            layer.set("indexer_attn_q_b", create_tensor(tn("indexer_attn_q_b", "weight", i),
                                                        {q_lora, static_cast<int64_t>(indexer_n_head_) * static_cast<int64_t>(indexer_head_size_)},
                                                        idx_flags));
            layer.set("indexer_kpool_gate", create_tensor(tn("indexer_kpool_gate", "weight", i),
                                                          {n_embd, static_cast<int64_t>(indexer_head_size_)}, idx_flags));
            layer.set("indexer_kpool_ape", create_tensor(tn("indexer_kpool_ape", "weight", i),
                                                         {static_cast<int64_t>(indexer_head_size_),
                                                          static_cast<int64_t>(indexer_kpool_)}, idx_flags));
        }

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
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGlm5NextModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    return std::make_unique<FusionGlm5NextGraph>(*this, ubatch, cparams, recurrent_,
                                                 static_cast<int64_t>(head_k_mla_),
                                                 static_cast<int64_t>(head_v_mla_),
                                                 static_cast<int64_t>(indexer_n_head_),
                                                 static_cast<int64_t>(indexer_head_size_),
                                                 static_cast<int64_t>(indexer_top_k_), indexer_full_);
}

} // namespace quant
