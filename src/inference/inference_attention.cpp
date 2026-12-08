// inference_attention.cpp - real definitions for the E2-E5 attention
// variants declared in include/quant/inference_opt.h (MultiQueryAttention,
// GroupedQueryAttention, SlidingWindowAttention, ALiBi). These were
// declaration-only ghosts (zero definitions, zero callers) until this file;
// the note in inference_serve.cpp recorded that honestly. Semantics:
//   * Inputs are {S, D} or {B, S, D} activations. Without set_weights()
//     Q/K/V are treated as already projected; with weights set, forward
//     applies Q@w_q, K@w_k, V@w_v and out@w_o.
//   * mask (when given) is additive with numel == S_q * S_k (post-cache S_k).
//   * KVCache (when given) is single-sequence: K/V are the NEW slice,
//     appended via KVCache::append({1, n_kv, S_new, head_dim}) and the
//     full cached K/V is attended. B must be 1 on the cache path.
//   * SWA is always causal within its window; the others attend per mask.
//   * GQA/MQA expand KV heads by exact repetition (group = h / h_kv).
// All math is host loops over float with float accumulation - correctness
// first; the model-path Attention in transformer.cpp remains the hot path.

#include "quant/inference_opt.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace quant {
namespace {

struct SeqShape {
    int64_t B, S, D;
};

SeqShape seq_shape(const Tensor& t, const char* what) {
    if (t.rank() == 2) return {1, t.dim(0), t.dim(1)};
    if (t.rank() == 3) return {t.dim(0), t.dim(1), t.dim(2)};
    throw std::invalid_argument(std::string(what) +
                                ": expected rank-2 {S,D} or rank-3 {B,S,D} tensor");
}

// out[b][s][o] = sum_i x[b][s][i] * W[i * D_out + o]
Tensor linear_apply(const Tensor& x, const Tensor& W, int64_t d_in, int64_t d_out,
                    const char* what) {
    const SeqShape xs = seq_shape(x, what);
    if (xs.D != d_in)
        throw std::invalid_argument(std::string(what) +
                                    ": input width does not match projection");
    if (W.numel() != d_in * d_out)
        throw std::invalid_argument(std::string(what) +
                                    ": projection weight size mismatch");
    Tensor out(Shape{xs.B, xs.S, d_out});
    const float* xd = x.data<float>();
    const float* wd = W.data<float>();
    float* od = out.data<float>();
    for (int64_t b = 0; b < xs.B; ++b) {
        for (int64_t s = 0; s < xs.S; ++s) {
            const float* xrow = xd + (b * xs.S + s) * d_in;
            float* orow = od + (b * xs.S + s) * d_out;
            for (int64_t o = 0; o < d_out; ++o) {
                float acc = 0.0f;
                for (int64_t i = 0; i < d_in; ++i) acc += xrow[i] * wd[i * d_out + o];
                orow[o] = acc;
            }
        }
    }
    return out;
}

// {B,S,H*hd} -> {B,H,S,hd}
Tensor to_heads(const Tensor& x, int64_t H, int64_t hd, const char* what) {
    const SeqShape xs = seq_shape(x, what);
    if (xs.D != H * hd)
        throw std::invalid_argument(std::string(what) +
                                    ": last dim is not heads*head_dim");
    Tensor out(Shape{xs.B, H, xs.S, hd});
    const float* in = x.data<float>();
    float* od = out.data<float>();
    for (int64_t b = 0; b < xs.B; ++b)
        for (int64_t s = 0; s < xs.S; ++s)
            for (int64_t h = 0; h < H; ++h)
                std::memcpy(od + ((b * H + h) * xs.S + s) * hd,
                            in + ((b * xs.S + s) * H + h) * hd,
                            (size_t)hd * sizeof(float));
    return out;
}

// {B,Hkv,S,hd} -> {B,Hq,S,hd} by repeating each KV head (Hq/Hkv) times.
Tensor expand_heads(const Tensor& kv, int64_t Hq, const char* what) {
    if (kv.rank() != 4)
        throw std::invalid_argument(std::string(what) +
                                    ": expected rank-4 {B,H,S,hd} tensor");
    const int64_t B = kv.dim(0), Hkv = kv.dim(1), S = kv.dim(2), hd = kv.dim(3);
    if (Hkv <= 0 || Hq % Hkv != 0)
        throw std::invalid_argument(std::string(what) +
                                    ": query heads not divisible by kv heads");
    const int64_t group = Hq / Hkv;
    Tensor out(Shape{B, Hq, S, hd});
    const float* in = kv.data<float>();
    float* od = out.data<float>();
    for (int64_t b = 0; b < B; ++b)
        for (int64_t hkv = 0; hkv < Hkv; ++hkv)
            for (int64_t rep = 0; rep < group; ++rep) {
                const int64_t h = hkv * group + rep;
                std::memcpy(od + ((b * Hq + h) * S) * hd,
                            in + ((b * Hkv + hkv) * S) * hd,
                            (size_t)S * (size_t)hd * sizeof(float));
            }
    return out;
}

// Scaled dot-product attention over expanded heads.
// Qh/Kh/Vh: {B,H,Sq_or_k,hd}; additive: {Sq,Sk} or nullptr;
// alibi: {H,Sq,Sk} or nullptr; window > 0: causal sliding window.
void attention_core(const Tensor& Qh, const Tensor& Kh, const Tensor& Vh,
                    float scale, const float* additive, const float* alibi,
                    int64_t window, float* out) {
    const int64_t B = Qh.dim(0), H = Qh.dim(1), hd = Qh.dim(3);
    const int64_t Sq = Qh.dim(2), Sk = Kh.dim(2);
    const int64_t offset = Sk - Sq;  // decode: query i sits at absolute i+offset
    const float* qd = Qh.data<float>();
    const float* kd = Kh.data<float>();
    const float* vd = Vh.data<float>();
    std::vector<float> scores((size_t)Sk), weights((size_t)Sk);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            const float* qbase = qd + ((b * H + h) * Sq) * hd;
            const float* kbase = kd + ((b * H + h) * Sk) * hd;
            const float* vbase = vd + ((b * H + h) * Sk) * hd;
            float* obase = out + ((b * H + h) * Sq) * hd;
            for (int64_t i = 0; i < Sq; ++i) {
                const int64_t qpos = i + offset;
                float mx = -std::numeric_limits<float>::infinity();
                bool any = false;
                for (int64_t j = 0; j < Sk; ++j) {
                    if (window > 0 && (j > qpos || j <= qpos - window)) {
                        scores[(size_t)j] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    const float* qrow = qbase + i * hd;
                    const float* krow = kbase + j * hd;
                    float acc = 0.0f;
                    for (int64_t d = 0; d < hd; ++d) acc += qrow[d] * krow[d];
                    float s = acc * scale;
                    if (additive) s += additive[(size_t)i * Sk + j];
                    if (alibi) s += alibi[(((size_t)h * Sq) + i) * Sk + j];
                    scores[(size_t)j] = s;
                    if (s > mx) mx = s;
                    any = true;
                }
                float* orow = obase + i * hd;
                for (int64_t d = 0; d < hd; ++d) orow[d] = 0.0f;
                if (!any) continue;  // fully masked row -> zeros (documented)
                float sum = 0.0f;
                for (int64_t j = 0; j < Sk; ++j) {
                    const float w = std::exp(scores[(size_t)j] - mx);
                    weights[(size_t)j] = (scores[(size_t)j] ==
                                          -std::numeric_limits<float>::infinity())
                                             ? 0.0f
                                             : w;
                    sum += weights[(size_t)j];
                }
                const float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
                for (int64_t j = 0; j < Sk; ++j) {
                    const float w = weights[(size_t)j] * inv;
                    if (w == 0.0f) continue;
                    const float* vrow = vbase + j * hd;
                    for (int64_t d = 0; d < hd; ++d) orow[d] += w * vrow[d];
                }
            }
        }
    }
}

struct KvResolved {
    Tensor K, V;  // {B, n_kv, Sk, hd}
};

KvResolved resolve_kv(const Tensor& Kp, const Tensor& Vp, int64_t n_kv, int64_t hd,
                       KVCache* cache, int layer) {
    const SeqShape ks = seq_shape(Kp, "K");
    const SeqShape vs = seq_shape(Vp, "V");
    if (ks.B != vs.B || ks.S != vs.S)
        throw std::invalid_argument("K/V batch or sequence mismatch");
    const int64_t Dkv = n_kv * hd;
    if (ks.D != Dkv || vs.D != Dkv)
        throw std::invalid_argument("K/V width does not match n_kv_heads*head_dim");
    if (!cache) {
        return {to_heads(Kp, n_kv, hd, "K"), to_heads(Vp, n_kv, hd, "V")};
    }
    if (ks.B != 1)
        throw std::invalid_argument("KVCache path requires batch=1 input");
    if (ks.S > 0) {
        cache->append(layer, to_heads(Kp, n_kv, hd, "K"), to_heads(Vp, n_kv, hd, "V"));
    }
    auto all = cache->get_all(layer);
    if (all.first.numel() == 0)
        throw std::runtime_error("attention: KV cache is empty after append");
    if (all.first.rank() != 4 || all.first.dim(1) != n_kv)
        throw std::invalid_argument(
            "attention: cached KV head count does not match this module "
            "(size the cache with n_kv_heads)");
    return {all.first, all.second};
}

void check_ctor(int64_t d_model, int64_t n_heads, const char* what) {
    if (d_model <= 0 || n_heads <= 0)
        throw std::invalid_argument(std::string(what) + ": d_model/n_heads must be positive");
    if (d_model % n_heads != 0)
        throw std::invalid_argument(std::string(what) +
                                    ": d_model must be divisible by n_heads");
}

Tensor attention_forward_impl(const Tensor& Q, const Tensor& K, const Tensor& V,
                              const Tensor& mask, KVCache* cache, int layer,
                              int64_t d_model, int64_t Hq, int64_t Hkv, int64_t hd,
                              float scale, const Tensor& wq, const Tensor& wk,
                              const Tensor& wv, const Tensor& wo,
                              int64_t window, const std::vector<float>* alibi_slopes) {
    // NOTE: default Tensor has rank-0 Shape whose numel() is 1 (empty
    // product), so emptiness must be tested via data(), not numel().
    const bool has_w = wq.data() != nullptr;
    Tensor Qp = has_w ? linear_apply(Q, wq, d_model, Hq * hd, "Q projection")
                      : Q;
    Tensor Kp = has_w ? linear_apply(K, wk, d_model, Hkv * hd, "K projection")
                      : K;
    Tensor Vp = has_w ? linear_apply(V, wv, d_model, Hkv * hd, "V projection")
                      : V;
    const SeqShape qs = seq_shape(Qp, "Q");
    if (qs.D != Hq * hd)
        throw std::invalid_argument("Q width does not match n_heads*head_dim");

    KvResolved kv = resolve_kv(Kp, Vp, Hkv, hd, cache, layer);
    Tensor Kh = expand_heads(kv.K, Hq, "K");
    Tensor Vh = expand_heads(kv.V, Hq, "V");
    Tensor Qh = to_heads(Qp, Hq, hd, "Q");

    const int64_t Sq = qs.S, Sk = Kh.dim(2);
    const float* additive = nullptr;
    if (mask.data() != nullptr) {
        if (mask.numel() != Sq * Sk)
            throw std::invalid_argument(
                "attention mask must have numel == S_q * S_k (post-cache S_k)");
        additive = mask.data<float>();
    }
    std::vector<float> alibi_storage;
    const float* alibi = nullptr;
    if (alibi_slopes) {
        alibi_storage.assign((size_t)Hq * Sq * Sk, 0.0f);
        const int64_t offset = Sk - Sq;
        for (int64_t h = 0; h < Hq; ++h) {
            const float slope = (*alibi_slopes)[(size_t)h];
            for (int64_t i = 0; i < Sq; ++i) {
                const int64_t qpos = i + offset;
                for (int64_t j = 0; j < Sk; ++j) {
                    const int64_t dist = qpos >= j ? qpos - j : j - qpos;
                    alibi_storage[(((size_t)h * Sq) + i) * Sk + j] =
                        -slope * (float)dist;
                }
            }
        }
        alibi = alibi_storage.data();
    }

    Tensor merged(Shape{qs.B, Sq, Hq * hd});
    {
        std::vector<float> oheads((size_t)qs.B * Hq * Sq * hd);
        attention_core(Qh, Kh, Vh, scale, additive, alibi, window, oheads.data());
        float* md = merged.data<float>();
        for (int64_t b = 0; b < qs.B; ++b)
            for (int64_t s = 0; s < Sq; ++s)
                for (int64_t h = 0; h < Hq; ++h)
                    std::memcpy(md + ((b * Sq + s) * Hq + h) * hd,
                                oheads.data() + ((b * Hq + h) * Sq + s) * hd,
                                (size_t)hd * sizeof(float));
    }
    Tensor out = wo.data() != nullptr
                     ? linear_apply(merged, wo, Hq * hd, d_model, "output projection")
                     : merged;
    if (Q.rank() == 2) {
        return out.reshape(Shape{qs.S, out.dim(2)});
    }
    return out;
}

void set_weights_checked(Tensor& wq, Tensor& wk, Tensor& wv, Tensor& wo,
                         Tensor q_, Tensor k_, Tensor v_, Tensor o_,
                         int64_t d_model, int64_t q_dim, int64_t kv_dim,
                         const char* what) {
    if (q_.numel() != d_model * q_dim || k_.numel() != d_model * kv_dim ||
        v_.numel() != d_model * kv_dim || o_.numel() != q_dim * d_model)
        throw std::invalid_argument(std::string(what) +
                                    ": projection weight shapes mismatch");
    wq = std::move(q_);
    wk = std::move(k_);
    wv = std::move(v_);
    wo = std::move(o_);
}

}  // namespace

// ========================================================================
// MultiQueryAttention
// ========================================================================

MultiQueryAttention::MultiQueryAttention(int64_t d_model, int64_t n_heads, int64_t d_kv)
    : d_model_(d_model), n_heads_(n_heads) {
    check_ctor(d_model, n_heads, "MultiQueryAttention");
    const int64_t hd = d_model / n_heads;
    d_kv_ = (d_kv > 0) ? d_kv : hd;
    scale_ = 1.0f / std::sqrt((float)d_kv_);
}

void MultiQueryAttention::set_weights(const Tensor& w_q, const Tensor& w_k,
                                      const Tensor& w_v, const Tensor& w_o) {
    const int64_t hd = d_model_ / n_heads_;
    set_weights_checked(w_q_, w_k_, w_v_, w_o_, w_q, w_k, w_v, w_o,
                        d_model_, n_heads_ * hd, d_kv_, "MultiQueryAttention");
}

Tensor MultiQueryAttention::forward(const Tensor& Q, const Tensor& K, const Tensor& V,
                                    const Tensor& mask, KVCache* cache, int layer) {
    const int64_t hd = d_model_ / n_heads_;
    return attention_forward_impl(Q, K, V, mask, cache, layer, d_model_, n_heads_,
                                  /*Hkv=*/1, d_kv_, scale_, w_q_, w_k_, w_v_, w_o_,
                                  /*window=*/0, nullptr);
}

// ========================================================================
// GroupedQueryAttention
// ========================================================================

GroupedQueryAttention::GroupedQueryAttention(int64_t d_model, int64_t n_heads,
                                             int64_t n_kv_heads)
    : d_model_(d_model), n_heads_(n_heads), n_kv_heads_(n_kv_heads) {
    check_ctor(d_model, n_heads, "GroupedQueryAttention");
    if (n_kv_heads <= 0 || n_kv_heads > n_heads || n_heads % n_kv_heads != 0)
        throw std::invalid_argument(
            "GroupedQueryAttention: n_heads must be divisible by n_kv_heads");
    head_dim_ = d_model / n_heads;
    n_groups_ = n_heads / n_kv_heads;
    scale_ = 1.0f / std::sqrt((float)head_dim_);
}

void GroupedQueryAttention::set_weights(const Tensor& w_q, const Tensor& w_k,
                                        const Tensor& w_v, const Tensor& w_o) {
    set_weights_checked(w_q_, w_k_, w_v_, w_o_, w_q, w_k, w_v, w_o,
                        d_model_, n_heads_ * head_dim_, n_kv_heads_ * head_dim_,
                        "GroupedQueryAttention");
}

void GroupedQueryAttention::expand_kv_heads(const Tensor& K, const Tensor& V,
                                            Tensor& K_exp, Tensor& V_exp) const {
    if (K.rank() != 4 || V.rank() != 4 || K.dim(1) != n_kv_heads_ ||
        V.dim(1) != n_kv_heads_)
        throw std::invalid_argument(
            "GroupedQueryAttention::expand_kv_heads: expected {B,n_kv,S,hd}");
    K_exp = expand_heads(K, n_heads_, "K");
    V_exp = expand_heads(V, n_heads_, "V");
}

Tensor GroupedQueryAttention::forward(const Tensor& Q, const Tensor& K, const Tensor& V,
                                      const Tensor& mask, KVCache* cache, int layer) {
    (void)n_groups_;
    return attention_forward_impl(Q, K, V, mask, cache, layer, d_model_, n_heads_,
                                  n_kv_heads_, head_dim_, scale_, w_q_, w_k_, w_v_,
                                  w_o_, /*window=*/0, nullptr);
}

// ========================================================================
// SlidingWindowAttention
// ========================================================================

SlidingWindowAttention::SlidingWindowAttention(int64_t d_model, int64_t n_heads,
                                               int64_t window_size)
    : d_model_(d_model), n_heads_(n_heads), window_size_(window_size) {
    check_ctor(d_model, n_heads, "SlidingWindowAttention");
    if (window_size <= 0)
        throw std::invalid_argument("SlidingWindowAttention: window_size must be positive");
    head_dim_ = d_model / n_heads;
    scale_ = 1.0f / std::sqrt((float)head_dim_);
}

void SlidingWindowAttention::set_weights(const Tensor& w_q, const Tensor& w_k,
                                         const Tensor& w_v, const Tensor& w_o) {
    set_weights_checked(w_q_, w_k_, w_v_, w_o_, w_q, w_k, w_v, w_o,
                        d_model_, n_heads_ * head_dim_, n_heads_ * head_dim_,
                        "SlidingWindowAttention");
}

Tensor SlidingWindowAttention::forward(const Tensor& Q, const Tensor& K, const Tensor& V,
                                       const Tensor& mask, KVCache* cache, int layer) {
    return attention_forward_impl(Q, K, V, mask, cache, layer, d_model_, n_heads_,
                                  n_heads_, head_dim_, scale_, w_q_, w_k_, w_v_, w_o_,
                                  window_size_, nullptr);
}

// ========================================================================
// ALiBi
// ========================================================================

ALiBi::ALiBi(int64_t n_heads) : n_heads_(n_heads), scale_(1.0f) {
    if (n_heads <= 0)
        throw std::invalid_argument("ALiBi: n_heads must be positive");
    compute_slopes();
}

void ALiBi::compute_slopes() {
    // Standard ALiBi geometric slopes: slope_h = 2^(-8*(h+1)/n_heads).
    // For power-of-two head counts this is exactly the Press et al.
    // sequence (start = 2^(-8/n), ratio = start); for other counts it is
    // the smooth generalization (every head gets a distinct slope).
    slopes_.assign((size_t)n_heads_, 0.0f);
    for (int64_t h = 0; h < n_heads_; ++h) {
        slopes_[(size_t)h] =
            std::pow(2.0f, -8.0f * (float)(h + 1) / (float)n_heads_);
    }
    // scale_ multiplies the 1/sqrt(head_dim) score scale in forward
    // (kept at 1.0; head dim is inferred from Q there).
}

Tensor ALiBi::build_alibi_bias(int64_t S_Q, int64_t S_K) const {
    if (S_Q <= 0 || S_K <= 0)
        throw std::invalid_argument("ALiBi::build_alibi_bias: sizes must be positive");
    Tensor bias(Shape{n_heads_, S_Q, S_K});
    float* bd = bias.data<float>();
    const int64_t offset = S_K - S_Q;
    for (int64_t h = 0; h < n_heads_; ++h) {
        const float slope = slopes_[(size_t)h];
        for (int64_t i = 0; i < S_Q; ++i) {
            const int64_t qpos = i + offset;
            for (int64_t j = 0; j < S_K; ++j) {
                const int64_t dist = qpos >= j ? qpos - j : j - qpos;
                bd[(((size_t)h * S_Q) + i) * S_K + j] = -slope * (float)dist;
            }
        }
    }
    return bias;
}

Tensor ALiBi::forward(const Tensor& Q, const Tensor& K, const Tensor& V,
                      const Tensor& mask, KVCache* cache, int layer) {
    const SeqShape qs = seq_shape(Q, "Q");
    if (qs.D % n_heads_ != 0)
        throw std::invalid_argument("ALiBi: Q width must be divisible by n_heads");
    const int64_t hd = qs.D / n_heads_;
    const float scale = scale_ / std::sqrt((float)hd);
    Tensor empty;
    return attention_forward_impl(Q, K, V, mask, cache, layer, qs.D, n_heads_,
                                  n_heads_, hd, scale, empty, empty, empty, empty,
                                  /*window=*/0, &slopes_);
}

}  // namespace quant
