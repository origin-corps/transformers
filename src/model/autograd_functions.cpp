#include "quant/autograd_functions.h"

#include "quant/autograd.h"

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstring>

#if defined(QUANT_AVX2) || defined(__AVX2__)
#    include <immintrin.h>
#endif

namespace quant {

// ========================================================================
// ScaledDotProductAttentionFunction
// ========================================================================

std::vector<Tensor> ScaledDotProductAttentionFunction::forward(const std::vector<Tensor> & inputs) {
    const Tensor & Q = inputs[0];
    const Tensor & K = inputs[1];
    const Tensor & V = inputs[2];

    B_ = Q.dim(0);
    H_ = Q.dim(1);
    S_ = Q.dim(2);
    D_ = Q.dim(3);
    KV_H_ = K.dim(1);
    S_full_ = K.dim(2);

    float scale = 1.0f / std::sqrt((float) D_);

    Tensor attn_weights({ B_, H_, S_, S_full_ }, DType::F32);
    Tensor attn_out({ B_, H_, S_, D_ }, DType::F32);

    const float * qd = Q.data<float>();
    const float * kd = K.data<float>();
    const float * vd = V.data<float>();
    const bool causal = (S_full_ == S_);
    for (int64_t b = 0; b < B_; ++b) {
        for (int64_t h = 0; h < H_; ++h) {
            const int64_t kh = (b * KV_H_ + h % KV_H_) * S_full_ * D_;
            for (int64_t s = 0; s < S_; ++s) {
                const int64_t row = (b * H_ + h) * S_ + s;
                const int64_t live = causal ? s + 1 : S_full_;
                const float * q = qd + row * D_;
                float * weights = attn_weights.data<float>() + row * S_full_;
                for (int64_t t = 0; t < live; ++t) {
                    const float * k = kd + kh + t * D_;
                    float sum = 0;
                    for (int64_t d = 0; d < D_; ++d)
                        sum += q[d] * k[d];
                    weights[t] = sum * scale;
                }
                // In-place softmax leaves the zero-initialized masked suffix untouched.
                softmax_forward_avx2(weights, weights, live);
                float * out = attn_out.data<float>() + row * D_;
                for (int64_t d = 0; d < D_; ++d) {
                    float sum = 0;
                    for (int64_t t = 0; t < live; ++t)
                        sum += weights[t] * vd[kh + t * D_ + d];
                    out[d] = sum;
                }
            }
        }
    }

    saved = inputs;
    saved.push_back(attn_weights);

    return { attn_out };
}

std::vector<Tensor> ScaledDotProductAttentionFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & d_out = grad_output[0];
    const Tensor & Q = saved[0];
    const Tensor & K = saved[1];
    const Tensor & V = saved[2];
    const Tensor & attn_weights = saved[3];

    const float * qd = Q.data<float>();
    const float * kd = K.data<float>();
    const float * vd = V.data<float>();
    const float * wd = attn_weights.data<float>();
    const float * dd = d_out.data<float>();

    Tensor dQ({ B_, H_, S_, D_ }, DType::F32);
    Tensor dK({ B_, KV_H_, S_full_, D_ }, DType::F32);
    Tensor dV({ B_, KV_H_, S_full_, D_ }, DType::F32);
    const float scale = 1.0f / std::sqrt((float) D_);
    const bool causal = S_full_ == S_;
    // Each head consumes its score gradient before the next head starts.
    // Keep the per-head reduction order when several heads share K and V.
    Tensor scores({ S_, S_full_ });
    for (int64_t b = 0; b < B_; ++b) {
        for (int64_t h = 0; h < H_; ++h) {
            const int64_t kh = (b * KV_H_ + h % KV_H_) * S_full_ * D_;
            const int64_t base = (b * H_ + h) * S_;
            for (int64_t s = 0; s < S_; ++s) {
                const int64_t live = causal ? s + 1 : S_full_;
                const float * weights = wd + (base + s) * S_full_;
                const float * g = dd + (base + s) * D_;
                float * ds = scores.data<float>() + s * S_full_;
                for (int64_t t = 0; t < live; ++t) {
                    float sum = 0;
                    for (int64_t d = 0; d < D_; ++d)
                        sum += g[d] * vd[kh + t * D_ + d];
                    ds[t] = sum;
                }
                float dot = 0;
                for (int64_t t = 0; t < live; ++t)
                    dot += weights[t] * ds[t];
                for (int64_t t = 0; t < live; ++t)
                    ds[t] = weights[t] * (ds[t] - dot);

                for (int64_t d = 0; d < D_; ++d) {
                    float sum = 0;
                    for (int64_t t = 0; t < live; ++t)
                        sum += ds[t] * kd[kh + t * D_ + d];
                    dQ.data<float>()[(base + s) * D_ + d] = sum * scale;
                }
            }
            for (int64_t t = 0; t < S_full_; ++t) {
                for (int64_t d = 0; d < D_; ++d) {
                    float sum = 0;
                    for (int64_t s = causal ? t : 0; s < S_; ++s)
                        sum += scores.data<float>()[s * S_full_ + t] * qd[(base + s) * D_ + d];
                    dK.data<float>()[kh + t * D_ + d] += sum * scale;
                }
                for (int64_t d = 0; d < D_; ++d) {
                    float sum = 0;
                    for (int64_t s = causal ? t : 0; s < S_; ++s)
                        sum += wd[(base + s) * S_full_ + t] * dd[(base + s) * D_ + d];
                    dV.data<float>()[kh + t * D_ + d] += sum;
                }
            }
        }
    }

    return { dQ, dK, dV };
}

// ========================================================================
// MatMulFunction
// ========================================================================

namespace {

// All three GEMMs overwrite their full output, including reduction tails.
Tensor matrix_output(int64_t rows, int64_t cols) {
    QUANT_CHECK(rows >= 0 && rows <= INT_MAX && cols >= 0 && cols <= INT_MAX &&
                (uint64_t) rows * cols <= SIZE_MAX / sizeof(float), "matmul: invalid dimensions");
    return Tensor({ rows, cols }, std::make_shared<Buffer>((size_t) rows * cols * sizeof(float)));
}

}  // namespace

std::vector<Tensor> MatMulFunction::forward(const std::vector<Tensor> & inputs) {
    saved = inputs;
    const Tensor & a = inputs[0];
    const Tensor & b = inputs[1];
    const int64_t M = a.dim(0), N = b.dim(0), K = a.dim(1);
    QUANT_CHECK(K == b.dim(1) && K >= 0 && K <= INT_MAX, "matmul: invalid inner dimension");
    Tensor out = matrix_output(M, N);
    kernel::avx2_gemm_bt(a.data<float>(), b.data<float>(), out.data<float>(), (int) M, (int) N, (int) K);
    return { out };
}

std::vector<Tensor> MatMulFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & a = saved[0];
    const Tensor & b = saved[1];
    const int M = (int) a.dim(0), N = (int) b.dim(0), K = (int) a.dim(1);
    QUANT_CHECK(grad_output[0].numel() == (int64_t) M * N, "matmul: gradient size mismatch");
    const float * g = grad_output[0].data<float>();
    // Linear stores W as {out, in}: dX = G W and dW = G^T X.
    std::vector<Tensor> grads(2);
    if (need_input_grad_) {
        grads[0] = matrix_output(M, K);
        kernel::avx2_gemm(g, b.data<float>(), grads[0].data<float>(), M, K, N);
    }
    if (need_weight_grad_) {
        grads[1] = matrix_output(N, K);
        kernel::avx2_gemm_at(g, a.data<float>(), grads[1].data<float>(), N, K, M);
    }
    return grads;
}

// ========================================================================
// AddFunction
// ========================================================================

std::vector<Tensor> AddFunction::forward(const std::vector<Tensor> & inputs) {
    saved = inputs;
    Tensor out(inputs[0].shape(), DType::F32);
    math::add(inputs[0], inputs[1], out);
    return { out };
}

std::vector<Tensor> AddFunction::backward(const std::vector<Tensor> & grad_output) {
    return { grad_output[0], grad_output[0] };
}

// ========================================================================
// SiLUFunction
// ========================================================================

std::vector<Tensor> SiLUFunction::forward(const std::vector<Tensor> & inputs) {
    saved = inputs;
    Tensor out(inputs[0].shape(), DType::F32);
    math::silu(inputs[0], out);
    return { out };
}

std::vector<Tensor> SiLUFunction::backward(const std::vector<Tensor> & grad_output) {
    Tensor g = silu_grad(saved[0], grad_output[0]);
    return { g };
}

// ========================================================================
// MulFunction
// ========================================================================

std::vector<Tensor> MulFunction::forward(const std::vector<Tensor> & inputs) {
    saved = inputs;
    Tensor out(inputs[0].shape(), DType::F32);
    math::mul(inputs[0], inputs[1], out);
    return { out };
}

std::vector<Tensor> MulFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & g = grad_output[0];
    const Tensor & a = saved[0];
    const Tensor & b = saved[1];
    Tensor ga(a.shape(), DType::F32);
    Tensor gb(b.shape(), DType::F32);
    math::mul(g, b, ga);
    math::mul(g, a, gb);
    return { ga, gb };
}

// ========================================================================
// FusedSwiGLUFunction
// ========================================================================

namespace {

float fused_swiglu_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

float fused_swiglu_silu(float x) {
    return x * fused_swiglu_sigmoid(x);
}

}  // namespace

std::vector<Tensor> FusedSwiGLUFunction::forward(const std::vector<Tensor> & inputs) {
    QUANT_CHECK(inputs.size() == 2, "FusedSwiGLU: expects gate, up");
    QUANT_CHECK(inputs[0].shape() == inputs[1].shape(), "FusedSwiGLU: shape mismatch");
    saved = { inputs[0], inputs[1] };
    Tensor out(inputs[0].shape(), DType::F32);
    const float * gate = inputs[0].data<float>();
    const float * up = inputs[1].data<float>();
    float * od = out.data<float>();
    int64_t n = inputs[0].numel();
    for (int64_t i = 0; i < n; ++i)
        od[i] = fused_swiglu_silu(gate[i]) * up[i];
    return { out };
}

std::vector<Tensor> FusedSwiGLUFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & gate_t = saved[0];
    const Tensor & up_t = saved[1];
    const float * gate = gate_t.data<float>();
    const float * up = up_t.data<float>();
    const float * g = grad_output[0].data<float>();
    Tensor grad_gate(gate_t.shape(), DType::F32);
    Tensor grad_up(up_t.shape(), DType::F32);
    float * gg = grad_gate.data<float>();
    float * gu = grad_up.data<float>();
    int64_t n = gate_t.numel();
    for (int64_t i = 0; i < n; ++i) {
        float sig = fused_swiglu_sigmoid(gate[i]);
        float silu = gate[i] * sig;
        float dsilu = sig * (1.0f + gate[i] * (1.0f - sig));
        gg[i] = g[i] * up[i] * dsilu;
        gu[i] = g[i] * silu;
    }
    return { grad_gate, grad_up };
}

// ========================================================================
// RMSNormFunction
// ========================================================================

std::vector<Tensor> RMSNormFunction::forward(const std::vector<Tensor> & inputs) {
    saved = inputs;
    Tensor out(inputs[0].shape(), DType::F32);
    float eps = saved_eps;
    math::rms_norm(inputs[0], inputs[1], eps, out);
    return { out };
}

std::vector<Tensor> RMSNormFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & x = saved[0];
    const Tensor & gamma = saved[1];
    int64_t N = x.numel() / x.dim(x.rank() - 1);
    Tensor dgamma({ gamma.numel() }, DType::F32);
    dgamma.zero_();
    Tensor dx = rms_norm_grad(x, gamma, grad_output[0], (int) N, &dgamma);
    return { dx, dgamma };
}

// ========================================================================
// FusedChunkedCrossEntropyFunction
// ========================================================================

namespace {

int64_t clamped_ce_target(const float * targets, int64_t row, int64_t vocab) {
    int64_t target = (int64_t) targets[row];
    if (target < 0)
        target = 0;
    if (target >= vocab)
        target = vocab - 1;
    return target;
}

// Recompute one output-row logits vector. The projection is hidden @ W^T;
// no materialized [B,V] logits matrix or logits-grad matrix is allocated.
float fill_chunked_ce_logits(
    const float * hidden_row, const float * weight, int64_t vocab, int64_t in_features, float * logits) {
    float max_val = -INFINITY;
    for (int64_t c = 0; c < vocab; ++c) {
        const float * w_row = weight + c * in_features;
        float dot = 0.0f;
        for (int64_t k = 0; k < in_features; ++k)
            dot += hidden_row[k] * w_row[k];
        logits[c] = dot;
        if (dot > max_val)
            max_val = dot;
    }
    return max_val;
}

}  // namespace

std::vector<Tensor> FusedChunkedCrossEntropyFunction::forward(const std::vector<Tensor> & inputs) {
    QUANT_CHECK(inputs.size() == 3, "FusedChunkedCE: expects hidden, output_weight, targets");
    const Tensor & hidden = inputs[0];
    const Tensor & output_weight = inputs[1];
    const Tensor & targets = inputs[2];
    QUANT_CHECK(hidden.rank() == 2, "FusedChunkedCE: hidden must be [B,K]");
    QUANT_CHECK(output_weight.rank() == 2, "FusedChunkedCE: output_weight must be [V,K]");
    QUANT_CHECK(hidden.dim(1) == output_weight.dim(1), "FusedChunkedCE: K mismatch");
    int64_t batch = targets.numel();
    int64_t vocab = output_weight.dim(0);
    int64_t in_features = output_weight.dim(1);
    QUANT_CHECK(batch > 0, "FusedChunkedCE: empty targets");
    QUANT_CHECK(vocab > 0, "FusedChunkedCE: empty vocab");
    QUANT_CHECK(in_features > 0, "FusedChunkedCE: empty K");
    QUANT_CHECK(hidden.dim(0) == batch, "FusedChunkedCE: B mismatch");
    QUANT_CHECK(hidden.numel() == batch * in_features, "FusedChunkedCE: hidden shape mismatch");
    QUANT_CHECK(hidden.data<float>() != nullptr && output_weight.data<float>() != nullptr &&
                    targets.data<float>() != nullptr,
                "FusedChunkedCE: null inputs");

    saved = { hidden, output_weight, targets };
    const float * hd = hidden.data<float>();
    const float * wd = output_weight.data<float>();
    const float * td = targets.data<float>();
    std::vector<float> logits((size_t) vocab);  // one output row, not [B,V]
    float total = 0.0f;

    // Chunk boundaries are explicit; all chunks share the same recompute path
    // used by backward, and no temporary logits tensor grows with B.
    for (int64_t chunk_begin = 0; chunk_begin < batch; chunk_begin += chunk_rows_) {
        int64_t chunk_end = chunk_rows_ >= batch - chunk_begin ? batch : chunk_begin + chunk_rows_;
        for (int64_t row = chunk_begin; row < chunk_end; ++row) {
            float max_val = fill_chunked_ce_logits(hd + row * in_features, wd, vocab, in_features, logits.data());
            float sum_exp = 0.0f;
            for (int64_t c = 0; c < vocab; ++c)
                sum_exp += std::exp(logits[(size_t) c] - max_val);
            float log_sum_exp = max_val + std::log(sum_exp);
            int64_t target = clamped_ce_target(td, row, vocab);
            total += log_sum_exp - logits[(size_t) target];
        }
    }

    Tensor loss(Shape{ 1 }, DType::F32);
    loss.data<float>()[0] = total / (float) batch;
    return { loss };
}

std::vector<Tensor> FusedChunkedCrossEntropyFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & hidden = saved[0];
    const Tensor & output_weight = saved[1];
    const Tensor & targets = saved[2];
    int64_t batch = targets.numel();
    int64_t vocab = output_weight.dim(0);
    int64_t in_features = output_weight.dim(1);

    Tensor grad_hidden(hidden.shape(), DType::F32);
    Tensor grad_weight(output_weight.shape(), DType::F32);
    grad_hidden.zero_();
    grad_weight.zero_();
    float * gh = grad_hidden.data<float>();
    float * gw = grad_weight.data<float>();
    const float * hd = hidden.data<float>();
    const float * wd = output_weight.data<float>();
    const float * td = targets.data<float>();
    std::vector<float> logits((size_t) vocab);
    const float inv_batch = 1.0f / (float) batch;
    float scale = grad_output[0].numel() == 1 ? grad_output[0].data<float>()[0] : 1.0f;

    for (int64_t chunk_begin = 0; chunk_begin < batch; chunk_begin += chunk_rows_) {
        int64_t chunk_end = chunk_rows_ >= batch - chunk_begin ? batch : chunk_begin + chunk_rows_;
        for (int64_t row = chunk_begin; row < chunk_end; ++row) {
            const float * hidden_row = hd + row * in_features;
            float * grad_hidden_row = gh + row * in_features;
            float max_val = fill_chunked_ce_logits(hidden_row, wd, vocab, in_features, logits.data());
            float sum_exp = 0.0f;
            for (int64_t c = 0; c < vocab; ++c)
                sum_exp += std::exp(logits[(size_t) c] - max_val);
            int64_t target = clamped_ce_target(td, row, vocab);

            // Emit per-row d(loss)/d(logit[c]) immediately; no [B,V] logits
            // or logits-grad scratch. Accumulate K-dim grads into final grads.
            for (int64_t c = 0; c < vocab; ++c) {
                float soft = std::exp(logits[(size_t) c] - max_val) / sum_exp;
                float glog = (soft - (c == target ? 1.0f : 0.0f)) * inv_batch;
                const float * w_row = wd + c * in_features;
                float * gw_row = gw + c * in_features;
                for (int64_t k = 0; k < in_features; ++k) {
                    float hk = hidden_row[k];
                    float wk = w_row[k];
                    grad_hidden_row[k] += glog * wk;
                    gw_row[k] += glog * hk;
                }
            }
        }
    }

    if (scale != 1.0f) {
        int64_t nh = grad_hidden.numel();
        for (int64_t i = 0; i < nh; ++i)
            gh[i] *= scale;
        int64_t nw = grad_weight.numel();
        for (int64_t i = 0; i < nw; ++i)
            gw[i] *= scale;
    }
    return { grad_hidden, grad_weight };
}

// ========================================================================
// CrossEntropyFunction
// ========================================================================

std::vector<Tensor> CrossEntropyFunction::forward(const std::vector<Tensor> & inputs) {
    saved = inputs;
    Tensor loss = cross_entropy_loss(inputs[0], inputs[1]);
    return { loss };
}

std::vector<Tensor> CrossEntropyFunction::backward(const std::vector<Tensor> & grad_output) {
    Tensor grad = cross_entropy_grad(saved[0], saved[1]);
    if (grad_output[0].numel() == 1) {
        float scale = grad_output[0].data<float>()[0];
        math::scale(scale, grad, grad);
    }
    return { grad };
}

// ========================================================================
// RotaryFunction
// ========================================================================

RotaryFunction::RotaryFunction(int64_t hd, const Tensor & cos, const Tensor & sin, int64_t ss, int64_t sl) :
    head_dim_(hd),
    cos_cached_(cos),
    sin_cached_(sin),
    seq_start_(ss),
    seq_len_(sl),
    B_(0),
    H_(0),
    S_(0),
    D_(0) {}

std::vector<Tensor> RotaryFunction::forward(const std::vector<Tensor> & inputs) {
    const Tensor & x = inputs[0];
    B_ = x.dim(0);
    H_ = x.dim(1);
    S_ = x.dim(2);
    D_ = x.dim(3);
    Tensor out(x.shape(), DType::F32);
    const float * xd = x.data<float>();
    float * od = out.data<float>();
    const float * cos_d = cos_cached_.data<float>();
    const float * sin_d = sin_cached_.data<float>();
    // ASAN fix (2026-09-14): same rope-window clamp as
    // RotaryEmbedding::apply (heap-buffer-overflow under ASan when
    // generation outruns the cached max_seq_len).
    int64_t cache_rows = cos_cached_.dim(0);
    if (cache_rows <= 0)
        return { out };
    int64_t half = D_ / 2;
    for (int64_t b = 0; b < B_; b++)
        for (int64_t h = 0; h < H_; h++)
            for (int64_t s = 0; s < S_; s++) {
                int64_t base = ((b * H_ + h) * S_ + s) * D_;
                int64_t pos = seq_start_ + s;
                if (pos < 0)
                    pos = 0;
                else if (pos >= cache_rows)
                    pos %= cache_rows;
                for (int64_t d = 0; d < half; d++) {
                    float x1 = xd[base + d];
                    float x2 = xd[base + d + half];
                    float cos_v = cos_d[pos * half + d];
                    float sin_v = sin_d[pos * half + d];
                    od[base + d] = x1 * cos_v - x2 * sin_v;
                    od[base + d + half] = x1 * sin_v + x2 * cos_v;
                }
            }
    return { out };
}

std::vector<Tensor> RotaryFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & grad = grad_output[0];
    Tensor dx(grad.shape(), DType::F32);
    const float * gd = grad.data<float>();
    float * dxd = dx.data<float>();
    const float * cos_d = cos_cached_.data<float>();
    const float * sin_d = sin_cached_.data<float>();
    // ASAN fix (2026-09-14): same rope-window clamp as forward().
    int64_t cache_rows = cos_cached_.dim(0);
    if (cache_rows <= 0)
        return { dx };
    int64_t half = D_ / 2;
    for (int64_t b = 0; b < B_; b++)
        for (int64_t h = 0; h < H_; h++)
            for (int64_t s = 0; s < S_; s++) {
                int64_t base = ((b * H_ + h) * S_ + s) * D_;
                int64_t pos = seq_start_ + s;
                if (pos < 0)
                    pos = 0;
                else if (pos >= cache_rows)
                    pos %= cache_rows;
                for (int64_t d = 0; d < half; d++) {
                    float g1 = gd[base + d];
                    float g2 = gd[base + d + half];
                    float cos_v = cos_d[pos * half + d];
                    float sin_v = sin_d[pos * half + d];
                    dxd[base + d] = g1 * cos_v + g2 * sin_v;
                    dxd[base + d + half] = -g1 * sin_v + g2 * cos_v;
                }
            }
    return { dx };
}

// ========================================================================
// FusedRotaryQKFunction
// ========================================================================

namespace {

void fused_rope_forward_tensor(const Tensor & x,
                               Tensor & out,
                               int64_t H,
                               const float * cos_d,
                               const float * sin_d,
                               int64_t cache_rows,
                               int64_t seq_start) {
    int64_t B = x.dim(0);
    int64_t S = x.dim(2);
    int64_t D = x.dim(3);
    int64_t half = D / 2;
    const float * xd = x.data<float>();
    float * od = out.data<float>();
    for (int64_t b = 0; b < B; ++b)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t s = 0; s < S; ++s) {
                int64_t base = ((b * H + h) * S + s) * D;
                int64_t pos = seq_start + s;
                if (pos < 0)
                    pos = 0;
                else if (pos >= cache_rows)
                    pos %= cache_rows;
                for (int64_t d = 0; d < half; ++d) {
                    float x1 = xd[base + d];
                    float x2 = xd[base + d + half];
                    float cos_v = cos_d[pos * half + d];
                    float sin_v = sin_d[pos * half + d];
                    od[base + d] = x1 * cos_v - x2 * sin_v;
                    od[base + d + half] = x1 * sin_v + x2 * cos_v;
                }
            }
}

void fused_rope_backward_tensor(const Tensor & grad,
                                Tensor & dx,
                                int64_t H,
                                const float * cos_d,
                                const float * sin_d,
                                int64_t cache_rows,
                                int64_t seq_start) {
    int64_t B = grad.dim(0);
    int64_t S = grad.dim(2);
    int64_t D = grad.dim(3);
    int64_t half = D / 2;
    const float * gd = grad.data<float>();
    float * dxd = dx.data<float>();
    for (int64_t b = 0; b < B; ++b)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t s = 0; s < S; ++s) {
                int64_t base = ((b * H + h) * S + s) * D;
                int64_t pos = seq_start + s;
                if (pos < 0)
                    pos = 0;
                else if (pos >= cache_rows)
                    pos %= cache_rows;
                for (int64_t d = 0; d < half; ++d) {
                    float g1 = gd[base + d];
                    float g2 = gd[base + d + half];
                    float cos_v = cos_d[pos * half + d];
                    float sin_v = sin_d[pos * half + d];
                    dxd[base + d] = g1 * cos_v + g2 * sin_v;
                    dxd[base + d + half] = -g1 * sin_v + g2 * cos_v;
                }
            }
}

}  // namespace

FusedRotaryQKFunction::FusedRotaryQKFunction(int64_t, const Tensor & cos, const Tensor & sin, int64_t ss, int64_t) :
    cos_cached_(cos),
    sin_cached_(sin),
    seq_start_(ss) {}

std::vector<Tensor> FusedRotaryQKFunction::forward(const std::vector<Tensor> & inputs) {
    QUANT_CHECK(inputs.size() == 2, "FusedRotaryQK: expects Q, K");
    const Tensor & q = inputs[0];
    const Tensor & k = inputs[1];
    QUANT_CHECK(q.rank() == 4 && k.rank() == 4, "FusedRotaryQK: Q/K must be [B,H,S,D]");
    int64_t B = q.dim(0);
    int64_t S = q.dim(2);
    int64_t D = q.dim(3);
    int64_t Hq = q.dim(1);
    int64_t Hk = k.dim(1);
    QUANT_CHECK(k.dim(0) == B && k.dim(2) == S && k.dim(3) == D, "FusedRotaryQK: Q/K B/S/D mismatch");
    QUANT_CHECK(D % 2 == 0, "FusedRotaryQK: head_dim must be even");
    QUANT_CHECK(cos_cached_.rank() == 2 && sin_cached_.rank() == 2, "FusedRotaryQK: cos/sin must be [cache_rows,half]");
    int64_t cache_rows = cos_cached_.dim(0);
    int64_t half = D / 2;
    QUANT_CHECK(cos_cached_.dim(1) >= half && sin_cached_.dim(1) >= half, "FusedRotaryQK: cache width too small");
    QUANT_CHECK(sin_cached_.dim(0) >= cache_rows, "FusedRotaryQK: sin cache shorter than cos");

    Tensor qout(q.shape(), DType::F32);
    Tensor kout(k.shape(), DType::F32);
    qout.zero_();
    kout.zero_();
    if (cache_rows <= 0)
        return { qout, kout };
    QUANT_CHECK(cos_cached_.data<float>() != nullptr && sin_cached_.data<float>() != nullptr,
                "FusedRotaryQK: null caches");
    const float * cos_d = cos_cached_.data<float>();
    const float * sin_d = sin_cached_.data<float>();
    fused_rope_forward_tensor(q, qout, Hq, cos_d, sin_d, cache_rows, seq_start_);
    fused_rope_forward_tensor(k, kout, Hk, cos_d, sin_d, cache_rows, seq_start_);
    return { qout, kout };
}

std::vector<Tensor> FusedRotaryQKFunction::backward(const std::vector<Tensor> & grad_output) {
    QUANT_CHECK(grad_output.size() == 2, "FusedRotaryQK backward: expects Q/K grads");
    const Tensor & gq = grad_output[0];
    const Tensor & gk = grad_output[1];
    QUANT_CHECK(gq.rank() == 4 && gk.rank() == 4, "FusedRotaryQK backward: rank");
    int64_t B = gq.dim(0);
    int64_t S = gq.dim(2);
    int64_t D = gq.dim(3);
    int64_t Hq = gq.dim(1);
    int64_t Hk = gk.dim(1);
    QUANT_CHECK(gk.dim(0) == B && gk.dim(2) == S && gk.dim(3) == D, "FusedRotaryQK backward: B/S/D mismatch");
    QUANT_CHECK(D % 2 == 0, "FusedRotaryQK backward: head_dim must be even");

    Tensor dxq(gq.shape(), DType::F32);
    Tensor dxk(gk.shape(), DType::F32);
    dxq.zero_();
    dxk.zero_();
    QUANT_CHECK(cos_cached_.rank() == 2 && sin_cached_.rank() == 2,
                "FusedRotaryQK backward: cos/sin must be [cache_rows,half]");
    int64_t cache_rows = cos_cached_.dim(0);
    if (cache_rows <= 0)
        return { dxq, dxk };
    const float * cos_d = cos_cached_.data<float>();
    const float * sin_d = sin_cached_.data<float>();
    int64_t half = D / 2;
    QUANT_CHECK(cos_cached_.dim(1) >= half && sin_cached_.dim(1) >= half,
                "FusedRotaryQK backward: cache width too small");
    QUANT_CHECK(sin_cached_.dim(0) >= cache_rows, "FusedRotaryQK backward: sin cache shorter than cos");
    fused_rope_backward_tensor(gq, dxq, Hq, cos_d, sin_d, cache_rows, seq_start_);
    fused_rope_backward_tensor(gk, dxk, Hk, cos_d, sin_d, cache_rows, seq_start_);
    return { dxq, dxk };
}

// ========================================================================
// BiasAddFunction
// ========================================================================

std::vector<Tensor> BiasAddFunction::forward(const std::vector<Tensor> & inputs) {
    saved = inputs;
    const Tensor & x = inputs[0];
    const Tensor & bias = inputs[1];
    int64_t M = x.dim(0);
    int64_t N = x.dim(1);
    Tensor out(x.shape(), DType::F32);
    const float * xd = x.data<float>();
    const float * bd = bias.data<float>();
    float * od = out.data<float>();
    for (int64_t i = 0; i < M; i++)
        for (int64_t j = 0; j < N; j++)
            od[i * N + j] = xd[i * N + j] + bd[j];
    return { out };
}

std::vector<Tensor> BiasAddFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & d_out = grad_output[0];
    const Tensor & x = saved[0];
    int64_t N = x.dim(x.rank() - 1);
    int64_t numel = d_out.numel();
    const float * gd = d_out.data<float>();
    Tensor d_x(x.shape(), DType::F32);
    std::memcpy(d_x.data<float>(), gd, numel * sizeof(float));
    Tensor d_bias({ N }, DType::F32);
    float * dbd = d_bias.data<float>();
    for (int64_t p = 0; p < numel; p++)
        dbd[p % N] += gd[p];
    return { d_x, d_bias };
}

// ========================================================================
// EmbeddingFunction
// ========================================================================

std::vector<Tensor> EmbeddingFunction::forward(const std::vector<Tensor> & inputs) {
    const Tensor & ids = inputs[0];
    const Tensor & weight = inputs[1];
    int64_t N = ids.numel();
    int64_t D = weight.dim(1);
    int64_t V = weight.dim(0);
    Tensor out({ N, D }, DType::F32);
    const float * id_d = ids.data<float>();
    const float * wd = weight.data<float>();
    float * od = out.data<float>();
    saved = { ids.clone(), weight };
    for (int64_t i = 0; i < N; i++) {
        int64_t token = (int64_t) id_d[i];
        if (token < 0 || token >= V)
            token = 0;
        std::memcpy(od + i * D, wd + token * D, D * sizeof(float));
    }
    return { out };
}

std::vector<Tensor> EmbeddingFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & ids = saved[0];
    const Tensor & weight = saved[1];
    const Tensor & d_out = grad_output[0];
    int64_t N = ids.numel();
    int64_t D = weight.dim(1);
    int64_t V = weight.dim(0);
    const float * id_d = ids.data<float>();
    const float * gd = d_out.data<float>();
    Tensor d_weight(weight.shape(), DType::F32);
    d_weight.zero_();
    float * dwd = d_weight.data<float>();
    for (int64_t i = 0; i < N; i++) {
        int64_t token = (int64_t) id_d[i];
        if (token < 0 || token >= V)
            token = 0;
        for (int64_t d = 0; d < D; d++)
            dwd[token * D + d] += gd[i * D + d];
    }
    return { Tensor(), d_weight };
}

// ========================================================================
// FlattenAttentionFunction
// ========================================================================

FlattenAttentionFunction::FlattenAttentionFunction(int64_t B, int64_t H, int64_t S, int64_t D) :
    B_(B),
    H_(H),
    S_(S),
    D_(D) {}

std::vector<Tensor> FlattenAttentionFunction::forward(const std::vector<Tensor> & inputs) {
    const Tensor & x = inputs[0];
    Tensor out(Shape{ B_ * S_, H_ * D_ }, DType::F32);
    const float * xd = x.data<float>();
    float * od = out.data<float>();
    for (int64_t b = 0; b < B_; b++)
        for (int64_t h = 0; h < H_; h++)
            for (int64_t s = 0; s < S_; s++)
                for (int64_t d = 0; d < D_; d++)
                    od[(b * S_ + s) * (H_ * D_) + h * D_ + d] = xd[((b * H_ + h) * S_ + s) * D_ + d];
    return { out };
}

std::vector<Tensor> FlattenAttentionFunction::backward(const std::vector<Tensor> & grad_output) {
    const Tensor & d_out = grad_output[0];
    Tensor d_x(Shape{ B_, H_, S_, D_ }, DType::F32);
    d_x.zero_();
    const float * dd = d_out.data<float>();
    float * dxd = d_x.data<float>();
    for (int64_t b = 0; b < B_; b++)
        for (int64_t h = 0; h < H_; h++)
            for (int64_t s = 0; s < S_; s++)
                for (int64_t d = 0; d < D_; d++)
                    dxd[((b * H_ + h) * S_ + s) * D_ + d] = dd[(b * S_ + s) * (H_ * D_) + h * D_ + d];
    return { d_x };
}

// ========================================================================
// TransposeFunction
// ========================================================================

TransposeFunction::TransposeFunction(int dim1, int dim2) : dim1_(dim1), dim2_(dim2) {}

std::vector<Tensor> TransposeFunction::forward(const std::vector<Tensor> & inputs) {
    saved = inputs;
    return { inputs[0].transpose(dim1_, dim2_) };
}

std::vector<Tensor> TransposeFunction::backward(const std::vector<Tensor> & grad_output) {
    return { grad_output[0].transpose(dim1_, dim2_) };
}

}  // namespace quant
