#include "fusion_layers.h"
#include "projection.h"
#include "vision.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace multimodal_dense {

namespace {

void init_matrix(Tensor& t, int64_t rows, int64_t cols, uint64_t seed) {
    t = Tensor::zeros({rows, cols});
    float* d = t.data<float>();
    double scale = 1.0 / std::sqrt((double)cols);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    for (int64_t i = 0; i < rows * cols; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = (float)(u * 2.0 * scale);
    }
}

Tensor mm_local(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.dim(1) != b.dim(0))
        throw std::runtime_error("[fusion] matmul shape mismatch");
    int64_t M = a.dim(0), K = a.dim(1), N = b.dim(1);
    Tensor out = Tensor::zeros({M, N});
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    float* po = out.data<float>();
    for (int64_t i = 0; i < M; i++)
        for (int64_t k = 0; k < K; k++) {
            float av = pa[i * K + k];
            for (int64_t j = 0; j < N; j++) po[i * N + j] += av * pb[k * N + j];
        }
    return out;
}

} // namespace

GatedFusionBlock::GatedFusionBlock(const GatedFusionConfig& cfg) : cfg_(cfg) {
    init_matrix(w_gate_, cfg.dim_a + cfg.dim_b, cfg.out_dim, 0x6A7Eull);
    init_matrix(w_proj_, cfg.dim_a + cfg.dim_b, cfg.out_dim, 0x9A0Eull);
}

Tensor GatedFusionBlock::forward(const Tensor& a, const Tensor& b) const {
    if (a.rank() != 2 || b.rank() != 2 || a.dim(0) != b.dim(0))
        throw std::runtime_error("[fusion] GatedFusionBlock row mismatch");
    if (a.dim(1) != cfg_.dim_a || b.dim(1) != cfg_.dim_b)
        throw std::runtime_error("[fusion] GatedFusionBlock dim mismatch");
    int64_t N = a.dim(0), D = cfg_.dim_a + cfg_.dim_b;
    Tensor cat = Tensor::zeros({N, D});
    float* cd = cat.data<float>();
    const float* ad = a.data<float>();
    const float* bd = b.data<float>();
    for (int64_t i = 0; i < N; i++) {
        std::memcpy(cd + i * D, ad + i * cfg_.dim_a, cfg_.dim_a * sizeof(float));
        std::memcpy(cd + i * D + cfg_.dim_a, bd + i * cfg_.dim_b,
                    cfg_.dim_b * sizeof(float));
    }
    Tensor g = mm_local(cat, w_gate_);
    float* gd = g.data<float>();
    for (int64_t i = 0; i < g.numel(); i++)
        gd[i] = cfg_.use_sigmoid_gate ? 1.0f / (1.0f + std::exp(-gd[i]))
                                      : (gd[i] > 0 ? gd[i] : 0.0f);
    Tensor base = mm_local(cat, w_proj_);
    const float* bp = base.data<float>();
    for (int64_t i = 0; i < g.numel(); i++) gd[i] *= bp[i];
    return g;
}

int64_t GatedFusionBlock::param_count() const {
    return (cfg_.dim_a + cfg_.dim_b) * cfg_.out_dim * 2;
}

CrossAttentionBlock::CrossAttentionBlock(const CrossFusionConfig& cfg) : cfg_(cfg) {
    init_matrix(wq_, cfg.query_dim, cfg.query_dim, 0x51A11ull);
    init_matrix(wk_, cfg.context_dim, cfg.query_dim, 0x52A22ull);
    init_matrix(wv_, cfg.context_dim, cfg.query_dim, 0x53A33ull);
    init_matrix(wo_, cfg.query_dim, cfg.query_dim, 0x54A44ull);
}

Tensor CrossAttentionBlock::forward(const Tensor& query, const Tensor& context) const {
    if (query.rank() != 2 || context.rank() != 2)
        throw std::runtime_error("[fusion] CrossAttentionBlock needs 2-D inputs");
    if (query.dim(1) != cfg_.query_dim || context.dim(1) != cfg_.context_dim)
        throw std::runtime_error("[fusion] CrossAttentionBlock dim mismatch");
    int64_t N = query.dim(0), M = context.dim(0), D = cfg_.query_dim;
    Tensor q = mm_local(query, wq_);
    Tensor k = mm_local(context, wk_);
    Tensor v = mm_local(context, wv_);

    Tensor scores = Tensor::zeros({N, M});
    float* sc = scores.data<float>();
    const float* qp = q.data<float>();
    const float* kp = k.data<float>();
    float scale = 1.0f / std::sqrt((float)D);
    for (int64_t i = 0; i < N; i++)
        for (int64_t j = 0; j < M; j++) {
            double acc = 0.0;
            for (int64_t d = 0; d < D; d++)
                acc += (double)qp[i * D + d] * (double)kp[j * D + d];
            sc[i * M + j] = (float)(acc * (double)scale);
        }
    Tensor probs = softmax_rows(scores);
    const float* pp = probs.data<float>();
    const float* vp = v.data<float>();
    Tensor ctx = Tensor::zeros({N, D});
    float* cn = ctx.data<float>();
    for (int64_t i = 0; i < N; i++)
        for (int64_t d = 0; d < D; d++) {
            double acc = 0.0;
            for (int64_t j = 0; j < M; j++)
                acc += (double)pp[i * M + j] * (double)vp[j * D + d];
            cn[i * D + d] = (float)acc;
        }
    Tensor out = mm_local(ctx, wo_);
    const float* od = out.data<float>();
    const float* qd = query.data<float>();
    float* res = out.data<float>();
    for (int64_t i = 0; i < N * D; i++) res[i] = od[i] + qd[i];
    return out;
}

int64_t CrossAttentionBlock::param_count() const {
    return 3 * cfg_.query_dim * cfg_.query_dim +
           cfg_.context_dim * cfg_.query_dim;
}

CoAttentionStats attention_stats(const Tensor& attn_probs) {
    CoAttentionStats s;
    if (attn_probs.rank() != 2) return s;
    const float* d = attn_probs.data<float>();
    int64_t n = attn_probs.numel();
    s.max_attn = d[0];
    s.min_attn = d[0];
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        sum += d[i];
        if (d[i] > s.max_attn) s.max_attn = d[i];
        if (d[i] < s.min_attn) s.min_attn = d[i];
    }
    s.mean_attn = n > 0 ? (float)(sum / (double)n) : 0.0f;
    double ent = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double v = (double)d[i];
        if (v > 1e-12) ent -= v * std::log(v);
    }
    s.entropy = ent;
    return s;
}

Tensor average_pool2d(const Tensor& x, int64_t stride) {
    if (x.rank() != 3 || stride <= 0)
        throw std::runtime_error("[fusion] average_pool2d needs CHW + stride>0");
    int64_t C = x.dim(0), H = x.dim(1), W = x.dim(2);
    int64_t oh = H / stride, ow = W / stride;
    Tensor out = Tensor::zeros({C, oh, ow});
    const float* src = x.data<float>();
    float* dst = out.data<float>();
    double inv = 1.0 / (double)(stride * stride);
    for (int64_t c = 0; c < C; c++)
        for (int64_t y = 0; y < oh; y++)
            for (int64_t xx = 0; xx < ow; xx++) {
                double acc = 0.0;
                for (int64_t dy = 0; dy < stride; dy++)
                    for (int64_t dx = 0; dx < stride; dx++) {
                        int64_t iy = y * stride + dy, ix = xx * stride + dx;
                        if (iy < H && ix < W)
                            acc += src[c * H * W + iy * W + ix];
                    }
                dst[c * oh * ow + y * ow + xx] = (float)(acc * inv);
            }
    return out;
}

} // namespace multimodal_dense
} // namespace quant
