#include "mm_experts.h"
#include "mm_router.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace multimodal_moe {

namespace {

void init_matrix(Tensor& t, int64_t rows, int64_t cols, uint64_t seed) {
    t = Tensor::zeros({rows, cols});
    float* d = t.data<float>();
    double scale = 1.0 / std::sqrt((double)cols);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x11223344ull;
    for (int64_t i = 0; i < rows * cols; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = (float)(u * 2.0 * scale);
    }
}

float act_fn(float v, int kind) {
    if (kind == 1) return v > 0.0f ? v : 0.0f;
    if (kind == 2) return v / (1.0f + std::exp(-v));
    if (kind == 3)
        return 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
    return v;
}

Tensor mm_local(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.dim(1) != b.dim(0))
        throw std::runtime_error("[mm-experts] matmul shape mismatch");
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

Tensor ln_local(const Tensor& x, const Tensor& gamma, const Tensor& beta) {
    if (x.rank() != 2)
        throw std::runtime_error("[mm-experts] layernorm needs 2-D");
    int64_t N = x.dim(0), D = x.dim(1);
    Tensor out = Tensor::zeros({N, D});
    const float* xd = x.data<float>();
    const float* g = gamma.data<float>();
    const float* b = beta.data<float>();
    float* od = out.data<float>();
    for (int64_t i = 0; i < N; i++) {
        double mean = 0.0, var = 0.0;
        for (int64_t j = 0; j < D; j++) mean += xd[i * D + j];
        mean /= D;
        for (int64_t j = 0; j < D; j++) {
            double d = xd[i * D + j] - mean;
            var += d * d;
        }
        var /= D;
        float inv = (float)(1.0 / std::sqrt(var + 1e-5));
        for (int64_t j = 0; j < D; j++)
            od[i * D + j] = ((float)(xd[i * D + j] - mean) * inv) * g[j] + b[j];
    }
    return out;
}

} // namespace

Tensor modality_embedding(ModalityKind k, int64_t dim) {
    Tensor out = Tensor::zeros({1, dim});
    float* d = out.data<float>();
    uint64_t base = (uint64_t)k * 0x9E3779B9ull;
    for (int64_t i = 0; i < dim; i++) {
        uint64_t s = base ^ (uint64_t)i;
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = u * 0.02f;
    }
    return out;
}

ModalityExpert::ModalityExpert(const ModalityExpertConfig& cfg, uint64_t seed)
    : cfg_(cfg) {
    // Weights stored [in, hidden] / [hidden, out] so forward is
    // mm_local(x[N,in], w1_[in,hidden]) etc. (row-major y = x·W).
    init_matrix(w1_, cfg.input_dim, cfg.hidden_dim, seed + 1);
    init_matrix(w2_, cfg.input_dim, cfg.hidden_dim, seed + 2);
    init_matrix(w3_, cfg.hidden_dim, cfg.output_dim, seed + 3);
    g1_ = Tensor::zeros({cfg.hidden_dim});
    b1_ = Tensor::zeros({cfg.hidden_dim});
    g2_ = Tensor::zeros({cfg.output_dim});
    b2_ = Tensor::zeros({cfg.output_dim});
    float* gp = g1_.data<float>();
    float* b1 = b1_.data<float>();
    float* gp2 = g2_.data<float>();
    float* b2 = b2_.data<float>();
    for (int64_t i = 0; i < cfg.hidden_dim; i++) {
        gp[i] = 1.0f; b1[i] = 0.0f;
    }
    for (int64_t i = 0; i < cfg.output_dim; i++) {
        gp2[i] = 1.0f; b2[i] = 0.0f;
    }
}

Tensor ModalityExpert::forward(const Tensor& x) const {
    if (x.rank() != 2 || x.dim(1) != cfg_.input_dim)
        throw std::runtime_error("[mm-experts] ModalityExpert bad input shape");
    int64_t N = x.dim(0);
    Tensor h1 = mm_local(x, w1_);
    Tensor h2 = mm_local(x, w2_);
    float* h1d = h1.data<float>();
    float* h2d = h2.data<float>();
    for (int64_t i = 0; i < N * cfg_.hidden_dim; i++)
        h1d[i] = act_fn(h1d[i], cfg_.activation) * h2d[i];
    Tensor hn = ln_local(h1, g1_, b1_);
    Tensor out = mm_local(hn, w3_);
    float* od = out.data<float>();
    const float* b2 = b2_.data<float>();
    for (int64_t i = 0; i < N * cfg_.output_dim; i++)
        od[i] += b2[i % cfg_.output_dim];
    return out;
}

int64_t ModalityExpert::param_count() const {
    return cfg_.hidden_dim * cfg_.input_dim * 2 + cfg_.output_dim * cfg_.hidden_dim +
           cfg_.hidden_dim * 2 + cfg_.output_dim * 2;
}

ExpertHandoff::ExpertHandoff(const ExpertPoolConfig& cfg) : cfg_(cfg) {
    uint64_t seed = cfg_.seed;
    for (int64_t m = 0; m < (int64_t)ModalityKind::COUNT; m++) {
        ModalityExpertConfig ec;
        ec.modality = (ModalityKind)m;
        ec.input_dim = cfg_.input_dim;
        ec.hidden_dim = cfg_.hidden_dim;
        ec.output_dim = cfg_.output_dim;
        for (int64_t e = 0; e < cfg_.experts_per_modality; e++)
            experts_.push_back(
                std::make_unique<ModalityExpert>(ec, seed + (uint64_t)m * 100 + (uint64_t)e));
    }
    for (int64_t s = 0; s < cfg_.shared_experts; s++) {
        ModalityExpertConfig ec;
        ec.modality = ModalityKind::JOINT;
        ec.input_dim = cfg_.input_dim;
        ec.hidden_dim = cfg_.hidden_dim;
        ec.output_dim = cfg_.output_dim;
        shared_.push_back(std::make_unique<ModalityExpert>(ec, seed + 5000 + (uint64_t)s));
    }
    init_matrix(embed_, (int64_t)ModalityKind::COUNT, cfg_.input_dim, seed + 9999);
}

ExpertHandoff::ForwardOut ExpertHandoff::forward(const Tensor& x,
                                                  ModalityKind modality) const {
    if (x.rank() != 2 || x.dim(1) != cfg_.input_dim)
        throw std::runtime_error("[mm-experts] ExpertHandoff bad input shape");
    int64_t N = x.dim(0);
    ForwardOut out;
    out.hidden = Tensor::zeros({N, cfg_.output_dim});
    float* od = out.hidden.data<float>();

    int64_t kind = (int64_t)modality;
    if (kind < 0 || kind >= (int64_t)ModalityKind::COUNT)
        kind = (int64_t)ModalityKind::JOINT;
    int64_t base = kind * cfg_.experts_per_modality;
    double wsum = 0.0;
    for (int64_t e = 0; e < cfg_.experts_per_modality; e++) {
        Tensor y = experts_[(size_t)(base + e)]->forward(x);
        const float* yd = y.data<float>();
        for (int64_t i = 0; i < N * cfg_.output_dim; i++) od[i] += yd[i];
        out.weights.push_back(1.0f / (float)cfg_.experts_per_modality);
        wsum += 1.0f / (float)cfg_.experts_per_modality;
    }
    for (auto& s : shared_) {
        Tensor y = s->forward(x);
        const float* yd = y.data<float>();
        for (int64_t i = 0; i < N * cfg_.output_dim; i++) od[i] += yd[i] * 0.25f;
        out.weights.push_back(0.25f / (float)cfg_.shared_experts);
        wsum += 0.25f / (float)cfg_.shared_experts;
    }
    if (wsum > 0.0f) {
        float inv = (float)(1.0 / wsum);
        for (int64_t i = 0; i < N * cfg_.output_dim; i++) od[i] *= inv;
    }
    return out;
}

int64_t ExpertHandoff::param_count() const {
    int64_t per = experts_.empty() ? 0 : experts_[0]->param_count();
    return cfg_.experts_per_modality * (int64_t)ModalityKind::COUNT * per +
           cfg_.shared_experts * per +
           (int64_t)ModalityKind::COUNT * cfg_.input_dim;
}

void ExpertHandoff::get_parameters(std::vector<Tensor*>& params) {
    (void)params;
}

int64_t ExpertHandoff::num_experts() const {
    return (int64_t)experts_.size() + (int64_t)shared_.size();
}

} // namespace multimodal_moe
} // namespace quant
