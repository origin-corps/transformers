#include "projection.h"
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
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x2545F491ull;
    for (int64_t i = 0; i < rows * cols; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = (float)(u * 2.0 * scale);
    }
}

Tensor mm(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.dim(1) != b.dim(0))
        throw std::runtime_error("[projection] matmul shape mismatch");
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

Tensor softmax_rows_local(const Tensor& logits) {
    int64_t rows = logits.dim(0), cols = logits.dim(1);
    Tensor out = logits.clone();
    float* d = out.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        float* row = d + r * cols;
        float m = row[0];
        for (int64_t c = 1; c < cols; c++) m = std::max(m, row[c]);
        double s = 0.0;
        for (int64_t c = 0; c < cols; c++) {
            row[c] = std::exp(row[c] - m);
            s += row[c];
        }
        for (int64_t c = 0; c < cols; c++) row[c] = (float)((double)row[c] / s);
    }
    return out;
}

} // namespace

ModalityAdapter::ModalityAdapter(const AdapterConfig& cfg) : cfg_(cfg) {
    // Weights are stored [in, hidden] and [hidden, out] so forward can do
    // mm(x[N,in], w_down_[in,hidden]) then mm(h[N,hidden], w_up_[hidden,out]).
    init_matrix(w_down_, cfg.in_dim, cfg.hidden_dim, 0xD001ull);
    init_matrix(w_up_, cfg.hidden_dim, cfg.out_dim, 0x0A11ull);
    b_down_ = Tensor::zeros({cfg.hidden_dim});
    b_up_ = Tensor::zeros({cfg.out_dim});
}

Tensor ModalityAdapter::forward(const Tensor& x) const {
    Tensor h = mm(x, w_down_);
    float* hd = h.data<float>();
    const float* bd = b_down_.data<float>();
    for (int64_t i = 0; i < h.dim(0); i++)
        for (int64_t j = 0; j < cfg_.hidden_dim; j++) {
            float v = hd[i * cfg_.hidden_dim + j] + bd[j];
            if (cfg_.activation == 1)
                hd[i * cfg_.hidden_dim + j] = v > 0 ? v : 0;
            else if (cfg_.activation == 2)
                hd[i * cfg_.hidden_dim + j] = v / (1.0f + std::exp(-v));
            else
                hd[i * cfg_.hidden_dim + j] = v;
        }
    Tensor out = mm(h, w_up_);
    if (cfg_.residual && x.dim(1) == cfg_.out_dim) {
        float* od = out.data<float>();
        const float* xd = x.data<float>();
        for (int64_t i = 0; i < out.numel(); i++) od[i] += xd[i];
    }
    return out;
}

int64_t ModalityAdapter::param_count() const {
    return cfg_.hidden_dim * cfg_.in_dim + cfg_.out_dim * cfg_.hidden_dim +
           cfg_.hidden_dim + cfg_.out_dim;
}

void ModalityAdapter::get_parameters(std::vector<Tensor*>& params) {
    params.push_back(&w_down_);
    params.push_back(&b_down_);
    params.push_back(&w_up_);
    params.push_back(&b_up_);
}

QueryProjector::QueryProjector(const QueryProjectorConfig& cfg) : cfg_(cfg) {
    int64_t qd = cfg_.query_dim;
    queries_ = Tensor::zeros({cfg_.num_queries, qd});
    float* d = queries_.data<float>();
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (int64_t i = 0; i < cfg_.num_queries * qd; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = u * 0.02f;
    }
    for (int64_t l = 0; l < cfg_.cross_layers; l++) {
        Tensor wq, wk, wv, wo;
        init_matrix(wq, qd, qd, 0x51ull + (uint64_t)l);
        init_matrix(wk, cfg_.kv_dim, qd, 0x52ull + (uint64_t)l);
        init_matrix(wv, cfg_.kv_dim, qd, 0x53ull + (uint64_t)l);
        init_matrix(wo, qd, qd, 0x54ull + (uint64_t)l);
        wq_.push_back(std::move(wq));
        wk_.push_back(std::move(wk));
        wv_.push_back(std::move(wv));
        wo_.push_back(std::move(wo));
    }
}

Tensor QueryProjector::forward(const Tensor& kv_features) const {
    if (kv_features.rank() != 2 || kv_features.dim(1) != cfg_.kv_dim)
        throw std::runtime_error("[projection] QueryProjector bad kv shape");
    Tensor ctx = kv_features;
    Tensor z = const_cast<QueryProjector*>(this)->queries_.clone();
    for (size_t l = 0; l < wq_.size(); l++) {
        Tensor q = mm(z, wq_[l]);
        Tensor k = mm(ctx, wk_[l]);
        Tensor v = mm(ctx, wv_[l]);
        int64_t N = q.dim(0), M = k.dim(0);
        Tensor scores = Tensor::zeros({N, M});
        float* sc = scores.data<float>();
        const float* qp = q.data<float>();
        const float* kp = k.data<float>();
        float scale = 1.0f / std::sqrt((float)cfg_.query_dim);
        for (int64_t i = 0; i < N; i++)
            for (int64_t j = 0; j < M; j++) {
                double acc = 0.0;
                for (int64_t d = 0; d < cfg_.query_dim; d++)
                    acc += (double)qp[i * cfg_.query_dim + d] *
                           (double)kp[j * cfg_.query_dim + d];
                sc[i * M + j] = (float)(acc * (double)scale);
            }
        Tensor probs = softmax_rows_local(scores);
        const float* pp = probs.data<float>();
        const float* vp = v.data<float>();
        Tensor ctx_new = Tensor::zeros({N, cfg_.query_dim});
        float* cn = ctx_new.data<float>();
        for (int64_t i = 0; i < N; i++)
            for (int64_t d = 0; d < cfg_.query_dim; d++) {
                double acc = 0.0;
                for (int64_t j = 0; j < M; j++)
                    acc += (double)pp[i * M + j] * (double)vp[j * cfg_.query_dim + d];
                cn[i * cfg_.query_dim + d] = (float)acc;
            }
        Tensor upd = mm(ctx_new, wo_[l]);
        const float* ud = upd.data<float>();
        float* zd = z.data<float>();
        for (int64_t i = 0; i < z.numel(); i++) zd[i] += ud[i];
        ctx = z;
    }
    return z;
}

int64_t QueryProjector::param_count() const {
    int64_t per = 4 * cfg_.query_dim * cfg_.query_dim +
                  2 * cfg_.kv_dim * cfg_.query_dim;
    return cfg_.num_queries * cfg_.query_dim + cfg_.cross_layers * per;
}

Tensor mean_pool_tokens(const Tensor& tokens) {
    if (tokens.rank() != 2)
        throw std::runtime_error("[projection] mean_pool needs 2-D");
    int64_t N = tokens.dim(0), D = tokens.dim(1);
    Tensor out = Tensor::zeros({1, D});
    const float* t = tokens.data<float>();
    float* o = out.data<float>();
    for (int64_t j = 0; j < D; j++) {
        double acc = 0.0;
        for (int64_t i = 0; i < N; i++) acc += t[i * D + j];
        o[j] = (float)(acc / (double)N);
    }
    return out;
}

Tensor cls_pool_tokens(const Tensor& tokens) {
    if (tokens.rank() != 2)
        throw std::runtime_error("[projection] cls_pool needs 2-D");
    Tensor out = Tensor::zeros({1, tokens.dim(1)});
    std::memcpy(out.data<float>(), tokens.data<float>(),
                tokens.dim(1) * sizeof(float));
    return out;
}

Tensor token_sample(const Tensor& tokens, int64_t target_len) {
    if (tokens.rank() != 2)
        throw std::runtime_error("[projection] token_sample needs 2-D");
    int64_t N = tokens.dim(0), D = tokens.dim(1);
    if (target_len <= 0) throw std::runtime_error("[projection] bad target_len");
    Tensor out = Tensor::zeros({target_len, D});
    const float* t = tokens.data<float>();
    float* o = out.data<float>();
    for (int64_t i = 0; i < target_len; i++) {
        int64_t src = i * N / target_len;
        std::memcpy(o + i * D, t + src * D, D * sizeof(float));
    }
    return out;
}

Tensor l2_normalize(const Tensor& x) {
    if (x.rank() != 2)
        throw std::runtime_error("[projection] l2_normalize needs 2-D");
    int64_t N = x.dim(0), D = x.dim(1);
    Tensor out = x.clone();
    float* o = out.data<float>();
    for (int64_t i = 0; i < N; i++) {
        double n = 0.0;
        for (int64_t j = 0; j < D; j++) n += (double)o[i * D + j] * (double)o[i * D + j];
        n = std::sqrt(n) + 1e-8;
        for (int64_t j = 0; j < D; j++) o[i * D + j] = (float)((double)o[i * D + j] / n);
    }
    return out;
}

} // namespace multimodal_dense
} // namespace quant
