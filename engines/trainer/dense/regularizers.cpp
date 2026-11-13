#include "regularizers.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace quant {
namespace dense_engine {

float label_smoothing_loss(const Tensor& logits, const Tensor& labels,
                           float smoothing) {
    if (logits.rank() != 2 || labels.rank() != 1)
        throw std::runtime_error("[reg] label_smoothing shape mismatch");
    int64_t rows = logits.dim(0), cols = logits.dim(1);
    const float* lg = logits.data<float>();
    const int* lb = labels.data<int>();
    double sum = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        float m = lg[r * cols];
        for (int64_t c = 1; c < cols; c++) m = std::max(m, lg[r * cols + c]);
        double s = 0.0;
        for (int64_t c = 0; c < cols; c++) s += std::exp((double)lg[r * cols + c] - (double)m);
        double lse = (double)m + std::log(s);
        int64_t y = lb[r];
        double nll = lse - (double)lg[r * cols + y];
        double mean_logit = 0.0;
        for (int64_t c = 0; c < cols; c++) mean_logit += (double)lg[r * cols + c];
        mean_logit /= (double)cols;
        // Uniform-target CE = -(1/C) sum_c log softmax_c = lse - mean(logit).
        double uniform_ce = lse - mean_logit;
        double smoothed = (1.0 - smoothing) * nll + smoothing * uniform_ce;
        sum += smoothed;
    }
    return rows > 0 ? (float)(sum / (double)rows) : 0.0f;
}

Tensor rdrop_kl(const Tensor& p, const Tensor& q) {
    if (p.rank() != 2 || q.rank() != 2 ||
        p.dim(0) != q.dim(0) || p.dim(1) != q.dim(1))
        throw std::runtime_error("[reg] rdrop_kl shape mismatch");
    int64_t rows = p.dim(0), cols = p.dim(1);
    const float* pd = p.data<float>();
    const float* qd = q.data<float>();
    Tensor out = Tensor::zeros({rows, cols});
    float* od = out.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        double psum = 0.0, qsum = 0.0;
        for (int64_t c = 0; c < cols; c++) {
            psum += std::exp((double)pd[r * cols + c]);
            qsum += std::exp((double)qd[r * cols + c]);
        }
        for (int64_t c = 0; c < cols; c++) {
            double pp = std::exp((double)pd[r * cols + c]) / (psum + 1e-12);
            double qq = std::exp((double)qd[r * cols + c]) / (qsum + 1e-12);
            if (pp > 1e-12 && qq > 1e-12)
                od[r * cols + c] = (float)(pp * (std::log(pp) - std::log(qq)));
        }
    }
    return out;
}

float rdrop_consistency(const Tensor& logits_a, const Tensor& logits_b,
                        float alpha) {
    Tensor kl = rdrop_kl(logits_a, logits_b);
    int64_t rows = kl.dim(0), cols = kl.dim(1);
    const float* d = kl.data<float>();
    double sum = 0.0;
    for (int64_t i = 0; i < rows * cols; i++) sum += d[i];
    return (float)(alpha * sum);
}

float gradient_penalty(const std::vector<Tensor*>& params, float lambda) {
    double sum = 0.0;
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        const float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) sum += (double)g[i] * (double)g[i];
    }
    return (float)(0.5 * lambda * sum);
}

float spectral_norm_power(const Tensor& w, int power_iters) {
    if (w.rank() != 2) return 0.0f;
    int64_t rows = w.dim(0), cols = w.dim(1);
    const float* wd = w.data<float>();
    std::vector<float> u((size_t)rows, 1.0f / std::sqrt((float)rows));
    std::vector<float> v((size_t)cols, 1.0f / std::sqrt((float)cols));
    float sigma = 0.0f;
    for (int it = 0; it < power_iters; it++) {
        std::vector<float> nv((size_t)cols, 0.0f);
        for (int64_t i = 0; i < cols; i++)
            for (int64_t j = 0; j < rows; j++)
                nv[(size_t)i] += (float)wd[j * cols + i] * u[(size_t)j];
        double nvn = 0.0;
        for (auto x : nv) nvn += (double)x * (double)x;
        nvn = std::sqrt(nvn) + 1e-12;
        for (auto& x : nv) x = (float)(x / nvn);

        std::vector<float> nu((size_t)rows, 0.0f);
        for (int64_t i = 0; i < rows; i++)
            for (int64_t j = 0; j < cols; j++)
                nu[(size_t)i] += (float)wd[i * cols + j] * nv[(size_t)j];
        double nun = 0.0;
        for (auto x : nu) nun += (double)x * (double)x;
        nun = std::sqrt(nun) + 1e-12;
        for (auto& x : nu) x = (float)(x / nun);

        u = nu;
        v = nv;
        sigma = (float)nun;
    }
    return sigma;
}

float orthogonality_penalty(const Tensor& w) {
    if (w.rank() != 2) return 0.0f;
    int64_t rows = w.dim(0), cols = w.dim(1);
    const float* wd = w.data<float>();
    double sum = 0.0;
    for (int64_t i = 0; i < rows; i++)
        for (int64_t j = 0; j < rows; j++) {
            double dot = 0.0;
            for (int64_t k = 0; k < cols; k++)
                dot += (double)wd[i * cols + k] * (double)wd[j * cols + k];
            if (i == j)
                sum += (dot - 1.0) * (dot - 1.0);
            else
                sum += dot * dot;
        }
    return (float)(sum / (double)rows);
}

float l2_weight_decay(const std::vector<Tensor*>& params, float coef) {
    double sum = 0.0;
    for (auto* p : params) {
        if (!p) continue;
        const float* d = p->data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) sum += (double)d[i] * (double)d[i];
    }
    return (float)(0.5 * coef * sum);
}

float max_param_norm(const std::vector<Tensor*>& params) {
    float mx = 0.0f;
    for (auto* p : params) {
        if (!p) continue;
        const float* d = p->data<float>();
        int64_t n = p->numel();
        double s = 0.0;
        for (int64_t i = 0; i < n; i++) s += (double)d[i] * (double)d[i];
        mx = std::max(mx, (float)std::sqrt(s));
    }
    return mx;
}

float total_regularization(const RegularizerConfig& cfg,
                           const std::vector<Tensor*>& params) {
    float total = 0.0f;
    if (cfg.grad_penalty > 0.0f)
        total += gradient_penalty(params, cfg.grad_penalty);
    if (cfg.l2 > 0.0f)
        total += l2_weight_decay(params, cfg.l2);
    if (cfg.spectral > 0.0f) {
        for (auto* p : params)
            if (p && p->rank() == 2)
                total += cfg.spectral * spectral_norm_power(*p, 1);
    }
    return total;
}

} // namespace dense_engine
} // namespace quant
