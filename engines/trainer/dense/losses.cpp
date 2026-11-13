#include "losses.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace quant {
namespace dense_engine {

namespace {
float safe_log(float x) { return std::log(x > 1e-12f ? x : 1e-12f); }
} // namespace

float cross_entropy_loss(const Tensor& logits, const Tensor& labels,
                         float label_smoothing) {
    if (logits.rank() != 2 || labels.rank() != 1)
        throw std::runtime_error("[losses] cross_entropy needs [N,C] logits and [N] labels");
    int64_t N = logits.dim(0), C = logits.dim(1);
    if ((int64_t)labels.numel() != N)
        throw std::runtime_error("[losses] labels length mismatch");
    const float* lg = logits.data<float>();
    const int* lb = labels.data<int>();
    double sum = 0.0;
    for (int64_t n = 0; n < N; n++) {
        float m = lg[n * C];
        for (int64_t c = 1; c < C; c++) m = std::max(m, lg[n * C + c]);
        double s = 0.0;
        for (int64_t c = 0; c < C; c++) s += std::exp((double)lg[n * C + c] - (double)m);
        double lse = (double)m + std::log(s);
        int64_t y = lb[n];
        if (y < 0 || y >= C) throw std::runtime_error("[losses] label out of range");
        double nll = lse - (double)lg[n * C + y];
        if (label_smoothing > 0.0f) {
            double uniform = std::log((double)C);
            nll = (1.0 - label_smoothing) * nll + label_smoothing * (uniform - lse);
        }
        sum += nll;
    }
    return N > 0 ? (float)(sum / (double)N) : 0.0f;
}

float focal_loss(const Tensor& logits, const Tensor& labels, float alpha, float gamma) {
    if (logits.rank() != 2 || labels.rank() != 1)
        throw std::runtime_error("[losses] focal_loss needs [N,C] logits and [N] labels");
    int64_t N = logits.dim(0), C = logits.dim(1);
    if ((int64_t)labels.numel() != N)
        throw std::runtime_error("[losses] focal_loss labels length mismatch");
    const float* lg = logits.data<float>();
    const int* lb = labels.data<int>();
    double sum = 0.0;
    for (int64_t n = 0; n < N; n++) {
        float m = lg[n * C];
        for (int64_t c = 1; c < C; c++) m = std::max(m, lg[n * C + c]);
        double s = 0.0;
        for (int64_t c = 0; c < C; c++) s += std::exp((double)lg[n * C + c] - (double)m);
        double lse = (double)m + std::log(s);
        int64_t y = lb[n];
        if (y < 0 || y >= C) throw std::runtime_error("[losses] focal_loss label out of range");
        double log_pt = (double)lg[n * C + y] - lse;
        double pt = std::exp(log_pt);
        double modulating = std::pow(1.0 - pt, gamma);
        double at = (alpha > 0.0f) ? (y == 1 ? alpha : (1.0 - alpha)) : 1.0;
        sum += at * modulating * (-log_pt);
    }
    return N > 0 ? (float)(sum / (double)N) : 0.0f;
}

float huber_loss(const Tensor& predictions, const Tensor& targets, float delta) {
    if (predictions.numel() != targets.numel())
        throw std::runtime_error("[losses] huber shape mismatch");
    const float* p = predictions.data<float>();
    const float* t = targets.data<float>();
    int64_t n = predictions.numel();
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double d = (double)p[i] - (double)t[i];
        double ad = std::abs(d);
        if (ad <= delta) sum += 0.5 * d * d;
        else sum += delta * (ad - 0.5 * delta);
    }
    return n > 0 ? (float)(sum / (double)n) : 0.0f;
}

float hinge_loss(const Tensor& logits, const Tensor& labels) {
    if (logits.rank() != 2 || labels.rank() != 1)
        throw std::runtime_error("[losses] hinge needs [N,C] logits and [N] labels");
    int64_t N = logits.dim(0), C = logits.dim(1);
    if ((int64_t)labels.numel() != N)
        throw std::runtime_error("[losses] hinge labels length mismatch");
    const float* lg = logits.data<float>();
    const int* lb = labels.data<int>();
    double sum = 0.0;
    for (int64_t n = 0; n < N; n++) {
        int64_t y = lb[n];
        if (y < 0 || y >= C) throw std::runtime_error("[losses] hinge label out of range");
        double correct = lg[n * C + y];
        double max_other = -1e30;
        for (int64_t c = 0; c < C; c++) {
            if (c == y) continue;
            max_other = std::max(max_other, (double)lg[n * C + c]);
        }
        sum += std::max(0.0, 1.0 + max_other - correct);
    }
    return N > 0 ? (float)(sum / (double)N) : 0.0f;
}

float binary_cross_entropy_with_logits(const Tensor& logits, const Tensor& targets) {
    if (logits.numel() != targets.numel())
        throw std::runtime_error("[losses] bce shape mismatch");
    const float* lg = logits.data<float>();
    const float* tg = targets.data<float>();
    int64_t n = logits.numel();
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double z = (double)lg[i];
        double max_val = std::max(0.0, -z);
        double log_exp = std::log(std::exp(-std::abs(z)) + std::exp(-max_val)) + max_val;
        double t = (double)tg[i];
        sum += log_exp - t * z;
    }
    return n > 0 ? (float)(sum / (double)n) : 0.0f;
}

float contrastive_loss(const Tensor& z1, const Tensor& z2, float temperature) {
    if (z1.numel() != z2.numel())
        throw std::runtime_error("[losses] contrastive shape mismatch");
    if (z1.rank() != 2)
        throw std::runtime_error("[losses] contrastive needs 2-D");
    int64_t N = z1.dim(0), D = z1.dim(1);
    const float* a = z1.data<float>();
    const float* b = z2.data<float>();
    std::vector<float> dot(N, 0.0f);
    float norm_sum = 0.0f;
    for (int64_t i = 0; i < N; i++) {
        double da = 0.0, db = 0.0, d = 0.0;
        for (int64_t k = 0; k < D; k++) {
            float va = a[i * D + k], vb = b[i * D + k];
            d += (double)va * (double)vb;
            da += (double)va * (double)va;
            db += (double)vb * (double)vb;
        }
        dot[(size_t)i] = (float)d;
        norm_sum += (float)(std::sqrt(da * db) + 1e-8f);
    }
    double sum = 0.0;
    for (int64_t i = 0; i < N; i++) {
        double num = std::exp((double)dot[(size_t)i] / temperature);
        double den = 0.0;
        for (int64_t j = 0; j < N; j++) {
            double d = 0.0, da = 0.0, db2 = 0.0;
            for (int64_t k = 0; k < D; k++) {
                d += (double)a[i * D + k] * (double)b[j * D + k];
                da += (double)a[i * D + k] * (double)a[i * D + k];
                db2 += (double)b[j * D + k] * (double)b[j * D + k];
            }
            den += std::exp(d / (temperature * (std::sqrt(da * db2) + 1e-8)));
        }
        sum += -std::log(num / (den + 1e-12));
    }
    return N > 0 ? (float)(sum / (double)N) : 0.0f;
}

float triplet_loss(const Tensor& anchor, const Tensor& positive,
                   const Tensor& negative, float margin) {
    if (anchor.numel() != positive.numel() || anchor.numel() != negative.numel())
        throw std::runtime_error("[losses] triplet shape mismatch");
    const float* a = anchor.data<float>();
    const float* p = positive.data<float>();
    const float* n = negative.data<float>();
    int64_t n_el = anchor.numel();
    double sum = 0.0;
    for (int64_t i = 0; i < n_el; i++) {
        double d_ap = (double)a[i] - (double)p[i];
        double d_an = (double)a[i] - (double)n[i];
        sum += std::max(0.0, d_ap * d_ap - d_an * d_an + margin);
    }
    return n_el > 0 ? (float)(sum / (double)n_el) : 0.0f;
}

float mean_squared_error(const Tensor& predictions, const Tensor& targets) {
    if (predictions.numel() != targets.numel())
        throw std::runtime_error("[losses] mse shape mismatch");
    const float* p = predictions.data<float>();
    const float* t = targets.data<float>();
    int64_t n = predictions.numel();
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double d = (double)p[i] - (double)t[i];
        sum += d * d;
    }
    return n > 0 ? (float)(sum / (double)n) : 0.0f;
}

float mean_absolute_error(const Tensor& predictions, const Tensor& targets) {
    if (predictions.numel() != targets.numel())
        throw std::runtime_error("[losses] mae shape mismatch");
    const float* p = predictions.data<float>();
    const float* t = targets.data<float>();
    int64_t n = predictions.numel();
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) sum += std::abs((double)p[i] - (double)t[i]);
    return n > 0 ? (float)(sum / (double)n) : 0.0f;
}

float kl_divergence(const Tensor& log_p, const Tensor& q) {
    if (log_p.numel() != q.numel())
        throw std::runtime_error("[losses] kl shape mismatch");
    const float* lp = log_p.data<float>();
    const float* qv = q.data<float>();
    int64_t n = log_p.numel();
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double qi = (double)qv[i];
        if (qi > 0.0) sum += qi * ((double)lp[i] - std::log(qi));
    }
    return (float)(sum / (double)n);
}

float js_divergence(const Tensor& p, const Tensor& q) {
    if (p.numel() != q.numel())
        throw std::runtime_error("[losses] js shape mismatch");
    const float* pv = p.data<float>();
    const float* qv = q.data<float>();
    int64_t n = p.numel();
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double pi = (double)pv[i], qi = (double)qv[i];
        double m = 0.5 * (pi + qi);
        if (pi > 0.0) sum += 0.5 * pi * std::log(pi / m);
        if (qi > 0.0) sum += 0.5 * qi * std::log(qi / m);
    }
    return (float)(sum / (double)n);
}

float cosine_similarity_loss(const Tensor& x, const Tensor& y) {
    if (x.numel() != y.numel())
        throw std::runtime_error("[losses] cosine shape mismatch");
    const float* a = x.data<float>();
    const float* b = y.data<float>();
    int64_t n = x.numel();
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int64_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    double denom = std::sqrt(na * nb) + 1e-12;
    return (float)(1.0 - dot / denom);
}

float l1_regularization(const std::vector<Tensor*>& params, float lambda) {
    double sum = 0.0;
    for (auto* p : params) {
        if (!p) continue;
        const float* d = p->data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) sum += std::abs((double)d[i]);
    }
    return (float)(lambda * sum);
}

float l2_regularization(const std::vector<Tensor*>& params, float lambda) {
    double sum = 0.0;
    for (auto* p : params) {
        if (!p) continue;
        const float* d = p->data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) sum += (double)d[i] * (double)d[i];
    }
    return (float)(0.5 * lambda * sum);
}

float max_margin_loss(const Tensor& scores, const Tensor& labels, float margin) {
    if (scores.numel() != labels.numel())
        throw std::runtime_error("[losses] max_margin shape mismatch");
    const float* s = scores.data<float>();
    const int* lb = labels.data<int>();
    int64_t n = scores.numel();
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double y = (double)lb[i];
        sum += std::max(0.0, margin - y * (double)s[i]);
    }
    return n > 0 ? (float)(sum / (double)n) : 0.0f;
}

} // namespace dense_engine
} // namespace quant
