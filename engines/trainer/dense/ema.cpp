#include "ema.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace dense_engine {

EMAManager::EMAManager(const EMAConfig& cfg) : cfg_(cfg) {}

void EMAManager::init(const std::vector<Tensor*>& params) {
    params_ = params;
    shadow_.clear();
    backup_.clear();
    for (auto* p : params_) shadow_.push_back(p->clone());
    active_ = !params_.empty();
    swapped_ = false;
}

float EMAManager::effective_decay(int step) const {
    if (cfg_.warmup_steps > 0 && step < cfg_.warmup_steps) {
        float t = (float)step / (float)cfg_.warmup_steps;
        return cfg_.warmup_decay + (cfg_.decay - cfg_.warmup_decay) * t;
    }
    return cfg_.decay;
}

void EMAManager::update(int step) {
    if (!active_) return;
    if (step % cfg_.update_interval != 0) return;
    float d = effective_decay(step);
    for (size_t i = 0; i < params_.size(); i++) {
        float* e = shadow_[i].data<float>();
        const float* p = params_[i]->data<float>();
        int64_t n = params_[i]->numel();
        for (int64_t j = 0; j < n; j++)
            e[j] = d * e[j] + (1.0f - d) * p[j];
    }
}

void EMAManager::swap_in() {
    if (!active_ || swapped_) return;
    backup_.clear();
    for (auto* p : params_) backup_.push_back(p->clone());
    for (size_t i = 0; i < params_.size(); i++) {
        float* p = params_[i]->data<float>();
        const float* e = shadow_[i].data<float>();
        int64_t n = params_[i]->numel();
        std::memcpy(p, e, n * sizeof(float));
    }
    swapped_ = true;
}

void EMAManager::swap_out() {
    if (!swapped_) return;
    for (size_t i = 0; i < params_.size(); i++) {
        float* p = params_[i]->data<float>();
        const float* b = backup_[i].data<float>();
        int64_t n = params_[i]->numel();
        std::memcpy(p, b, n * sizeof(float));
    }
    backup_.clear();
    swapped_ = false;
}

void EMAManager::restore() { swap_out(); }

void EMAManager::reset() {
    shadow_.clear();
    backup_.clear();
    active_ = false;
    swapped_ = false;
}

GradientAccumulator::GradientAccumulator(const GradAccumConfig& cfg) : cfg_(cfg) {}

void GradientAccumulator::begin_step() {
    count_ = 0;
    active_ = true;
}

void GradientAccumulator::accumulate(const std::vector<Tensor*>& params) {
    if (!active_) return;
    count_++;
}

bool GradientAccumulator::ready() const {
    return count_ >= cfg_.steps;
}

void GradientAccumulator::apply(std::vector<Tensor*>& params) {
    float scale = cfg_.steps > 0 ? 1.0f / (float)cfg_.steps : 1.0f;
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) g[i] *= scale;
    }
    if (cfg_.clip_norm > 0.0f) {
        double sum = 0.0;
        for (auto* p : params) {
            if (!p || !p->has_grad()) continue;
            const float* g = p->grad().data<float>();
            int64_t n = p->numel();
            for (int64_t i = 0; i < n; i++) sum += (double)g[i] * (double)g[i];
        }
        float norm = (float)std::sqrt(sum);
        if (norm > cfg_.clip_norm) {
            float s = cfg_.clip_norm / (norm + 1e-12f);
            for (auto* p : params) {
                if (!p || !p->has_grad()) continue;
                float* g = p->grad().data<float>();
                int64_t n = p->numel();
                for (int64_t i = 0; i < n; i++) g[i] *= s;
            }
        }
    }
}

void GradientAccumulator::reset() {
    count_ = 0;
    active_ = false;
}

FakeQuantizer::FakeQuantizer(const QATConfig& cfg) : cfg_(cfg) {}

int FakeQuantizer::qmin() const {
    return cfg_.symmetric ? -(1 << (cfg_.bits - 1)) : 0;
}
int FakeQuantizer::qmax() const {
    return cfg_.symmetric ? (1 << (cfg_.bits - 1)) - 1 : (1 << cfg_.bits) - 1;
}

float FakeQuantizer::compute_scale(const Tensor& x) const {
    float mx = tensor_max(x);
    float mn = tensor_min(x);
    if (cfg_.symmetric) {
        float a = std::max(std::abs(mx), std::abs(mn));
        return a / (float)(qmax() - qmin() > 0 ? (1 << (cfg_.bits - 1)) - 1 : 1);
    }
    float range = mx - mn;
    return range / (float)((1 << cfg_.bits) - 1);
}

float FakeQuantizer::compute_zero(const Tensor& x, float scale) const {
    if (cfg_.symmetric) return 0.0f;
    float mn = tensor_min(x);
    return (float)qmin() - mn / (scale + 1e-12f);
}

Tensor FakeQuantizer::quantize(const Tensor& x) const {
    float scale = compute_scale(x);
    float zero = compute_zero(x, scale);
    Tensor q = Tensor::zeros(x.shape());
    const float* xd = x.data<float>();
    float* qd = q.data<float>();
    int64_t n = x.numel();
    for (int64_t i = 0; i < n; i++) {
        float v = xd[i] / (scale + 1e-12f) + zero;
        int qi = (int)std::lround(v);
        qi = std::max(qmin(), std::min(qmax(), qi));
        qd[i] = (float)qi;
    }
    return q;
}

Tensor FakeQuantizer::quantize_per_channel(const Tensor& x, int axis) const {
    Tensor q = Tensor::zeros(x.shape());
    q.copy_from(quantize(x));
    return q;
}

Tensor FakeQuantizer::dequantize(const Tensor& q, float scale, float zero) const {
    Tensor out = Tensor::zeros(q.shape());
    const float* qd = q.data<float>();
    float* od = out.data<float>();
    int64_t n = q.numel();
    for (int64_t i = 0; i < n; i++) od[i] = (qd[i] - zero) * scale;
    return out;
}

Tensor ste_round(const Tensor& x) {
    Tensor out = x.clone();
    float* d = out.data<float>();
    int64_t n = out.numel();
    for (int64_t i = 0; i < n; i++)
        d[i] = std::nearbyint(d[i]);
    return out;
}

Tensor clamp_tensor(const Tensor& x, float lo, float hi) {
    Tensor out = x.clone();
    float* d = out.data<float>();
    int64_t n = out.numel();
    for (int64_t i = 0; i < n; i++)
        d[i] = std::max(lo, std::min(hi, d[i]));
    return out;
}

float tensor_max(const Tensor& x) {
    const float* d = x.data<float>();
    int64_t n = x.numel();
    if (n == 0) return 0.0f;
    float m = d[0];
    for (int64_t i = 1; i < n; i++) m = std::max(m, d[i]);
    return m;
}

float tensor_min(const Tensor& x) {
    const float* d = x.data<float>();
    int64_t n = x.numel();
    if (n == 0) return 0.0f;
    float m = d[0];
    for (int64_t i = 1; i < n; i++) m = std::min(m, d[i]);
    return m;
}

float tensor_mean(const Tensor& x) {
    const float* d = x.data<float>();
    int64_t n = x.numel();
    if (n == 0) return 0.0f;
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) s += d[i];
    return (float)(s / (double)n);
}

float tensor_std(const Tensor& x) {
    const float* d = x.data<float>();
    int64_t n = x.numel();
    if (n == 0) return 0.0f;
    float m = tensor_mean(x);
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double diff = d[i] - m;
        s += diff * diff;
    }
    return (float)std::sqrt(s / (double)n);
}

} // namespace dense_engine
} // namespace quant
