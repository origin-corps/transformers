#include "precision.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace quant {
namespace dense_engine {

MixedPrecision::MixedPrecision(const PrecisionConfig& cfg)
    : cfg_(cfg), loss_scale_(cfg.enabled ? cfg.init_loss_scale : 1.0f) {}

void MixedPrecision::init() {
    loss_scale_ = cfg_.enabled ? cfg_.init_loss_scale : 1.0f;
    growth_tracker_ = 0;
    last_overflow_step_ = -1;
}

void MixedPrecision::update_scale(bool overflow, int step) {
    if (!cfg_.enabled) return;
    if (overflow) {
        loss_scale_ = std::max(cfg_.min_loss_scale,
                               loss_scale_ * cfg_.backoff_factor);
        growth_tracker_ = 0;
        last_overflow_step_ = step;
    } else {
        growth_tracker_++;
        if (growth_tracker_ >= cfg_.growth_interval) {
            loss_scale_ = std::min(cfg_.max_loss_scale,
                                   loss_scale_ * cfg_.growth_factor);
            growth_tracker_ = 0;
        }
    }
}

Tensor MixedPrecision::scale_loss(const Tensor& loss) const {
    if (!cfg_.enabled) return loss;
    Tensor out = loss.clone();
    float* d = out.data<float>();
    int64_t n = out.numel();
    for (int64_t i = 0; i < n; i++) d[i] *= loss_scale_;
    return out;
}

Tensor MixedPrecision::unscale_gradients(const std::vector<Tensor*>& params) const {
    Tensor scale_t = Tensor::zeros({1});
    float* d = scale_t.data<float>();
    d[0] = 1.0f / loss_scale_;
    return scale_t;
}

bool MixedPrecision::has_overflow(const std::vector<Tensor*>& params) const {
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        const float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) {
            if (!std::isfinite(g[i])) return true;
        }
    }
    return false;
}

void MixedPrecision::zero_grad(std::vector<Tensor*>& params) {
    for (auto* p : params) {
        if (p) p->zero_grad();
    }
}

float to_fp16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 31) & 0x1;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127;
    uint32_t mant = x & 0x007FFFFF;
    uint16_t hsign = (uint16_t)(sign << 15);
    if (exp >= 16) return std::numeric_limits<float>::infinity();
    if (exp < -14) return 0.0f;
    uint16_t hexp = (uint16_t)((exp + 15) << 10);
    uint16_t hmant = (uint16_t)(mant >> 13);
    uint16_t h = hsign | hexp | hmant;
    float out;
    std::memcpy(&out, &h, 2);
    return out;
}

float from_fp16(uint16_t bits) {
    uint32_t sign = (bits >> 15) & 0x1;
    int32_t exp = (int32_t)((bits >> 10) & 0x1F) - 15;
    uint32_t mant = bits & 0x03FF;
    uint32_t x = (sign << 31) | ((uint32_t)(exp + 127) << 23) | (mant << 13);
    float out;
    std::memcpy(&out, &x, 4);
    return out;
}

uint16_t encode_fp16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 31) & 0x1;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127;
    uint32_t mant = x & 0x007FFFFF;
    uint16_t hsign = (uint16_t)(sign << 15);
    if (exp >= 16) return (uint16_t)(hsign | 0x7C00);
    if (exp < -14) return hsign;
    uint16_t hexp = (uint16_t)((exp + 15) << 10);
    uint16_t hmant = (uint16_t)(mant >> 13);
    return (uint16_t)(hsign | hexp | hmant);
}

float to_bf16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t bf = x & 0xFFFF0000;
    float out;
    std::memcpy(&out, &bf, 4);
    return out;
}

float from_bf16(uint16_t bits) {
    uint32_t x = (uint32_t)bits << 16;
    float out;
    std::memcpy(&out, &x, 4);
    return out;
}

} // namespace dense_engine
} // namespace quant
