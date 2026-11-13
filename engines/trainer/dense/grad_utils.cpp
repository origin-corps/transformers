#include "grad_utils.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace quant {
namespace dense_engine {

float total_grad_norm(const std::vector<Tensor*>& params) {
    double sum = 0.0;
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        const float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) sum += (double)g[i] * (double)g[i];
    }
    return (float)std::sqrt(sum);
}

float total_param_norm(const std::vector<Tensor*>& params) {
    double sum = 0.0;
    for (auto* p : params) {
        if (!p) continue;
        const float* d = p->data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) sum += (double)d[i] * (double)d[i];
    }
    return (float)std::sqrt(sum);
}

float clip_grad_norm(std::vector<Tensor*>& params, float max_norm) {
    float norm = total_grad_norm(params);
    if (norm <= max_norm || norm <= 0.0f) return norm;
    float scale = max_norm / (norm + 1e-12f);
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) g[i] *= scale;
    }
    return norm;
}

float adaptive_grad_clip(std::vector<Tensor*>& params, const AGCConfig& cfg) {
    float max_ratio = 0.0f;
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        const float* pv = p->data<float>();
        const float* g = p->grad().data<float>();
        int64_t n = p->numel();
        double pnorm = 0.0, gnorm = 0.0;
        for (int64_t i = 0; i < n; i++) {
            pnorm += (double)pv[i] * (double)pv[i];
            gnorm += (double)g[i] * (double)g[i];
        }
        pnorm = std::sqrt(pnorm) + cfg.eps;
        gnorm = std::sqrt(gnorm);
        float ratio = (float)(gnorm / pnorm);
        float clip = cfg.clip_factor * (float)std::sqrt((double)n);
        if (ratio > clip && ratio > 0.0f) {
            float scale = clip / ratio;
            float* gmut = p->grad().data<float>();
            for (int64_t i = 0; i < n; i++) gmut[i] *= scale;
            max_ratio = std::max(max_ratio, ratio);
        }
    }
    return max_ratio;
}

ZClip::ZClip(const ZClipConfig& cfg) : cfg_(cfg) {}

void ZClip::update(std::vector<Tensor*>& params) {
    float gn = total_grad_norm(params);
    if (steps_ == 0) {
        mean_ = gn;
        std_ = 0.0f;
    } else {
        mean_ = cfg_.alpha * mean_ + (1.0f - cfg_.alpha) * gn;
        float diff = gn - mean_;
        float var = cfg_.alpha * (std_ * std_) + (1.0f - cfg_.alpha) * diff * diff;
        std_ = std::sqrt(std::max(0.0f, var));
    }
    steps_++;
    threshold_ = (mean_ + cfg_.z_thresh * std_) + cfg_.eps;
    if (gn > threshold_ && gn > 0.0f) {
        float scale = threshold_ / gn;
        for (auto* p : params) {
            if (!p || !p->has_grad()) continue;
            float* g = p->grad().data<float>();
            int64_t n = p->numel();
            for (int64_t i = 0; i < n; i++) g[i] *= scale;
        }
    }
}

void gradient_centralization(std::vector<Tensor*>& params) {
    for (auto* p : params) {
        if (!p || !p->has_grad() || p->rank() != 2) continue;
        int64_t rows = p->dim(0), cols = p->dim(1);
        float* g = p->grad().data<float>();
        for (int64_t r = 0; r < rows; r++) {
            double mean = 0.0;
            for (int64_t c = 0; c < cols; c++) mean += g[r * cols + c];
            mean /= (double)cols;
            for (int64_t c = 0; c < cols; c++)
                g[r * cols + c] = (float)(g[r * cols + c] - mean);
        }
    }
}

void gradient_normalization(std::vector<Tensor*>& params, float norm_type) {
    (void)norm_type;
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        float* g = p->grad().data<float>();
        int64_t n = p->numel();
        double sum = 0.0;
        for (int64_t i = 0; i < n; i++) sum += (double)g[i] * (double)g[i];
        double norm = std::sqrt(sum);
        if (norm > 1e-12) {
            float inv = (float)(1.0 / norm);
            for (int64_t i = 0; i < n; i++) g[i] *= inv;
        }
    }
}

SAM::SAM(const SAMConfig& cfg) : cfg_(cfg) {}

void SAM::first_step(std::vector<Tensor*>& params) {
    backup_.clear();
    for (auto* p : params) backup_.push_back(p->clone());
    float gn = total_grad_norm(params);
    float scale = gn > 1e-12f ? cfg_.rho / (gn + 1e-12f) : 0.0f;
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        float* pv = p->data<float>();
        const float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) pv[i] += scale * g[i];
    }
}

void SAM::second_step(std::vector<Tensor*>& params) {
    for (size_t i = 0; i < params.size(); i++) {
        if (i >= backup_.size()) break;
        params[i]->copy_from(backup_[i]);
    }
    backup_.clear();
}

} // namespace dense_engine
} // namespace quant
