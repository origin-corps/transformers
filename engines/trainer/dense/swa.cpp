#include "swa.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace quant {
namespace dense_engine {

SWA::SWA(const std::vector<Tensor*>& params, int start_epoch, int swa_freq)
    : params_(params), start_epoch_(start_epoch),
      swa_freq_(swa_freq > 0 ? swa_freq : 1) {}

void SWA::update(int epoch) {
    if (epoch < start_epoch_) return;
    if ((epoch - start_epoch_) % swa_freq_ != 0) return;
    if (!active_) {
        avg_.clear();
        for (auto* p : params_) avg_.push_back(p->clone());
        n_averaged_ = 1;
        active_ = true;
        return;
    }
    n_averaged_++;
    double inv = 1.0 / (double)n_averaged_;
    for (size_t i = 0; i < params_.size(); i++) {
        float* a = avg_[i].data<float>();
        const float* p = params_[i]->data<float>();
        int64_t n = params_[i]->numel();
        for (int64_t j = 0; j < n; j++)
            a[j] = (float)((double)a[j] + ((double)p[j] - (double)a[j]) * inv);
    }
}

void SWA::swap_to_averaged() {
    if (!active_ || swapped_) return;
    backup_.clear();
    for (auto* p : params_) backup_.push_back(p->clone());
    for (size_t i = 0; i < params_.size(); i++) {
        std::memcpy(params_[i]->data<float>(), avg_[i].data<float>(),
                    (size_t)params_[i]->numel() * sizeof(float));
    }
    swapped_ = true;
}

void SWA::swap_back() {
    if (!swapped_) return;
    for (size_t i = 0; i < params_.size(); i++) {
        std::memcpy(params_[i]->data<float>(), backup_[i].data<float>(),
                    (size_t)params_[i]->numel() * sizeof(float));
    }
    backup_.clear();
    swapped_ = false;
}

SWALR::SWALR(float swa_lr, float anneal_epochs, float base_lr)
    : swa_lr_(swa_lr), anneal_epochs_(anneal_epochs > 0 ? anneal_epochs : 1.0f),
      base_lr_(base_lr) {}

float SWALR::get_lr_epoch(int epoch) const {
    if ((float)epoch >= anneal_epochs_) return swa_lr_;
    float t = (float)epoch / anneal_epochs_;
    return (base_lr_ - swa_lr_) * (1.0f - t) + swa_lr_;
}

float SWALR::get_lr(int step) {
    last_lr_ = get_lr_epoch(step);
    return last_lr_;
}

LRFinderResult analyze_lr_finder(const LRFinderConfig& cfg,
                                 const std::vector<float>& losses) {
    LRFinderResult r;
    r.losses = losses;
    int n = (int)losses.size();
    if (n == 0) return r;
    for (int i = 0; i < n; i++) {
        float frac = (float)i / (float)std::max(1, n - 1);
        float lr = cfg.use_log_space
                       ? std::exp(std::log(cfg.start_lr) +
                                  frac * (std::log(cfg.end_lr) - std::log(cfg.start_lr)))
                       : cfg.start_lr + frac * (cfg.end_lr - cfg.start_lr);
        r.lrs.push_back(lr);
    }
    // Smoothed minimum + divergence detection.
    std::vector<float> smooth;
    float ema = losses[0];
    smooth.push_back(ema);
    for (int i = 1; i < n; i++) {
        ema = (1.0f - cfg.smooth) * ema + cfg.smooth * losses[i];
        smooth.push_back(ema);
    }
    int best = 0;
    for (int i = 0; i < n; i++)
        if (smooth[(size_t)i] < smooth[(size_t)best]) best = i;
    r.min_loss = smooth[(size_t)best];
    float div_thresh = r.min_loss * cfg.diverge_threshold;
    for (int i = best; i < n; i++) {
        if (smooth[(size_t)i] > div_thresh) { r.diverged_at = i; break; }
    }
    // Suggested LR: steepest descent point before minimum.
    int steepest = best;
    float steepest_slope = 0.0f;
    for (int i = 1; i <= best; i++) {
        float slope = (smooth[(size_t)i - 1] - smooth[(size_t)i]) /
                      std::max(1e-12f, r.lrs[(size_t)i] - r.lrs[(size_t)i - 1]);
        if (slope > steepest_slope) { steepest_slope = slope; steepest = i; }
    }
    r.suggested_lr = r.lrs[(size_t)steepest];
    return r;
}

} // namespace dense_engine
} // namespace quant
