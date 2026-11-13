#include "pruning.h"
#include <algorithm>
#include <cmath>
#include <random>

namespace quant {
namespace dense_engine {

namespace {
std::vector<float> abs_sorted(const Tensor& w) {
    std::vector<float> a((size_t)w.numel());
    const float* d = w.data<float>();
    for (int64_t i = 0; i < w.numel(); i++) a[(size_t)i] = std::abs(d[i]);
    std::sort(a.begin(), a.end());
    return a;
}
float threshold_for_amount(const Tensor& w, float amount) {
    if (amount <= 0.0f) return 0.0f;
    if (amount >= 1.0f) return 1e30f;
    std::vector<float> a = abs_sorted(w);
    size_t idx = (size_t)(amount * (float)a.size());
    if (idx >= a.size()) idx = a.size() - 1;
    return a[idx];
}
} // namespace

Tensor prune_mask_magnitude(const Tensor& w, float amount) {
    Tensor mask = Tensor::zeros(w.shape());
    float thr = threshold_for_amount(w, amount);
    const float* d = w.data<float>();
    float* m = mask.data<float>();
    for (int64_t i = 0; i < w.numel(); i++)
        m[i] = (std::abs(d[i]) > thr) ? 1.0f : 0.0f;
    return mask;
}

Tensor prune_mask_random(const Tensor& w, float amount, uint64_t seed) {
    Tensor mask = Tensor::zeros(w.shape());
    float* m = mask.data<float>();
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (int64_t i = 0; i < w.numel(); i++) m[i] = (u(rng) > amount) ? 1.0f : 0.0f;
    return mask;
}

Tensor prune_mask_structured(const Tensor& w, float amount, int64_t dim) {
    Tensor mask = Tensor::ones(w.shape());
    if (w.rank() != 2) return mask;
    if (dim != 0 && dim != 1) dim = 0;
    int64_t rows = w.dim(0), cols = w.dim(1);
    const float* d = w.data<float>();
    float* m = mask.data<float>();
    if (dim == 0) {
        std::vector<std::pair<float, int64_t>> norms;
        for (int64_t r = 0; r < rows; r++) {
            double s = 0.0;
            for (int64_t c = 0; c < cols; c++) s += (double)d[r * cols + c] * (double)d[r * cols + c];
            norms.emplace_back((float)std::sqrt(s), r);
        }
        std::sort(norms.begin(), norms.end());
        int64_t prune = (int64_t)(amount * (float)rows);
        for (int64_t i = 0; i < prune && i < rows; i++)
            for (int64_t c = 0; c < cols; c++)
                m[norms[(size_t)i].second * cols + c] = 0.0f;
    } else {
        std::vector<std::pair<float, int64_t>> norms;
        for (int64_t c = 0; c < cols; c++) {
            double s = 0.0;
            for (int64_t r = 0; r < rows; r++) s += (double)d[r * cols + c] * (double)d[r * cols + c];
            norms.emplace_back((float)std::sqrt(s), c);
        }
        std::sort(norms.begin(), norms.end());
        int64_t prune = (int64_t)(amount * (float)cols);
        for (int64_t i = 0; i < prune && i < cols; i++)
            for (int64_t r = 0; r < rows; r++)
                m[r * cols + norms[(size_t)i].second] = 0.0f;
    }
    return mask;
}

void apply_mask_(Tensor& w, const Tensor& mask) {
    float* d = w.data<float>();
    const float* m = mask.data<float>();
    for (int64_t i = 0; i < w.numel(); i++) d[i] *= m[i];
}

void magnitude_prune_(Tensor& w, float amount) {
    Tensor mask = prune_mask_magnitude(w, amount);
    apply_mask_(w, mask);
}

void structured_prune_(Tensor& w, float amount, int64_t dim) {
    Tensor mask = prune_mask_structured(w, amount, dim);
    apply_mask_(w, mask);
}

void random_prune_(Tensor& w, float amount, uint64_t seed) {
    Tensor mask = prune_mask_random(w, amount, seed);
    apply_mask_(w, mask);
}

float sparsity(const Tensor& w) {
    const float* d = w.data<float>();
    int64_t n = w.numel();
    if (n == 0) return 0.0f;
    int64_t zero = 0;
    for (int64_t i = 0; i < n; i++) if (d[i] == 0.0f) zero++;
    return (float)zero / (float)n;
}

float target_sparsity(const Tensor& w, float threshold) {
    const float* d = w.data<float>();
    int64_t n = w.numel();
    if (n == 0) return 0.0f;
    int64_t below = 0;
    for (int64_t i = 0; i < n; i++) if (std::abs(d[i]) <= threshold) below++;
    return (float)below / (float)n;
}

int64_t nonzero_count(const Tensor& w) {
    const float* d = w.data<float>();
    int64_t n = w.numel(), c = 0;
    for (int64_t i = 0; i < n; i++) if (d[i] != 0.0f) c++;
    return c;
}

void prune_global_magnitude_(std::vector<Tensor*>& weights, float amount) {
    std::vector<float> all;
    for (auto* w : weights) {
        if (!w) continue;
        const float* d = w->data<float>();
        for (int64_t i = 0; i < w->numel(); i++) all.push_back(std::abs(d[i]));
    }
    if (all.empty()) return;
    std::sort(all.begin(), all.end());
    size_t idx = (size_t)(amount * (float)all.size());
    if (idx >= all.size()) idx = all.size() - 1;
    float thr = all[idx];
    for (auto* w : weights) {
        if (!w) continue;
        float* d = w->data<float>();
        for (int64_t i = 0; i < w->numel(); i++)
            if (std::abs(d[i]) <= thr) d[i] = 0.0f;
    }
}

float SparsitySchedule::sparsity_at(int step) const {
    if (step <= start_step) return initial;
    if (step >= end_step) return final;
    float t = (float)(step - start_step) / (float)std::max(1, end_step - start_step);
    float inv = 1.0f - std::pow(1.0f - t, (float)power);
    return initial + (final - initial) * inv;
}

std::string prune_kind_name(PruneKind k) {
    switch (k) {
        case PruneKind::MAGNITUDE: return "magnitude";
        case PruneKind::RANDOM: return "random";
        case PruneKind::STRUCTURED: return "structured";
        case PruneKind::GRADIENT: return "gradient";
    }
    return "unknown";
}

bool prune_kind_parse(const std::string& s, PruneKind* out) {
    if (s == "magnitude") { *out = PruneKind::MAGNITUDE; return true; }
    if (s == "random") { *out = PruneKind::RANDOM; return true; }
    if (s == "structured") { *out = PruneKind::STRUCTURED; return true; }
    if (s == "gradient") { *out = PruneKind::GRADIENT; return true; }
    return false;
}

} // namespace dense_engine
} // namespace quant
