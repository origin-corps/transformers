#include "noise.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace quant {
namespace dense_engine {

GradientNoise::GradientNoise(const NoiseConfig& cfg) : cfg_(cfg) {}

float noise_scale_at(int step, const NoiseConfig& cfg) {
    switch (cfg.kind) {
        case NoiseKind::GAUSSIAN: return cfg.std;
        case NoiseKind::UNIFORM: return cfg.std;
        case NoiseKind::CYCLICAL: {
            if (cfg.cycle_length <= 0) return cfg.std;
            int cs = step % cfg.cycle_length;
            float t = (float)cs / (float)cfg.cycle_length;
            return cfg.std * (0.5f + 0.5f * std::cos(2.0f * 3.14159265358979323846f * t));
        }
        case NoiseKind::WARMUP: {
            if (cfg.warmup_steps <= 0) return cfg.std;
            if (step >= cfg.warmup_steps) return 0.0f;
            float t = (float)step / (float)cfg.warmup_steps;
            return cfg.std * t;
        }
        case NoiseKind::ANNEALED: {
            return cfg.eta / std::pow(1.0f + (float)step, cfg.gamma);
        }
        case NoiseKind::SPARSE: return cfg.std;
    }
    return cfg.std;
}

float GradientNoise::current_scale(int step) const {
    return noise_scale_at(step, cfg_);
}

void GradientNoise::inject(std::vector<Tensor*>& params, int step) {
    if (step < 0) step = 0;
    float scale = current_scale(step);
    if (scale <= 0.0f) return;
    std::mt19937_64 rng(cfg_.seed ^ (uint64_t)(step * 2 + 1));
    std::normal_distribution<float> gauss(0.0f, scale);
    std::uniform_real_distribution<float> uni(-scale, scale);
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) {
            switch (cfg_.kind) {
                case NoiseKind::GAUSSIAN:
                case NoiseKind::CYCLICAL:
                case NoiseKind::WARMUP:
                case NoiseKind::ANNEALED:
                    g[i] += gauss(rng);
                    break;
                case NoiseKind::UNIFORM:
                case NoiseKind::SPARSE:
                    g[i] += uni(rng);
                    break;
            }
        }
    }
}

void GradientNoise::inject_sparse(std::vector<Tensor*>& params, int step) {
    float scale = current_scale(step);
    if (scale <= 0.0f) return;
    std::mt19937_64 rng(cfg_.seed ^ (uint64_t)(step * 3 + 7));
    std::bernoulli_distribution drop(1.0 - cfg_.sparsity);
    std::normal_distribution<float> gauss(0.0f, scale);
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++)
            if (drop(rng)) g[i] += gauss(rng);
    }
}

void GradientNoise::inject_cyclical(std::vector<Tensor*>& params, int step) {
    float scale = current_scale(step);
    if (scale <= 0.0f) return;
    std::mt19937_64 rng(cfg_.seed ^ (uint64_t)(step * 5 + 13));
    std::normal_distribution<float> gauss(0.0f, scale);
    for (auto* p : params) {
        if (!p || !p->has_grad()) continue;
        float* g = p->grad().data<float>();
        int64_t n = p->numel();
        for (int64_t i = 0; i < n; i++) g[i] += gauss(rng);
    }
}

std::string noise_kind_name(NoiseKind k) {
    switch (k) {
        case NoiseKind::GAUSSIAN: return "gaussian";
        case NoiseKind::UNIFORM: return "uniform";
        case NoiseKind::CYCLICAL: return "cyclical";
        case NoiseKind::WARMUP: return "warmup";
        case NoiseKind::ANNEALED: return "annealed";
        case NoiseKind::SPARSE: return "sparse";
    }
    return "unknown";
}

bool noise_kind_parse(const std::string& s, NoiseKind* out) {
    if (s == "gaussian") { *out = NoiseKind::GAUSSIAN; return true; }
    if (s == "uniform") { *out = NoiseKind::UNIFORM; return true; }
    if (s == "cyclical") { *out = NoiseKind::CYCLICAL; return true; }
    if (s == "warmup") { *out = NoiseKind::WARMUP; return true; }
    if (s == "annealed") { *out = NoiseKind::ANNEALED; return true; }
    if (s == "sparse") { *out = NoiseKind::SPARSE; return true; }
    return false;
}

} // namespace dense_engine
} // namespace quant
