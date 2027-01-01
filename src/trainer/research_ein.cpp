// EXPERIMENTAL — see include/quant/research_eain.h.

#include "quant/research_eain.h"
#include "quant/types.h"

#include <cmath>
#include <algorithm>

namespace quant::research {

EainUnits::EainUnits(const EainConfig& cfg) : cfg_(cfg) {
    if (cfg.n_units <= 0 || cfg.n_inputs <= 0)
        throw Error("EainUnits: n_units/n_inputs must be > 0");
    if (!(cfg.decay > 0.0f && cfg.decay < 1.0f))
        throw Error("EainUnits: decay must be in (0,1)");
    if (!(cfg.threshold >= 0.0f))
        throw Error("EainUnits: threshold must be >= 0");
    if (!std::isfinite(cfg.lr) || cfg.lr < 0.0f)
        throw Error("EainUnits: lr must be finite and >= 0");
    size_t nw = (size_t)cfg.n_units * (size_t)cfg.n_inputs;
    W_.assign(nw, 0.0f);
    // Deterministic small init (no RNG state): distinct rows so units are
    // distinguishable; magnitude 0.25 scaled by (row+1) pattern.
    for (int u = 0; u < cfg.n_units; ++u) {
        for (int j = 0; j < cfg.n_inputs; ++j) {
            float v = 0.25f * (float)(((u * 7 + j * 3) % 5) - 2) / 2.0f;
            W_[(size_t)u * cfg.n_inputs + j] = v;
        }
    }
    bias_.assign((size_t)cfg.n_units, 0.0f);
    threshold_.assign((size_t)cfg.n_units, cfg.threshold);
    decay_.assign((size_t)cfg.n_units, cfg.decay);
    importance_.assign((size_t)cfg.n_units, 0.0f);
    readout_.assign((size_t)cfg.n_units, cfg.readout_init);
}

float EainUnits::step(const float* x, float reward, float* out_activations) {
    if (x == nullptr) throw Error("EainUnits::step: null input");
    if (!std::isfinite(reward)) throw Error("EainUnits::step: non-finite reward");
    const int U = cfg_.n_units, J = cfg_.n_inputs;
    std::vector<float> act((size_t)U, 0.0f);
    float prediction = 0.0f;
    int active = 0;
    for (int u = 0; u < U; ++u) {
        float drive = bias_[(size_t)u];
        const float* row = &W_[(size_t)u * J];
        for (int j = 0; j < J; ++j) drive += row[j] * x[j];
        float thr = threshold_[(size_t)u];
        float a = 0.0f;
        if (std::fabs(drive) >= thr) {
            float centered = drive - (drive >= 0.0f ? thr : -thr);
            a = std::tanh(centered);
            ++active;
        }
        act[(size_t)u] = a;
        prediction += a * readout_[(size_t)u];
    }
    float rpe = reward - prediction;
    last_rpe_ = rpe;
    last_active_ = active;
    // Local plasticity + importance decay. Importance updates first so the
    // divisor reflects current use; inactive units only decay.
    for (int u = 0; u < U; ++u) {
        float& imp = importance_[(size_t)u];
        imp = imp * decay_[(size_t)u] + std::fabs(act[(size_t)u]);
        if (act[(size_t)u] != 0.0f && rpe != 0.0f) {
            float gate = 1.0f / (1.0f + imp);
            float* row = &W_[(size_t)u * J];
            for (int j = 0; j < J; ++j)
                row[j] += cfg_.lr * rpe * act[(size_t)u] * x[j] * gate;
            readout_[(size_t)u] += cfg_.lr * rpe * act[(size_t)u] * gate;
        }
    }
    if (out_activations != nullptr)
        for (int u = 0; u < U; ++u) out_activations[u] = act[(size_t)u];
    return prediction;
}

float EainUnits::weight(int unit, int input) const {
    if (unit < 0 || unit >= cfg_.n_units || input < 0 || input >= cfg_.n_inputs)
        throw Error("EainUnits::weight: index out of range");
    return W_[(size_t)unit * cfg_.n_inputs + (size_t)input];
}
float EainUnits::importance(int unit) const {
    if (unit < 0 || unit >= cfg_.n_units) throw Error("EainUnits::importance: out of range");
    return importance_[(size_t)unit];
}
float EainUnits::threshold(int unit) const {
    if (unit < 0 || unit >= cfg_.n_units) throw Error("EainUnits::threshold: out of range");
    return threshold_[(size_t)unit];
}
float EainUnits::readout(int unit) const {
    if (unit < 0 || unit >= cfg_.n_units) throw Error("EainUnits::readout: out of range");
    return readout_[(size_t)unit];
}

} // namespace quant::research
