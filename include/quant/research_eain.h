#pragma once
// ============================================================================
// EXPERIMENTAL — EAIN implementable subset (TODO-TREE T7.1, FLAGSHIP F-01..F-04).
//
// EAIN (Enhanced Artificial Intelligence Neurons) is OPEN-DESIGN in the plan
// tree. This module implements exactly the three pieces T7.1 names —
// per-unit importance/decay, thresholded activation, local plasticity from
// reward prediction error — as a standalone unit model with loud contracts.
// It deliberately does NOT claim the rest of EAIN (soma integration detail,
// offline consolidation F-05, neuromodulator semantics F-06, stack choice
// F-07): those stay open design questions and are not stubbed here.
//
// Mechanism (each unit i, per step t):
//   drive_i     = sum_j W[i][j] * x_j + bias_i              (soma input)
//   active_i    = |drive_i| >= threshold_i                 (thresholded)
//   out_i       = active_i ? tanh(drive_i - sign*thr) : 0  (dead zone)
//   importance  = importance*decay_i + |out_i|             (per-unit decay)
//   prediction  = sum_i out_i * readout_i                  (scalar)
//   rpe         = reward - prediction                      (reward pred. err.)
//   W[i][j]    += lr * rpe * out_i * x_j / (1 + importance_i)   (local rule)
//
// The importance divisor is the anti-forgetting term: heavily used units
// move slower. The test proves (a) threshold dead-zone, (b) importance
// growth + decay, (c) RPE sign correctness (positive surprise strengthens
// the active path, negative weakens it), (d) importance-gated plasticity
// (same RPE moves a high-importance unit less than a fresh one), and
// (e) end-to-end reward-prediction learning on a toy associative task.
//
// EXPERIMENTAL: research module. Not wired into DenseModel; wiring requires
// the F-07 stack ruling + F-12 train-through-abstraction decision.
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <vector>

namespace quant::research {

struct EainConfig {
    int n_units = 8;
    int n_inputs = 4;
    float threshold = 0.5f;      // per-unit threshold (uniform init)
    float decay = 0.95f;         // per-unit importance decay in (0,1)
    float lr = 0.05f;            // local plasticity rate
    float readout_init = 0.0f;   // readout weights start at 0 (honest zero)
};

class EainUnits {
public:
    explicit EainUnits(const EainConfig& cfg);

    // One step: compute activations for input x (size n_inputs), learn from
    // scalar reward, return the (pre-update) reward prediction.
    // Throws quant::Error on wrong input size. `out` (size n_units) receives
    // the unit activations when non-null.
    float step(const float* x, float reward, float* out_activations = nullptr);

    // Read accessors for tests/telemetry.
    float weight(int unit, int input) const;
    float importance(int unit) const;
    float threshold(int unit) const;
    float readout(int unit) const;
    float last_rpe() const { return last_rpe_; }
    int active_count() const { return last_active_; }
    const EainConfig& config() const { return cfg_; }

private:
    EainConfig cfg_;
    std::vector<float> W_;          // [n_units * n_inputs]
    std::vector<float> bias_;       // [n_units]
    std::vector<float> threshold_;  // [n_units]
    std::vector<float> decay_;      // [n_units]
    std::vector<float> importance_; // [n_units]
    std::vector<float> readout_;    // [n_units]
    float last_rpe_ = 0.0f;
    int last_active_ = 0;
};

} // namespace quant::research
