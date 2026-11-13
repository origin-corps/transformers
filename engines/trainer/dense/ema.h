#pragma once
#include "quant/tensor.h"
#include "quant/trainer.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

struct EMAConfig {
    float decay = 0.999f;
    float warmup_decay = 0.0f;
    int warmup_steps = 0;
    int update_interval = 1;
    bool evaluate_ema = true;
    bool swap_on_eval = true;
};

class EMAManager {
public:
    explicit EMAManager(const EMAConfig& cfg = EMAConfig{});
    void init(const std::vector<Tensor*>& params);
    void update(int step);
    void swap_in();
    void swap_out();
    void restore();
    void reset();
    float effective_decay(int step) const;
    bool active() const { return active_; }
    const std::vector<Tensor>& shadow() const { return shadow_; }
private:
    EMAConfig cfg_;
    std::vector<Tensor*> params_;
    std::vector<Tensor> shadow_;
    std::vector<Tensor> backup_;
    bool active_ = false;
    bool swapped_ = false;
};

struct GradAccumConfig {
    int steps = 4;
    bool sync_each_step = false;
    float clip_norm = 1.0f;
};

class GradientAccumulator {
public:
    explicit GradientAccumulator(const GradAccumConfig& cfg = GradAccumConfig{});
    void begin_step();
    void accumulate(const std::vector<Tensor*>& params);
    bool ready() const;
    void apply(std::vector<Tensor*>& params);
    void reset();
    int count() const { return count_; }
    int target() const { return cfg_.steps; }
private:
    GradAccumConfig cfg_;
    int count_ = 0;
    bool active_ = false;
};

struct QATConfig {
    int bits = 8;
    bool symmetric = true;
    bool use_lsq = false;
    float init_scale = 0.1f;
    int per_channel_axis = 0;
};

class FakeQuantizer {
public:
    explicit FakeQuantizer(const QATConfig& cfg = QATConfig{});
    Tensor quantize(const Tensor& x) const;
    Tensor quantize_per_channel(const Tensor& x, int axis) const;
    Tensor dequantize(const Tensor& q, float scale, float zero) const;
    float compute_scale(const Tensor& x) const;
    float compute_zero(const Tensor& x, float scale) const;
    int qmin() const;
    int qmax() const;
    const QATConfig& cfg() const { return cfg_; }
private:
    QATConfig cfg_;
};

Tensor ste_round(const Tensor& x);
Tensor clamp_tensor(const Tensor& x, float lo, float hi);
float tensor_max(const Tensor& x);
float tensor_min(const Tensor& x);
float tensor_mean(const Tensor& x);
float tensor_std(const Tensor& x);

} // namespace dense_engine
} // namespace quant
