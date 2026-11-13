#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <string>

namespace quant {
namespace dense_engine {

struct PrecisionConfig {
    bool enabled = false;
    float init_loss_scale = 128.0f;
    float growth_factor = 2.0f;
    float backoff_factor = 0.5f;
    int growth_interval = 2000;
    float min_loss_scale = 1.0f;
    float max_loss_scale = 65536.0f;
    bool use_fp16 = true;
    bool use_bf16 = false;
};

class MixedPrecision {
public:
    MixedPrecision(const PrecisionConfig& cfg = PrecisionConfig{});
    void init();
    float loss_scale() const { return loss_scale_; }
    void set_loss_scale(float s) { loss_scale_ = s; }
    void update_scale(bool overflow, int step);
    Tensor scale_loss(const Tensor& loss) const;
    Tensor unscale_gradients(const std::vector<Tensor*>& params) const;
    bool has_overflow(const std::vector<Tensor*>& params) const;
    void zero_grad(std::vector<Tensor*>& params);
private:
    PrecisionConfig cfg_;
    float loss_scale_ = 1.0f;
    int growth_tracker_ = 0;
    int last_overflow_step_ = -1;
};

float to_fp16(float v);
float from_fp16(uint16_t bits);
uint16_t encode_fp16(float v);
float to_bf16(float v);
float from_bf16(uint16_t bits);

} // namespace dense_engine
} // namespace quant
