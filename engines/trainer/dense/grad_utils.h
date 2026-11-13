#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

struct AGCConfig {
    float clip_factor = 0.01f;
    float eps = 1e-3f;
    bool unitwise = false;
};

float adaptive_grad_clip(std::vector<Tensor*>& params, const AGCConfig& cfg);

struct ZClipConfig {
    float z_thresh = 2.5f;
    float alpha = 0.97f;
    float eps = 1e-6f;
};

class ZClip {
public:
    explicit ZClip(const ZClipConfig& cfg = ZClipConfig{});
    void update(std::vector<Tensor*>& params);
    float threshold() const { return threshold_; }
    float mean_norm() const { return mean_; }
    float std_norm() const { return std_; }
private:
    ZClipConfig cfg_;
    float mean_ = 0.0f;
    float std_ = 0.0f;
    float threshold_ = 1e30f;
    int64_t steps_ = 0;
};

void gradient_centralization(std::vector<Tensor*>& params);
void gradient_normalization(std::vector<Tensor*>& params, float norm_type = 2.0f);
float clip_grad_norm(std::vector<Tensor*>& params, float max_norm);
float total_grad_norm(const std::vector<Tensor*>& params);
float total_param_norm(const std::vector<Tensor*>& params);

struct SAMConfig {
    float rho = 0.05f;
    bool adaptive = false;
};

class SAM {
public:
    explicit SAM(const SAMConfig& cfg = SAMConfig{});
    void first_step(std::vector<Tensor*>& params);
    void second_step(std::vector<Tensor*>& params);
private:
    SAMConfig cfg_;
    std::vector<Tensor> backup_;
};

} // namespace dense_engine
} // namespace quant
