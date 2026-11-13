#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

float label_smoothing_loss(const Tensor& logits, const Tensor& labels,
                           float smoothing);
float rdrop_consistency(const Tensor& logits_a, const Tensor& logits_b,
                        float alpha);
Tensor rdrop_kl(const Tensor& p, const Tensor& q);

float gradient_penalty(const std::vector<Tensor*>& params, float lambda);
float spectral_norm_power(const Tensor& w, int power_iters = 1);
float orthogonality_penalty(const Tensor& w);
float l2_weight_decay(const std::vector<Tensor*>& params, float coef);
float max_param_norm(const std::vector<Tensor*>& params);

struct RegularizerConfig {
    float label_smoothing = 0.0f;
    float rdrop_alpha = 1.0f;
    bool rdrop = false;
    float grad_penalty = 0.0f;
    float l2 = 0.0f;
    float spectral = 0.0f;
    float ortho = 0.0f;
};

float total_regularization(const RegularizerConfig& cfg,
                           const std::vector<Tensor*>& params);

} // namespace dense_engine
} // namespace quant
