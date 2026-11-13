#pragma once
#include "quant/tensor.h"
#include <cstdint>

namespace quant {
namespace dense_engine {

struct DistillConfig {
    float temperature = 4.0f;
    float alpha = 0.5f;
    bool use_hard_labels = true;
    bool symmetrize = false;
};

class DistillationLoss {
public:
    explicit DistillationLoss(const DistillConfig& cfg = DistillConfig{});
    float compute(const Tensor& student_logits, const Tensor& teacher_logits,
                  const Tensor& labels);
    float kd_loss(const Tensor& student, const Tensor& teacher);
    float hard_loss(const Tensor& logits, const Tensor& labels);
    const DistillConfig& cfg() const { return cfg_; }
private:
    DistillConfig cfg_;
};

Tensor softmax_temperature(const Tensor& logits, float temperature);

} // namespace dense_engine
} // namespace quant
