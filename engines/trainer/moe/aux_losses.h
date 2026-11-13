#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace moe_engine {

float load_balance_loss(const Tensor& probs, const Tensor& indices,
                        int64_t experts, float coef = 0.01f);
float router_z_loss(const Tensor& logits);
float expert_importance_cv(const Tensor& probs, int64_t experts);
float router_entropy_loss(const Tensor& probs);
std::vector<float> expert_frequencies(const Tensor& indices, int64_t experts,
                                      int64_t total_assignments);

struct CapacityStats {
    int64_t capacity = 0;
    int64_t assigned = 0;
    int64_t overflow = 0;
    double overflow_rate = 0.0;
    std::vector<int64_t> per_expert_used;
};

CapacityStats compute_capacity(const Tensor& indices, int64_t experts,
                               int64_t capacity_per_expert);
int64_t capacity_from_factor(int64_t tokens, int64_t experts, int64_t top_k,
                             float capacity_factor);

float aux_total_loss(const std::vector<float>& load_balance,
                     const std::vector<float>& z_losses,
                     float lb_coef, float z_coef);

} // namespace moe_engine
} // namespace quant
