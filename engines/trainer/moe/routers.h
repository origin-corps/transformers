#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace moe_engine {

enum class RouterKind : uint8_t {
    TopK = 0,
    TopP = 1,
    NoisyTopK = 2,
    ExpertChoice = 3,
    Hash = 4,
    SoftmaxAll = 5
};

struct RouteConfig {
    RouterKind kind = RouterKind::TopK;
    int64_t top_k = 2;
    float top_p = 0.9f;
    float jitter_epsilon = 1e-3f;
    float noise_scale = 1.0f;
    float capacity_factor = 2.0f;
    uint64_t hash_seed = 0x9E3779B97F4A7C15ull;
    bool softmax_before_routing = true;
};

struct RouteOutput {
    Tensor weights;
    Tensor indices;
    Tensor probs;
    std::vector<int64_t> assignment_counts;
    int64_t dropped = 0;
};

RouteOutput route_logits(const Tensor& logits, const RouteConfig& cfg);
RouteOutput route_topk_softmax(const Tensor& logits, int64_t top_k);
RouteOutput route_top_p(const Tensor& logits, float top_p);
RouteOutput route_noisy_topk(const Tensor& logits, int64_t top_k,
                             float jitter_epsilon, uint64_t seed);
RouteOutput route_expert_choice(const Tensor& logits, int64_t capacity_per_expert);
RouteOutput route_hash(const std::vector<int64_t>& tokens, int64_t experts,
                       uint64_t seed);
Tensor router_probs(const Tensor& logits, bool softmax = true);
float router_entropy(const Tensor& probs);
std::vector<int64_t> topk_indices(const std::vector<float>& row, int64_t k);
std::string router_kind_name(RouterKind k);
bool router_kind_parse(const std::string& s, RouterKind* out);

} // namespace moe_engine
} // namespace quant
