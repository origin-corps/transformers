#pragma once
#include "quant/trainer.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace dense_engine {

float reward_length_penalty(int64_t gen_len, int64_t target_len);
float reward_repetition_penalty(const std::vector<int>& tokens);
float reward_format_reward(const std::string& out, const std::string& required);
float reward_accuracy(const std::string& out, const std::string& expected);
float reward_math_answer(const std::string& out, const std::string& ground_truth);

Tensor compute_gae(const Tensor& rewards, const Tensor& values,
                   const Tensor& dones, float gamma, float lambda);
Tensor compute_returns(const Tensor& rewards, float gamma);

struct RLHFConfig {
    float gamma = 0.99f;
    float gae_lambda = 0.95f;
    float clip_epsilon = 0.2f;
    float value_coef = 0.5f;
    float entropy_coef = 0.01f;
    float kl_coef = 0.02f;
    int group_size = 8;
    float beta = 0.1f;
};

struct RLHFStats {
    float policy_loss = 0.0f;
    float value_loss = 0.0f;
    float entropy = 0.0f;
    float kl = 0.0f;
    float reward = 0.0f;
    float advantage = 0.0f;
};

class RewardAggregator {
public:
    void add_length(float w, int64_t target = 64);
    void add_repetition(float w);
    void add_accuracy(float w);
    void add_format(float w, const std::string& required = "");
    void add_custom(float w);
    float score(const std::string& output, const std::string& reference,
                int64_t gen_len) const;
private:
    std::vector<float> weights_;
    std::vector<int> kinds_;
    std::vector<int64_t> ints_;
    std::vector<std::string> strings_;
};

} // namespace dense_engine
} // namespace quant
