#include "rl_align.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace quant {
namespace dense_engine {

float reward_length_penalty(int64_t gen_len, int64_t target_len) {
    if (target_len <= 0) return 0.0f;
    double diff = (double)std::abs(gen_len - target_len) / (double)target_len;
    return (float)(1.0 / (1.0 + diff));
}

float reward_repetition_penalty(const std::vector<int>& tokens) {
    if (tokens.empty()) return 1.0f;
    std::map<int, int> freq;
    for (int t : tokens) freq[t]++;
    int64_t max_freq = 0;
    for (auto& kv : freq) max_freq = std::max<int64_t>(max_freq, kv.second);
    if (max_freq <= 1) return 1.0f;  // no repetition -> no penalty
    double ratio = (double)max_freq / (double)tokens.size();
    return (float)(1.0 - ratio);
}

static bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

float reward_format_reward(const std::string& out, const std::string& required) {
    if (required.empty()) return 1.0f;
    return contains(out, required) ? 1.0f : 0.0f;
}

float reward_accuracy(const std::string& out, const std::string& expected) {
    if (expected.empty()) return 0.0f;
    return out == expected ? 1.0f : 0.0f;
}

float reward_math_answer(const std::string& out, const std::string& ground_truth) {
    if (ground_truth.empty()) return 0.0f;
    if (contains(out, ground_truth)) return 1.0f;
    char* end = nullptr;
    double a = std::strtod(out.c_str(), &end);
    double b = std::strtod(ground_truth.c_str(), &end);
    if (a == a && b == b && b != 0.0)
        return std::abs(a - b) / std::abs(b) < 1e-6 ? 1.0f : 0.0f;
    return 0.0f;
}

Tensor compute_returns(const Tensor& rewards, float gamma) {
    if (rewards.rank() != 1)
        throw std::runtime_error("[rl] compute_returns needs 1-D");
    int64_t n = rewards.numel();
    const float* r = rewards.data<float>();
    Tensor out = Tensor::zeros({n});
    float* o = out.data<float>();
    double acc = 0.0;
    for (int64_t t = n - 1; t >= 0; t--) {
        acc = (double)r[t] + gamma * acc;
        o[t] = (float)acc;
    }
    return out;
}

Tensor compute_gae(const Tensor& rewards, const Tensor& values,
                   const Tensor& dones, float gamma, float lambda) {
    if (rewards.rank() != 1 || values.rank() != 1 || dones.rank() != 1)
        throw std::runtime_error("[rl] compute_gae needs 1-D tensors");
    int64_t n = rewards.numel();
    const float* r = rewards.data<float>();
    const float* v = values.data<float>();
    const float* d = dones.data<float>();
    Tensor adv = Tensor::zeros({n});
    float* o = adv.data<float>();
    double gae = 0.0;
    for (int64_t t = n - 1; t >= 0; t--) {
        float next_value = (t + 1 < n) ? v[t + 1] : 0.0f;
        float next_done = (t + 1 < n) ? d[t + 1] : 1.0f;
        double delta = (double)r[t] + (double)gamma * next_value * (1.0 - next_done) - (double)v[t];
        gae = delta + (double)gamma * lambda * (1.0 - next_done) * gae;
        o[t] = (float)gae;
    }
    return adv;
}

void RewardAggregator::add_length(float w, int64_t target) {
    weights_.push_back(w); kinds_.push_back(0); ints_.push_back(target); strings_.push_back("");
}
void RewardAggregator::add_repetition(float w) {
    weights_.push_back(w); kinds_.push_back(1); ints_.push_back(0); strings_.push_back("");
}
void RewardAggregator::add_accuracy(float w) {
    weights_.push_back(w); kinds_.push_back(2); ints_.push_back(0); strings_.push_back("");
}
void RewardAggregator::add_format(float w, const std::string& required) {
    weights_.push_back(w); kinds_.push_back(3); ints_.push_back(0); strings_.push_back(required);
}
void RewardAggregator::add_custom(float w) {
    weights_.push_back(w); kinds_.push_back(4); ints_.push_back(0); strings_.push_back("");
}

float RewardAggregator::score(const std::string& output, const std::string& reference,
                              int64_t gen_len) const {
    double total = 0.0;
    for (size_t i = 0; i < weights_.size(); i++) {
        float w = weights_[i];
        int kind = kinds_[i];
        float s = 0.0f;
        switch (kind) {
            case 0: s = reward_length_penalty(gen_len, ints_[i]); break;
            case 1: {
                std::vector<int> toks(output.begin(), output.end());
                s = reward_repetition_penalty(toks);
                break;
            }
            case 2: s = reward_accuracy(output, reference); break;
            case 3: s = reward_format_reward(output, strings_[i]); break;
            default: s = 0.0f; break;
        }
        total += (double)w * (double)s;
    }
    return (float)total;
}

} // namespace dense_engine
} // namespace quant
