#pragma once
#include "quant/optimizer.h"
#include "quant/model.h"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {
namespace dense_engine {

struct OptimizerConfig {
    std::string name = "adamw";
    float lr = 3e-4f;
    float weight_decay = 1e-2f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float momentum = 0.9f;
    float clip_threshold = 1.0f;
    float decay_rate = 0.8f;
    float max_trust_ratio = 10.0f;
    int lookahead_k = 6;
    float lookahead_alpha = 0.5f;
    std::string schedule = "constant";
    int warmup_steps = 0;
    int total_steps = 0;
};

std::unique_ptr<Optimizer> make_optimizer(const OptimizerConfig& cfg);
Optimizer* attach_optimizer(Optimizer* opt, Model* model);
float set_learning_rate(Optimizer* opt, int step, float base_lr,
                        const std::string& schedule, int warmup_steps,
                        int total_steps);
float global_lr(Optimizer* opt);
void set_global_lr(Optimizer* opt, float lr);

struct OptGroup {
    std::vector<Tensor*> params;
    float lr;
    float weight_decay;
};

class MultiOptimizer {
public:
    void add_group(const std::string& name, std::vector<Tensor*> params,
                   float lr, float weight_decay);
    void step();
    void zero_grad();
    void set_lr(const std::string& name, float lr);
    float get_lr(const std::string& name) const;
    int total_params() const;
private:
    std::unordered_map<std::string, std::unique_ptr<Optimizer>> opts_;
    std::unordered_map<std::string, OptGroup> groups_;
};

} // namespace dense_engine
} // namespace quant
