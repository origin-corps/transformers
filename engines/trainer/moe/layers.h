#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace quant {
namespace moe_engine {

struct ExpertFFNConfig {
    int64_t hidden_size = 512;
    int64_t intermediate_size = 2048;
    int activation = 0;
    bool bias = false;
};

class ExpertLayer {
public:
    ExpertLayer(const ExpertFFNConfig& cfg, int64_t in_dim, int64_t out_dim);
    Tensor forward(const Tensor& x) const;
    int64_t param_count() const;
    void get_parameters(std::vector<Tensor*>& params);
    Tensor& w1() { return w1_; }
    Tensor& w2() { return w2_; }
    Tensor& w3() { return w3_; }
private:
    ExpertFFNConfig cfg_;
    Tensor w1_, w2_, w3_;
    int64_t in_dim_, out_dim_;
};

struct MoELayerConfig {
    int64_t num_experts = 8;
    int64_t top_k = 2;
    int64_t hidden_size = 512;
    int64_t intermediate_size = 2048;
    int64_t num_shared_experts = 0;
    float capacity_factor = 2.0f;
    bool router_softmax = true;
    float router_noise = 0.0f;
    uint64_t seed = 0;
};

class MoELayer {
public:
    explicit MoELayer(const MoELayerConfig& cfg);
    struct Output {
        Tensor hidden;
        Tensor router_logits;
        Tensor probs;
        Tensor indices;
        Tensor weights;
        int64_t dropped = 0;
    };
    Output forward(const Tensor& x, bool training = true);
    float load_balance_loss() const { return lb_loss_; }
    float z_loss() const { return z_loss_; }
    int64_t param_count() const;
    int64_t activated_param_count() const;
    void get_parameters(std::vector<Tensor*>& params);
    float expert_utilization() const;
private:
    MoELayerConfig cfg_;
    Tensor router_;
    std::vector<std::unique_ptr<ExpertLayer>> experts_;
    std::vector<std::unique_ptr<ExpertLayer>> shared_;
    float lb_loss_ = 0.0f;
    float z_loss_ = 0.0f;
    std::vector<int64_t> last_counts_;
};

} // namespace moe_engine
} // namespace quant
