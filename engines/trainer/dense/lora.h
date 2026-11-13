#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

struct LoRAConfig {
    int64_t in_features = 512;
    int64_t out_features = 512;
    int64_t rank = 8;
    float alpha = 16.0f;
    float dropout = 0.0f;
};

class LoRALinear {
public:
    LoRALinear(const LoRAConfig& cfg, uint64_t seed);
    Tensor forward(const Tensor& x) const;
    void merge_weights();
    void unmerge_weights();
    bool merged() const { return merged_; }
    int64_t param_count() const;
    void get_parameters(std::vector<Tensor*>& params);
    Tensor& weight() { return W_; }
    Tensor& A() { return A_; }
    Tensor& B() { return B_; }
private:
    LoRAConfig cfg_;
    Tensor W_, A_, B_;
    bool merged_ = false;
};

Tensor lora_forward(const Tensor& x, const Tensor& W, const Tensor& A,
                    const Tensor& B, float alpha, int64_t rank);

} // namespace dense_engine
} // namespace quant
