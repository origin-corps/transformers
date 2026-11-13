#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace multimodal_dense {

struct GatedFusionConfig {
    int64_t dim_a = 512;
    int64_t dim_b = 768;
    int64_t out_dim = 768;
    bool use_sigmoid_gate = true;
};

class GatedFusionBlock {
public:
    explicit GatedFusionBlock(const GatedFusionConfig& cfg);
    Tensor forward(const Tensor& a, const Tensor& b) const;
    int64_t param_count() const;
private:
    GatedFusionConfig cfg_;
    Tensor w_gate_, w_proj_;
};

struct CrossFusionConfig {
    int64_t query_dim = 768;
    int64_t context_dim = 512;
    int64_t num_heads = 8;
    bool return_context = false;
};

class CrossAttentionBlock {
public:
    explicit CrossAttentionBlock(const CrossFusionConfig& cfg);
    Tensor forward(const Tensor& query, const Tensor& context) const;
    int64_t param_count() const;
private:
    CrossFusionConfig cfg_;
    Tensor wq_, wk_, wv_, wo_;
};

struct CoAttentionStats {
    float max_attn = 0.0f;
    float min_attn = 0.0f;
    float mean_attn = 0.0f;
    double entropy = 0.0;
};

CoAttentionStats attention_stats(const Tensor& attn_probs);
Tensor average_pool2d(const Tensor& x, int64_t stride);

} // namespace multimodal_dense
} // namespace quant
