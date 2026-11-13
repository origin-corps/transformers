#pragma once
#include "quant/model.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace dense_engine {

int64_t flops_gemm(int64_t m, int64_t n, int64_t k);
int64_t flops_attention(int64_t batch, int64_t heads, int64_t seq, int64_t head_dim,
                        bool causal = true);
int64_t flops_mlp(int64_t tokens, int64_t d_model, int64_t d_ff);
int64_t flops_transformer_layer(const TransformerConfig& cfg, int64_t batch,
                                int64_t seq);
int64_t flops_transformer(const TransformerConfig& cfg, int64_t batch, int64_t seq);

struct LayerInfo {
    std::string name;
    int64_t params = 0;
    int64_t flops = 0;
    int64_t shape[3] = {0, 0, 0};
};

struct ModelSummary {
    std::vector<LayerInfo> layers;
    int64_t total_params = 0;
    int64_t trainable_params = 0;
    int64_t total_flops = 0;
    double param_memory_mb = 0.0;
    double activation_memory_mb = 0.0;
};

ModelSummary summarize_model(Model* model, int64_t batch = 1, int64_t seq = 512);
ModelSummary summarize_params(const std::vector<Tensor*>& params,
                              int64_t total_flops = 0);
std::string format_summary(const ModelSummary& s);

} // namespace dense_engine
} // namespace quant
