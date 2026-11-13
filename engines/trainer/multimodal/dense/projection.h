#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace multimodal_dense {

struct AdapterConfig {
    int64_t in_dim = 512;
    int64_t hidden_dim = 128;
    int64_t out_dim = 768;
    bool residual = true;
    int activation = 0;
};

class ModalityAdapter {
public:
    explicit ModalityAdapter(const AdapterConfig& cfg);
    Tensor forward(const Tensor& x) const;
    int64_t param_count() const;
    void get_parameters(std::vector<Tensor*>& params);
private:
    AdapterConfig cfg_;
    Tensor w_down_, b_down_, w_up_, b_up_;
};

struct QueryProjectorConfig {
    int64_t num_queries = 32;
    int64_t query_dim = 768;
    int64_t kv_dim = 512;
    int64_t num_heads = 8;
    int cross_layers = 2;
};

class QueryProjector {
public:
    explicit QueryProjector(const QueryProjectorConfig& cfg);
    Tensor forward(const Tensor& kv_features) const;
    int64_t param_count() const;
    const Tensor& queries() const { return queries_; }
private:
    QueryProjectorConfig cfg_;
    Tensor queries_;
    std::vector<Tensor> wq_, wk_, wv_, wo_;
};

Tensor mean_pool_tokens(const Tensor& tokens);
Tensor cls_pool_tokens(const Tensor& tokens);
Tensor token_sample(const Tensor& tokens, int64_t target_len);
Tensor l2_normalize(const Tensor& x);

} // namespace multimodal_dense
} // namespace quant
