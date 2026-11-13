#pragma once
#include "quant/model.h"
#include "quant/tensor.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace quant {
namespace dense_engine {

struct MTPConfig {
    int64_t num_heads = 3;
    int64_t num_future_tokens = 3;
    float loss_weight = 0.5f;
    bool share_embeddings = false;
};

class MTPHead {
public:
    explicit MTPHead(const TransformerConfig& cfg, int64_t num_heads,
                     uint64_t seed = 0);
    std::vector<Tensor> forward(const Tensor& hidden) const;
    float loss(const std::vector<Tensor>& logits, const Tensor& labels) const;
    int64_t param_count() const;
    void get_parameters(std::vector<Tensor*>& params);
private:
    TransformerConfig cfg_;
    int64_t num_heads_;
    std::vector<std::unique_ptr<Linear>> heads_;
};
float mtp_total_loss(const std::vector<Tensor>& mtp_logits, const Tensor& labels,
                     float weight);
std::vector<Tensor> shift_labels(const Tensor& labels, int64_t shift);

} // namespace dense_engine
} // namespace quant
