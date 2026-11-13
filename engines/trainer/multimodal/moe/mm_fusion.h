#pragma once
#include "quant/tensor.h"
#include "quant/moe_model.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace multimodal_moe {

struct MMFusionConfig {
    int64_t num_modalities = 5;
    int64_t hidden_dim = 768;
    int64_t num_experts = 4;
    int64_t top_k = 2;
    float gate_temperature = 1.0f;
    bool concat_first = false;
};

class ModalityFusion {
public:
    explicit ModalityFusion(const MMFusionConfig& cfg);
    struct Output {
        Tensor hidden;
        Tensor gate;
        std::vector<float> modality_weights;
    };
    Output forward(const std::vector<Tensor>& modality_feats,
                   const std::vector<int>& modality_ids) const;
    int64_t param_count() const;
    const MMFusionConfig& cfg() const { return cfg_; }
private:
    MMFusionConfig cfg_;
    std::vector<Tensor> proj_;
    Tensor gate_;
};

Tensor pad_to_length(const Tensor& x, int64_t target_len);
Tensor stack_padded(const std::vector<Tensor>& seqs, int64_t dim = 0);

} // namespace multimodal_moe
} // namespace quant
