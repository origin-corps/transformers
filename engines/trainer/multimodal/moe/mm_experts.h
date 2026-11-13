#pragma once
#include "quant/tensor.h"
#include "quant/moe_model.h"
#include "mm_router.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace quant {
namespace multimodal_moe {

struct ModalityExpertConfig {
    ModalityKind modality = ModalityKind::TEXT;
    int64_t input_dim = 512;
    int64_t hidden_dim = 1024;
    int64_t output_dim = 768;
    int activation = 0;
};

class ModalityExpert {
public:
    ModalityExpert(const ModalityExpertConfig& cfg, uint64_t seed);
    Tensor forward(const Tensor& x) const;
    int64_t param_count() const;
    const ModalityExpertConfig& cfg() const { return cfg_; }
    ModalityKind modality() const { return cfg_.modality; }
private:
    ModalityExpertConfig cfg_;
    Tensor w1_, w2_, w3_, g1_, g2_, b1_, b2_;
};

struct ExpertPoolConfig {
    int64_t experts_per_modality = 4;
    int64_t shared_experts = 1;
    int64_t input_dim = 512;
    int64_t hidden_dim = 1024;
    int64_t output_dim = 768;
    uint64_t seed = 0;
};

class ExpertHandoff {
public:
    explicit ExpertHandoff(const ExpertPoolConfig& cfg);
    struct ForwardOut {
        Tensor hidden;
        std::vector<float> weights;
    };
    ForwardOut forward(const Tensor& x, ModalityKind modality) const;
    int64_t param_count() const;
    void get_parameters(std::vector<Tensor*>& params);
    int64_t num_experts() const;
    const std::vector<std::unique_ptr<ModalityExpert>>& experts() const {
        return experts_;
    }
    const std::vector<std::unique_ptr<ModalityExpert>>& shared() const {
        return shared_;
    }
private:
    ExpertPoolConfig cfg_;
    std::vector<std::unique_ptr<ModalityExpert>> experts_;
    std::vector<std::unique_ptr<ModalityExpert>> shared_;
    Tensor embed_;
};

Tensor modality_embedding(ModalityKind k, int64_t dim);

} // namespace multimodal_moe
} // namespace quant
