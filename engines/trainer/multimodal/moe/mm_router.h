#pragma once
#include "quant/tensor.h"
#include "quant/moe_model.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace multimodal_moe {

enum class ModalityKind : uint8_t {
    TEXT = 0, IMAGE = 1, AUDIO = 2, VIDEO = 3, JOINT = 4, COUNT = 5
};

std::string mm_modality_name(ModalityKind k);

struct MMRouterConfig {
    int64_t experts_per_modality = 4;
    int64_t shared_experts = 1;
    float router_temperature = 1.0f;
    float load_balance_coef = 0.01f;
    float z_loss_coef = 0.001f;
    bool softmax_router = true;
    uint64_t seed = 0;
};

struct MMExpertSlot {
    ModalityKind modality;
    int64_t expert_index;
    int64_t global_expert;
    float weight;
};

struct MMRouteOutput {
    std::vector<MMExpertSlot> slots;
    Tensor router_logits;
    Tensor expert_probs;
    float load_balance_loss = 0.0f;
    float z_loss = 0.0f;
    std::vector<int64_t> assignments;
};

MMRouteOutput route_multimodal(const Tensor& hidden,
                               const Tensor& modality_tag,
                               const MMRouterConfig& cfg);
int64_t global_expert_index(ModalityKind modality, int64_t local_expert,
                            const MMRouterConfig& cfg);

struct ModalityShare {
    float text = 0.0f;
    float image = 0.0f;
    float audio = 0.0f;
    float video = 0.0f;
    float joint = 0.0f;
};

ModalityShare modality_shares(const std::vector<MMExpertSlot>& slots,
                              const MMRouterConfig& cfg);

float mm_load_balance_loss(const MMRouteOutput& out, const MMRouterConfig& cfg);
float mm_aux_total(const MMRouteOutput& out, const MMRouterConfig& cfg);

} // namespace multimodal_moe
} // namespace quant
