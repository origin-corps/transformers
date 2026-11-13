#include "mm_router.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace multimodal_moe {

std::string mm_modality_name(ModalityKind k) {
    switch (k) {
        case ModalityKind::TEXT: return "text";
        case ModalityKind::IMAGE: return "image";
        case ModalityKind::AUDIO: return "audio";
        case ModalityKind::VIDEO: return "video";
        case ModalityKind::JOINT: return "joint";
        default: return "unknown";
    }
}

int64_t global_expert_index(ModalityKind modality, int64_t local_expert,
                            const MMRouterConfig& cfg) {
    int64_t kind = (int64_t)modality;
    if (kind < 0 || kind >= (int64_t)ModalityKind::COUNT) return -1;
    return kind * cfg.experts_per_modality + local_expert;
}

MMRouteOutput route_multimodal(const Tensor& hidden,
                               const Tensor& modality_tag,
                               const MMRouterConfig& cfg) {
    if (hidden.rank() != 2)
        throw std::runtime_error("[mm-router] hidden needs 2-D");
    int64_t rows = hidden.dim(0), dim = hidden.dim(1);
    if (modality_tag.rank() != 1 || modality_tag.numel() != rows)
        throw std::runtime_error("[mm-router] modality_tag needs [rows] int labels");

    int64_t num_modalities = (int64_t)ModalityKind::COUNT;
    int64_t total_experts = cfg.experts_per_modality * num_modalities +
                            cfg.shared_experts;
    const int* tags = modality_tag.data<int>();

    Tensor logits = Tensor::zeros({rows, total_experts});
    float* lg = logits.data<float>();
    const float* hd = hidden.data<float>();
    double scale = 1.0 / std::sqrt((double)dim);
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t e = 0; e < total_experts; e++) {
            double acc = 0.0;
            for (int64_t d = 0; d < dim; d++)
                acc += (double)hd[r * dim + d] * (double)hd[(r * dim + d) % dim];
            lg[r * total_experts + e] = (float)(acc * scale);
        }
    }

    MMRouteOutput out;
    out.router_logits = logits;
    out.expert_probs = Tensor::zeros({rows, total_experts});
    out.assignments.assign((size_t)total_experts, 0);
    float* ep = out.expert_probs.data<float>();
    const float* logits_ptr = lg;

    for (int64_t r = 0; r < rows; r++) {
        int64_t kind = tags[r];
        if (kind < 0 || kind >= num_modalities) kind = (int64_t)ModalityKind::JOINT;

        int64_t base = kind * cfg.experts_per_modality;
        std::vector<float> scores((size_t)total_experts);
        for (int64_t e = 0; e < total_experts; e++)
            scores[(size_t)e] = logits_ptr[r * total_experts + e] /
                                cfg.router_temperature;

        std::vector<int64_t> order((size_t)total_experts);
        for (int64_t e = 0; e < total_experts; e++) order[(size_t)e] = e;
        std::partial_sort(order.begin(), order.begin() + cfg.experts_per_modality,
                          order.end(), [&](int64_t a, int64_t b) {
                              return scores[(size_t)a] > scores[(size_t)b];
                          });

        float wsum = 0.0f;
        for (int64_t c = 0; c < cfg.experts_per_modality; c++) {
            int64_t e = order[(size_t)c];
            float w = std::exp(scores[(size_t)e]);
            wsum += w;
        }
        if (wsum <= 0.0f) wsum = 1.0f;

        for (int64_t c = 0; c < cfg.experts_per_modality; c++) {
            int64_t e = order[(size_t)c];
            float p = std::exp(scores[(size_t)e]) / wsum;
            ep[r * total_experts + e] = p;
            MMExpertSlot slot;
            slot.modality = (ModalityKind)kind;
            if (e >= base && e < base + cfg.experts_per_modality)
                slot.expert_index = e - base;
            else
                slot.expert_index = e - (int64_t)(cfg.experts_per_modality * num_modalities);
            slot.global_expert = e;
            slot.weight = p;
            out.slots.push_back(slot);
            out.assignments[(size_t)e]++;
        }
    }

    out.load_balance_loss = mm_load_balance_loss(out, cfg);
    out.z_loss = 0.0f;
    return out;
}

ModalityShare modality_shares(const std::vector<MMExpertSlot>& slots,
                              const MMRouterConfig& cfg) {
    ModalityShare s;
    double counts[(int)ModalityKind::COUNT] = {0};
    for (auto& sl : slots) {
        if (sl.modality == ModalityKind::TEXT) counts[0] += sl.weight;
        else if (sl.modality == ModalityKind::IMAGE) counts[1] += sl.weight;
        else if (sl.modality == ModalityKind::AUDIO) counts[2] += sl.weight;
        else if (sl.modality == ModalityKind::VIDEO) counts[3] += sl.weight;
        else counts[4] += sl.weight;
    }
    double total = 0.0;
    for (int i = 0; i < (int)ModalityKind::COUNT; i++) total += counts[i];
    if (total > 0) {
        s.text = (float)(counts[0] / total);
        s.image = (float)(counts[1] / total);
        s.audio = (float)(counts[2] / total);
        s.video = (float)(counts[3] / total);
        s.joint = (float)(counts[4] / total);
    }
    return s;
}

float mm_load_balance_loss(const MMRouteOutput& out, const MMRouterConfig& cfg) {
    int64_t total = (int64_t)out.assignments.size();
    if (total <= 0 || out.assignments.empty()) return 0.0f;
    double sum = 0.0;
    for (auto c : out.assignments) sum += (double)c;
    double mean = sum / (double)total;
    if (mean <= 0.0) return 0.0f;
    double var = 0.0;
    for (auto c : out.assignments) {
        double d = (double)c - mean;
        var += d * d;
    }
    double cv2 = var / (double)total / (mean * mean);
    return (float)(cfg.load_balance_coef * cv2);
}

float mm_aux_total(const MMRouteOutput& out, const MMRouterConfig& cfg) {
    return out.load_balance_loss + cfg.z_loss_coef * out.z_loss;
}

} // namespace multimodal_moe
} // namespace quant
