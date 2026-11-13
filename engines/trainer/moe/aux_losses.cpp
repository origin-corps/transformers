#include "aux_losses.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace quant {
namespace moe_engine {

float load_balance_loss(const Tensor& probs, const Tensor& indices,
                        int64_t experts, float coef) {
    if (probs.rank() != 2)
        throw std::runtime_error("[moe-engine] load_balance_loss needs 2-D probs");
    int64_t rows = probs.dim(0);
    if (probs.dim(1) != experts)
        throw std::runtime_error("[moe-engine] experts mismatch vs probs dim1");
    const float* p = probs.data<float>();
    std::vector<double> importance((size_t)experts, 0.0);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t e = 0; e < experts; e++)
            importance[(size_t)e] += (double)p[r * experts + e];

    double sum = 0.0;
    for (auto v : importance) sum += v;
    double mean = sum / (double)experts;
    if (mean <= 0.0) return 0.0f;
    double var = 0.0;
    for (auto v : importance) {
        double d = v - mean;
        var += d * d;
    }
    double cv2 = var / (double)experts / (mean * mean);

    double f_sum = 0.0;
    std::vector<double> freq((size_t)experts, 0.0);
    if (indices.rank() == 2) {
        int64_t k = indices.dim(1);
        const int* ix = indices.data<int>();
        int64_t total = 0;
        for (int64_t r = 0; r < rows; r++)
            for (int64_t c = 0; c < k; c++) {
                int e = ix[r * k + c];
                if (e >= 0 && e < experts) { freq[(size_t)e]++; total++; }
            }
        for (auto v : freq) f_sum += v;
    }

    double freq_cv = 0.0;
    if (f_sum > 0) {
        double fm = f_sum / (double)experts;
        double fv = 0.0;
        for (auto v : freq) {
            double d = v - fm;
            fv += d * d;
        }
        freq_cv = fm > 0 ? fv / (double)experts / (fm * fm) : 0.0;
    }

    return (float)(coef * (0.5 * cv2 + 0.5 * freq_cv));
}

float router_z_loss(const Tensor& logits) {
    if (logits.rank() != 2)
        throw std::runtime_error("[moe-engine] router_z_loss needs 2-D");
    int64_t rows = logits.dim(0), experts = logits.dim(1);
    const float* lg = logits.data<float>();
    double sum = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        float m = lg[r * experts];
        for (int64_t e = 1; e < experts; e++) m = std::max(m, lg[r * experts + e]);
        double s = 0.0;
        for (int64_t e = 0; e < experts; e++) s += std::exp((double)lg[r * experts + e] - (double)m);
        double lse = (double)m + std::log(s);
        sum += lse * lse;
    }
    return rows > 0 ? (float)(sum / (double)rows) : 0.0f;
}

float expert_importance_cv(const Tensor& probs, int64_t experts) {
    if (probs.rank() != 2)
        throw std::runtime_error("[moe-engine] importance_cv needs 2-D");
    int64_t rows = probs.dim(0);
    const float* p = probs.data<float>();
    std::vector<double> importance((size_t)experts, 0.0);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t e = 0; e < experts; e++)
            importance[(size_t)e] += (double)p[r * experts + e];
    double sum = 0.0;
    for (auto v : importance) sum += v;
    double mean = sum / (double)experts;
    if (mean <= 0.0) return 0.0f;
    double var = 0.0;
    for (auto v : importance) {
        double d = v - mean;
        var += d * d;
    }
    return (float)(std::sqrt(var / (double)experts) / mean);
}

float router_entropy_loss(const Tensor& probs) {
    if (probs.rank() != 2)
        throw std::runtime_error("[moe-engine] entropy_loss needs 2-D");
    int64_t rows = probs.dim(0), experts = probs.dim(1);
    const float* p = probs.data<float>();
    double sum = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t e = 0; e < experts; e++) {
            double v = (double)p[r * experts + e];
            if (v > 1e-12) sum += v * std::log(v);
        }
    }
    return rows > 0 ? (float)(-(sum / (double)rows)) : 0.0f;
}

std::vector<float> expert_frequencies(const Tensor& indices, int64_t experts,
                                      int64_t total_assignments) {
    std::vector<float> freq((size_t)experts, 0.0f);
    if (indices.rank() != 2 || total_assignments <= 0) return freq;
    int64_t rows = indices.dim(0), k = indices.dim(1);
    const int* ix = indices.data<int>();
    std::vector<int64_t> counts((size_t)experts, 0);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < k; c++) {
            int e = ix[r * k + c];
            if (e >= 0 && e < experts) counts[(size_t)e]++;
        }
    for (int64_t e = 0; e < experts; e++)
        freq[(size_t)e] = (float)((double)counts[(size_t)e] / (double)total_assignments);
    return freq;
}

CapacityStats compute_capacity(const Tensor& indices, int64_t experts,
                               int64_t capacity_per_expert) {
    if (indices.rank() != 2)
        throw std::runtime_error("[moe-engine] compute_capacity needs 2-D");
    CapacityStats s;
    s.capacity = capacity_per_expert;
    s.per_expert_used.assign((size_t)experts, 0);
    int64_t rows = indices.dim(0), k = indices.dim(1);
    const int* ix = reinterpret_cast<const int*>(indices.data());
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < k; c++) {
            int e = ix[r * k + c];
            if (e < 0 || e >= experts) continue;
            s.assigned++;
            if (s.per_expert_used[(size_t)e] < capacity_per_expert)
                s.per_expert_used[(size_t)e]++;
            else
                s.overflow++;
        }
    s.overflow_rate = s.assigned > 0 ? (double)s.overflow / (double)s.assigned : 0.0;
    return s;
}

int64_t capacity_from_factor(int64_t tokens, int64_t experts, int64_t top_k,
                             float capacity_factor) {
    if (experts <= 0) return 0;
    double avg = (double)tokens * (double)top_k / (double)experts;
    return (int64_t)std::ceil(avg * (double)capacity_factor);
}

float aux_total_loss(const std::vector<float>& load_balance,
                     const std::vector<float>& z_losses,
                     float lb_coef, float z_coef) {
    double lb = 0.0;
    for (float v : load_balance) lb += (double)v;
    double z = 0.0;
    for (float v : z_losses) z += (double)v;
    return (float)(lb_coef * lb + z_coef * z);
}

} // namespace moe_engine
} // namespace quant
