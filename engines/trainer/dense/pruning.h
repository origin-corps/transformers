#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace dense_engine {

enum class PruneKind : uint8_t {
    MAGNITUDE = 0,
    RANDOM = 1,
    STRUCTURED = 2,
    GRADIENT = 3
};

struct PruneConfig {
    PruneKind kind = PruneKind::MAGNITUDE;
    float amount = 0.5f;
    int64_t structured_dim = 0;
    bool global = false;
    uint64_t seed = 0;
};

Tensor prune_mask_magnitude(const Tensor& w, float amount);
Tensor prune_mask_random(const Tensor& w, float amount, uint64_t seed);
Tensor prune_mask_structured(const Tensor& w, float amount, int64_t dim);
void apply_mask_(Tensor& w, const Tensor& mask);
void magnitude_prune_(Tensor& w, float amount);
void structured_prune_(Tensor& w, float amount, int64_t dim);
void random_prune_(Tensor& w, float amount, uint64_t seed);
float sparsity(const Tensor& w);
float target_sparsity(const Tensor& w, float threshold);
int64_t nonzero_count(const Tensor& w);
void prune_global_magnitude_(std::vector<Tensor*>& weights, float amount);

struct SparsitySchedule {
    float initial = 0.0f;
    float final = 0.9f;
    int start_step = 0;
    int end_step = 1000;
    int frequency = 100;
    int power = 3;
    float sparsity_at(int step) const;
};

std::string prune_kind_name(PruneKind k);
bool prune_kind_parse(const std::string& s, PruneKind* out);

} // namespace dense_engine
} // namespace quant
