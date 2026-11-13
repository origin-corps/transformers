#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

enum class NoiseKind : uint8_t {
    GAUSSIAN = 0,
    UNIFORM = 1,
    CYCLICAL = 2,
    WARMUP = 3,
    ANNEALED = 4,
    SPARSE = 5
};

struct NoiseConfig {
    NoiseKind kind = NoiseKind::GAUSSIAN;
    float std = 0.01f;
    float eta = 0.0f;
    float gamma = 0.55f;
    int warmup_steps = 1000;
    int cycle_length = 1000;
    float sparsity = 0.9f;
    uint64_t seed = 0;
};

class GradientNoise {
public:
    explicit GradientNoise(const NoiseConfig& cfg = NoiseConfig{});
    void inject(std::vector<Tensor*>& params, int step);
    void inject_sparse(std::vector<Tensor*>& params, int step);
    void inject_cyclical(std::vector<Tensor*>& params, int step);
    float current_scale(int step) const;
    NoiseKind kind() const { return cfg_.kind; }
private:
    NoiseConfig cfg_;
};

float noise_scale_at(int step, const NoiseConfig& cfg);
std::string noise_kind_name(NoiseKind k);
bool noise_kind_parse(const std::string& s, NoiseKind* out);

} // namespace dense_engine
} // namespace quant
