#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

enum class AugKind : uint8_t {
    MASK = 0,
    REPLACE = 1,
    NOISE = 2,
    MIXUP = 3,
    CUTMIX = 4,
    TOKEN_SHUFFLE = 5
};

struct AugConfig {
    AugKind kind = AugKind::MASK;
    float prob = 0.1f;
    float std = 0.01f;
    int64_t mask_token = 0;
    int64_t replace_token = 0;
    float mixup_alpha = 0.4f;
    uint64_t seed = 0;
};

Tensor augment_input(const Tensor& input, const AugConfig& cfg);
Tensor augment_mixup(const Tensor& a, const Tensor& b, float alpha);
Tensor augment_cutmix(const Tensor& a, const Tensor& b, float alpha);
Tensor shuffle_tokens(const Tensor& input, uint64_t seed);

std::string aug_kind_name(AugKind k);
bool aug_kind_parse(const std::string& s, AugKind* out);

} // namespace dense_engine
} // namespace quant
