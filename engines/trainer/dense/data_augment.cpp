#include "data_augment.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace quant {
namespace dense_engine {

Tensor shuffle_tokens(const Tensor& input, uint64_t seed) {
    if (input.rank() != 2) throw std::runtime_error("[aug] shuffle needs 2-D");
    Tensor out = input.clone();
    int64_t rows = out.dim(0), cols = out.dim(1);
    std::mt19937_64 rng(seed);
    int* d = out.data<int>();
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t i = cols - 1; i > 0; i--) {
            int64_t j = (int64_t)(rng() % (uint64_t)(i + 1));
            std::swap(d[r * cols + i], d[r * cols + j]);
        }
    }
    return out;
}

Tensor augment_input(const Tensor& input, const AugConfig& cfg) {
    if (input.rank() != 2) throw std::runtime_error("[aug] augment needs 2-D");
    int64_t rows = input.dim(0), cols = input.dim(1);
    Tensor out = input.clone();
    std::mt19937_64 rng(cfg.seed ^ 0x4A55CEull);
    std::bernoulli_distribution coin(cfg.prob);
    std::uniform_real_distribution<float> gauss(0.0f, cfg.std);

    for (int64_t r = 0; r < rows; r++) {
        for (int64_t c = 0; c < cols; c++) {
            if (!coin(rng)) continue;
            switch (cfg.kind) {
                case AugKind::MASK:
                    out.data<int>()[r * cols + c] = (int)cfg.mask_token;
                    break;
                case AugKind::REPLACE:
                    out.data<int>()[r * cols + c] = (int)cfg.replace_token;
                    break;
                case AugKind::NOISE:
                    out.data<int>()[r * cols + c] += (int)std::lround(gauss(rng));
                    break;
                case AugKind::MIXUP:
                case AugKind::CUTMIX:
                    break;
                case AugKind::TOKEN_SHUFFLE:
                    break;
            }
        }
    }
    if (cfg.kind == AugKind::TOKEN_SHUFFLE) {
        std::mt19937_64 shuf(cfg.seed ^ 0x5A0Eull);
        int* d = out.data<int>();
        for (int64_t r = 0; r < rows; r++)
            for (int64_t i = cols - 1; i > 0; i--) {
                int64_t j = (int64_t)(shuf() % (uint64_t)(i + 1));
                std::swap(d[r * cols + i], d[r * cols + j]);
            }
    }
    return out;
}

Tensor augment_mixup(const Tensor& a, const Tensor& b, float alpha) {
    if (a.numel() != b.numel())
        throw std::runtime_error("[aug] mixup numel mismatch");
    if (a.rank() != 2 || b.rank() != 2)
        throw std::runtime_error("[aug] mixup needs 2-D");
    std::mt19937_64 rng(0x111DEFull);
    std::gamma_distribution<float> gamma(alpha, 1.0f);
    float lam = (float)gamma(rng);
    Tensor out = Tensor::zeros(a.shape());
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    float* po = out.data<float>();
    int64_t n = a.numel();
    for (int64_t i = 0; i < n; i++)
        po[i] = lam * pa[i] + (1.0f - lam) * pb[i];
    return out;
}

Tensor augment_cutmix(const Tensor& a, const Tensor& b, float alpha) {
    if (a.numel() != b.numel() || a.rank() != 2 || b.rank() != 2)
        throw std::runtime_error("[aug] cutmix shape mismatch");
    std::mt19937_64 rng(0x222DEFull);
    std::gamma_distribution<float> gamma(alpha, 1.0f);
    float lam = (float)gamma(rng);
    int64_t N = a.dim(0), D = a.dim(1);
    int64_t cut_len = (int64_t)(D * (1.0f - lam));
    if (cut_len < 0) cut_len = 0;
    if (cut_len > D) cut_len = D;
    int64_t start = (int64_t)(rng() % (uint64_t)(D - cut_len + 1));
    Tensor out = a.clone();
    const float* pb = b.data<float>();
    float* po = out.data<float>();
    for (int64_t r = 0; r < N; r++)
        for (int64_t c = start; c < start + cut_len; c++)
            po[r * D + c] = pb[r * D + c];
    return out;
}

std::string aug_kind_name(AugKind k) {
    switch (k) {
        case AugKind::MASK: return "mask";
        case AugKind::REPLACE: return "replace";
        case AugKind::NOISE: return "noise";
        case AugKind::MIXUP: return "mixup";
        case AugKind::CUTMIX: return "cutmix";
        case AugKind::TOKEN_SHUFFLE: return "token_shuffle";
    }
    return "unknown";
}

bool aug_kind_parse(const std::string& s, AugKind* out) {
    if (s == "mask") { *out = AugKind::MASK; return true; }
    if (s == "replace") { *out = AugKind::REPLACE; return true; }
    if (s == "noise") { *out = AugKind::NOISE; return true; }
    if (s == "mixup") { *out = AugKind::MIXUP; return true; }
    if (s == "cutmix") { *out = AugKind::CUTMIX; return true; }
    if (s == "token_shuffle") { *out = AugKind::TOKEN_SHUFFLE; return true; }
    return false;
}

} // namespace dense_engine
} // namespace quant
