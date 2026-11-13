#include "lora.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace dense_engine {

namespace {

void init_matrix(Tensor& t, int64_t rows, int64_t cols, uint64_t seed) {
    t = Tensor::zeros({rows, cols});
    float* d = t.data<float>();
    double scale = 1.0 / std::sqrt((double)cols);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x10A1ull;
    for (int64_t i = 0; i < rows * cols; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = (float)(u * 2.0 * scale);
    }
}

Tensor mm(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.dim(1) != b.dim(0))
        throw std::runtime_error("[lora] matmul shape mismatch");
    int64_t M = a.dim(0), K = a.dim(1), N = b.dim(1);
    Tensor out = Tensor::zeros({M, N});
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    float* po = out.data<float>();
    for (int64_t i = 0; i < M; i++)
        for (int64_t k = 0; k < K; k++) {
            float av = pa[i * K + k];
            for (int64_t j = 0; j < N; j++) po[i * N + j] += av * pb[k * N + j];
        }
    return out;
}

} // namespace

Tensor lora_forward(const Tensor& x, const Tensor& W, const Tensor& A,
                    const Tensor& B, float alpha, int64_t rank) {
    if (x.rank() != 2 || W.rank() != 2)
        throw std::runtime_error("[lora] lora_forward needs 2-D");
    if (x.dim(1) != W.dim(0))
        throw std::runtime_error("[lora] lora_forward dim mismatch");
    int64_t N = x.dim(0), in = x.dim(1), out = W.dim(1);
    Tensor y = mm(x, W);
    if (rank > 0 && A.dim(0) == in && A.dim(1) == rank &&
        B.dim(0) == rank && B.dim(1) == out) {
        Tensor h = mm(x, A);
        Tensor delta = mm(h, B);
        float scale = alpha / (float)rank;
        float* yd = y.data<float>();
        const float* dd = delta.data<float>();
        for (int64_t i = 0; i < N * out; i++) yd[i] += scale * dd[i];
    }
    return y;
}

LoRALinear::LoRALinear(const LoRAConfig& cfg, uint64_t seed) : cfg_(cfg) {
    // Weights use the row-major y = x·W convention so forward can do
    // mm(x[N,in], W[in,out]), mm(x, A[in,rank]), mm(h[N,rank], B[rank,out]).
    init_matrix(W_, cfg.in_features, cfg.out_features, seed + 1);
    init_matrix(A_, cfg.in_features, cfg.rank, seed + 2);
    init_matrix(B_, cfg.rank, cfg.out_features, seed + 3);
    merged_ = false;
}

Tensor LoRALinear::forward(const Tensor& x) const {
    return lora_forward(x, W_, A_, B_, cfg_.alpha, cfg_.rank);
}

void LoRALinear::merge_weights() {
    if (merged_) return;
    Tensor delta = mm(A_, B_);
    float scale = cfg_.alpha / (float)cfg_.rank;
    float* wd = W_.data<float>();
    const float* dd = delta.data<float>();
    for (int64_t i = 0; i < W_.numel(); i++) wd[i] += scale * dd[i];
    merged_ = true;
}

void LoRALinear::unmerge_weights() {
    if (!merged_) return;
    Tensor delta = mm(A_, B_);
    float scale = cfg_.alpha / (float)cfg_.rank;
    float* wd = W_.data<float>();
    const float* dd = delta.data<float>();
    for (int64_t i = 0; i < W_.numel(); i++) wd[i] -= scale * dd[i];
    merged_ = false;
}

int64_t LoRALinear::param_count() const {
    return W_.numel() + A_.numel() + B_.numel();
}

void LoRALinear::get_parameters(std::vector<Tensor*>& params) {
    params.push_back(&W_);
    params.push_back(&A_);
    params.push_back(&B_);
}

} // namespace dense_engine
} // namespace quant
