// test_attention_grads.cpp — numerical regression for the causal-skip
// optimization in ScaledDotProductAttentionFunction: forward skips masked
// probability x value accumulation, backward skips masked d_aw / d_score /
// dQ / dK / dV work. No earlier test exercised attention gradients at all.
//
// Strategy: analytic dQ/dK/dV from AutogradEngine::attention_op vs
// central-difference numerical gradients of sum(out) (backward seeds ones),
// with q/k/v registered as parameters (the pattern test_autograd uses).
// Engine hygiene learned here: accum in backward() is keyed by data()
// pointer, so an in-place buffer probe across forward passes aliases
// entries; engine.reset() before every numeric evaluation keeps each
// graph independent.
//
// Covers: causal S==S_full MHA; rectangular S!=S_full (full key range);
// grouped-query H>KV_H (KV grads accumulate across heads); L=1 edges;
// and L=513 (odd length past the 512 boundary).
#undef NDEBUG
#include "quant/autograd.h"
#include "quant/tensor.h"
#include "quant/test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace quant;

namespace {

void fill_det(Tensor & t, uint32_t seed) {
    float * d = t.data<float>();
    uint32_t x = seed | 1u;
    for (int64_t i = 0; i < t.numel(); ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        d[i] = ((float) (x % 2000) / 1000.0f - 1.0f) * 0.4f;  // deterministic, [-0.4, 0.4)
    }
}

// sum(out) of attention with the chosen input replaced by `probe`
// (var: 0=q, 1=k, 2=v). Autograd off: pure forward.
float attn_sum_with(const Tensor & q,
                    const Tensor & k,
                    const Tensor & v,
                    int64_t H,
                    int64_t KVH,
                    int64_t D,
                    const Tensor * probe,
                    int var) {
    Tensor qq = (var == 0) ? *probe : q;
    Tensor kk = (var == 1) ? *probe : k;
    Tensor vv = (var == 2) ? *probe : v;
    AutogradEngine::set_enabled(false);
    AutogradEngine::instance().reset();
    Tensor out = AutogradEngine::attention_op(qq, kk, vv, H, KVH, D);
    const float * od = out.data<float>();
    double s = 0.0;
    for (int64_t i = 0; i < out.numel(); ++i)
        s += od[i];
    AutogradEngine::set_enabled(true);
    return (float) s;
}

// Max relative error for one input (0=q, 1=k, 2=v).
float check_one(Tensor & q, Tensor & k, Tensor & v, int64_t H, int64_t KVH, int64_t D, int var) {
    auto & engine = AutogradEngine::instance();
    q.zero_grad();
    k.zero_grad();
    v.zero_grad();
    engine.reset();
    engine.register_parameter(&q);
    engine.register_parameter(&k);
    engine.register_parameter(&v);
    AutogradEngine::set_enabled(true);
    Tensor out = AutogradEngine::attention_op(q, k, v, H, KVH, D);
    engine.backward(out);
    engine.clear();

    Tensor & orig = (var == 0) ? q : (var == 1 ? k : v);
    if (!orig.has_grad() || orig.grad().numel() != orig.numel()) {
        std::printf("    [fail] input %d has no usable grad\n", var);
        return 1.0f;
    }
    const float * gd = orig.grad().data<float>();
    Tensor probe(orig.shape(), DType::F32);
    std::memcpy(probe.data<float>(), orig.data<float>(), (size_t) orig.numel() * sizeof(float));

    const float eps = 2e-3f;
    float max_rel = 0.0f;
    for (int64_t i = 0; i < probe.numel(); ++i) {
        float base_v = probe.data<float>()[i];
        probe.data<float>()[i] = base_v + eps;
        float lp = attn_sum_with(q, k, v, H, KVH, D, &probe, var);
        probe.data<float>()[i] = base_v - eps;
        float lm = attn_sum_with(q, k, v, H, KVH, D, &probe, var);
        probe.data<float>()[i] = base_v;
        float numeric = (lp - lm) / (2.0f * eps);
        float denom = std::max(1.0f, std::fabs(numeric));
        float rel = std::fabs(numeric - gd[i]) / denom;
        if (rel > max_rel)
            max_rel = rel;
    }
    return max_rel;
}

void run_case(const char * name, int64_t B, int64_t H, int64_t KVH, int64_t S, int64_t SF, int64_t D, uint32_t seed) {
    Tensor q(Shape{ B, H, S, D }, DType::F32);
    Tensor k(Shape{ B, KVH, SF, D }, DType::F32);
    Tensor v(Shape{ B, KVH, SF, D }, DType::F32);
    fill_det(q, seed);
    fill_det(k, seed + 1);
    fill_det(v, seed + 2);
    q.requires_grad(true);
    k.requires_grad(true);
    v.requires_grad(true);

    float rq = check_one(q, k, v, H, KVH, D, 0);
    float rk = check_one(q, k, v, H, KVH, D, 1);
    float rv = check_one(q, k, v, H, KVH, D, 2);
    std::printf("  [info] %-24s dQ rel=%.2e dK rel=%.2e dV rel=%.2e\n", name, rq, rk, rv);
    TEST_CHECK(rq < 2e-2f, "attention dQ matches numerical");
    TEST_CHECK(rk < 2e-2f, "attention dK matches numerical");
    TEST_CHECK(rv < 2e-2f, "attention dV matches numerical");
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    TEST_SUITE("attention gradient regression");
    std::printf("=== Attention gradients (causal-skip path) ===\n");

    run_case("causal S=8 MHA", 1, 2, 2, 8, 8, 4, 11);
    run_case("rect S=5 SF=7 MHA", 1, 2, 2, 5, 7, 4, 21);
    run_case("causal GQA H=4 KV=2", 1, 4, 2, 6, 6, 4, 31);
    run_case("causal L=1", 1, 2, 2, 1, 1, 4, 41);
    run_case("rect L=1 SF=3", 1, 2, 2, 1, 3, 4, 51);
    // L=513 exercises the odd post-512 boundary in both loop families.
    run_case("causal L=513", 1, 1, 1, 513, 513, 4, 61);

    std::printf("=== attention gradient checks done ===\n");
    return TEST_REPORT() > 0 ? 1 : 0;
}
