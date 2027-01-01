// test_autograd.cpp — grad-chain: matmul/add/mul/silu/rms_norm backward correctness vs numeric grad
#include "quant/autograd.h"
#include "quant/tensor.h"
#include "quant/transformer.h"
#include "quant/test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

using namespace quant;

namespace {

constexpr float kEps = 1e-3f;
constexpr float kTol = 1e-2f;

float det_val(int64_t i, float scale, float off) {
    return off + scale * (float)((i * 37 % 11) - 5) / 5.0f;
}

void fill_det(Tensor& t, float scale = 0.5f, float off = 0.0f) {
    float* d = t.data<float>();
    for (int64_t i = 0; i < t.numel(); i++) d[i] = det_val(i, scale, off);
}

float rel_err(float numeric, float analytic) {
    float denom = std::max(1.0f, std::fabs(numeric));
    return std::fabs(numeric - analytic) / denom;
}

float sum_loss(const Tensor& t) {
    const float* d = t.data<float>();
    double s = 0.0;
    for (int64_t i = 0; i < t.numel(); i++) s += (double)d[i];
    return (float)s;
}

bool all_finite(const Tensor& t) {
    const float* d = t.data<float>();
    for (int64_t i = 0; i < t.numel(); i++)
        if (!std::isfinite(d[i])) return false;
    return true;
}

// Central-difference check of analytic grads (backward seeds ones, i.e.
// d sum(out)/dp) against numeric grads of loss_fn (autograd disabled).
float check_vs_numeric(const std::vector<Tensor*>& params,
                       const std::function<float()>& loss_fn,
                       const char* what) {
    float max_err = 0.0f;
    for (Tensor* p : params) {
        float* d = p->data<float>();
        const float* g = p->grad().data<float>();
        for (int64_t i = 0; i < p->numel(); i++) {
            float orig = d[i];
            d[i] = orig + kEps;
            float lp = loss_fn();
            d[i] = orig - kEps;
            float lm = loss_fn();
            d[i] = orig;
            float numeric = (lp - lm) / (2.0f * kEps);
            float e = rel_err(numeric, g[i]);
            if (e > max_err) max_err = e;
        }
    }
    printf("  max rel err [%s]: %.6f\n", what, max_err);
    return max_err;
}

} // namespace

static void test_matmul_backward() {
    TEST_SUITE("autograd matmul");
    auto& engine = AutogradEngine::instance();
    const int64_t M = 2, K = 3, N = 2;

    Tensor a(Shape{M, K}, DType::F32);
    Tensor b(Shape{N, K}, DType::F32);
    fill_det(a, 0.5f, 0.0f);
    fill_det(b, 0.5f, 0.1f);
    a.requires_grad(true);
    b.requires_grad(true);

    engine.reset();
    engine.register_parameter(&a);
    engine.register_parameter(&b);
    AutogradEngine::set_enabled(true);
    Tensor out = AutogradEngine::matmul_op(a, b, M, N, K);
    float fwd = sum_loss(out);
    engine.backward(out);
    engine.clear();
    AutogradEngine::set_enabled(false);

    TEST_CHECK(std::isfinite(fwd), "matmul forward finite");
    TEST_CHECK(a.has_grad(), "matmul: a has grad");
    TEST_CHECK(b.has_grad(), "matmul: b has grad");
    TEST_CHECK(all_finite(a.grad()), "matmul: grad(a) finite");
    TEST_CHECK(all_finite(b.grad()), "matmul: grad(b) finite");

    auto loss_fn = [&]() -> float {
        Tensor o = AutogradEngine::matmul_op(a, b, M, N, K);
        return sum_loss(o);
    };
    float max_err = check_vs_numeric({&a, &b}, loss_fn, "matmul");
    TEST_CHECK(max_err < kTol, "matmul backward matches numeric grad");
    engine.reset();
}

static void test_shared_weight_backward() {
    TEST_SUITE("shared linear weights");
    auto& engine = AutogradEngine::instance();
    engine.reset();
    AutogradEngine::set_enabled(true);
    constexpr int M = 3, N = 5, K = 17;
    Tensor x({M, K}), y({M, K}), w({N, K}), initial({N, K}), upstream({M, N});
    fill_det(x);
    fill_det(y, 0.3f, 0.2f);
    fill_det(w);
    fill_det(upstream, 0.75f);
    initial.fill(0.125f);
    w.requires_grad(true);
    w.set_grad(initial);
    engine.register_parameter(&w);
    AutogradEngine::set_checkpoint();
    auto a = AutogradEngine::matmul_op(x, w, M, N, K);
    auto b = AutogradEngine::matmul_op(y, w, M, N, K);
    auto sum = AutogradEngine::add_op(a, b);
    sum.set_grad(upstream);
    engine.backward(sum);
    TEST_CHECK(!x.has_grad() && !y.has_grad(), "frozen inputs stay frozen");
    TEST_CHECK(w.grad().shape() == w.shape(), "shared weight gradient shape");
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            double expected = 0.125;
            for (int m = 0; m < M; ++m)
                expected += (double)upstream.data<float>()[m*N+n] *
                            (x.data<float>()[m*K+k] + y.data<float>()[m*K+k]);
            TEST_CHECK_CLOSE(w.grad().data<float>()[n*K+k], expected, 1e-6, "both uses contribute to dW");
            TEST_CHECK(initial.data<float>()[n*K+k] == 0.125f, "prior gradient alias is unchanged");
        }
    }
    engine.reset();
    AutogradEngine::set_enabled(true);
    Tensor frozen({N, K});
    frozen.fill(0.5f);
    x.requires_grad(true);
    engine.register_parameter(&x);
    auto out = AutogradEngine::matmul_op(x, frozen, M, N, K);
    engine.backward(out);
    TEST_CHECK(!frozen.has_grad() && x.has_grad(), "frozen weights still propagate input gradients");
    TEST_CHECK_CLOSE(x.grad().data<float>()[0], N * 0.5f, 1e-6, "input-only matmul backward");
    engine.reset();
}

static void test_add_backward() {
    TEST_SUITE("autograd add");
    auto& engine = AutogradEngine::instance();

    Tensor a(Shape{2, 3}, DType::F32);
    Tensor b(Shape{2, 3}, DType::F32);
    fill_det(a, 0.5f, 0.0f);
    fill_det(b, 0.5f, 0.2f);
    a.requires_grad(true);
    b.requires_grad(true);

    engine.reset();
    engine.register_parameter(&a);
    engine.register_parameter(&b);
    AutogradEngine::set_enabled(true);
    Tensor out = AutogradEngine::add_op(a, b);
    float fwd = sum_loss(out);
    engine.backward(out);
    engine.clear();
    AutogradEngine::set_enabled(false);

    TEST_CHECK(std::isfinite(fwd), "add forward finite");
    TEST_CHECK(a.has_grad(), "add: a has grad");
    TEST_CHECK(b.has_grad(), "add: b has grad");
    // d sum(a+b)/da = ones
    bool ones = true;
    for (int64_t i = 0; i < a.numel(); i++)
        if (std::fabs(a.grad().data<float>()[i] - 1.0f) > 1e-5f) ones = false;
    TEST_CHECK(ones, "add: grad(a) is ones");
    TEST_CHECK(all_finite(b.grad()), "add: grad(b) finite");

    auto loss_fn = [&]() -> float {
        Tensor o = AutogradEngine::add_op(a, b);
        return sum_loss(o);
    };
    float max_err = check_vs_numeric({&a, &b}, loss_fn, "add");
    TEST_CHECK(max_err < kTol, "add backward matches numeric grad");
    engine.reset();
}

static void test_mul_backward() {
    TEST_SUITE("autograd mul");
    auto& engine = AutogradEngine::instance();

    Tensor a(Shape{2, 3}, DType::F32);
    Tensor b(Shape{2, 3}, DType::F32);
    fill_det(a, 0.5f, 0.1f);
    fill_det(b, 0.5f, -0.2f);
    a.requires_grad(true);
    b.requires_grad(true);

    engine.reset();
    engine.register_parameter(&a);
    engine.register_parameter(&b);
    AutogradEngine::set_enabled(true);
    Tensor out = AutogradEngine::mul_op(a, b);
    float fwd = sum_loss(out);
    engine.backward(out);
    engine.clear();
    AutogradEngine::set_enabled(false);

    TEST_CHECK(std::isfinite(fwd), "mul forward finite");
    TEST_CHECK(a.has_grad(), "mul: a has grad");
    TEST_CHECK(b.has_grad(), "mul: b has grad");
    // d sum(a*b)/da = b
    bool matches = true;
    for (int64_t i = 0; i < a.numel(); i++)
        if (std::fabs(a.grad().data<float>()[i] - b.data<float>()[i]) > 1e-5f) matches = false;
    TEST_CHECK(matches, "mul: grad(a) equals b");
    TEST_CHECK(all_finite(b.grad()), "mul: grad(b) finite");

    auto loss_fn = [&]() -> float {
        Tensor o = AutogradEngine::mul_op(a, b);
        return sum_loss(o);
    };
    float max_err = check_vs_numeric({&a, &b}, loss_fn, "mul");
    TEST_CHECK(max_err < kTol, "mul backward matches numeric grad");
    engine.reset();
}

static void test_grad_chain() {
    TEST_SUITE("autograd grad-chain");
    auto& engine = AutogradEngine::instance();
    const int64_t M = 2, K = 3, N = 2;

    Tensor a(Shape{M, K}, DType::F32);
    Tensor w(Shape{N, K}, DType::F32);
    Tensor bias(Shape{M, N}, DType::F32);
    Tensor scale(Shape{M, N}, DType::F32);
    fill_det(a, 0.5f, 0.0f);
    fill_det(w, 0.5f, 0.1f);
    fill_det(bias, 0.5f, -0.1f);
    fill_det(scale, 0.5f, 0.3f);
    a.requires_grad(true);
    w.requires_grad(true);
    bias.requires_grad(true);
    scale.requires_grad(true);

    engine.reset();
    engine.register_parameter(&a);
    engine.register_parameter(&w);
    engine.register_parameter(&bias);
    engine.register_parameter(&scale);
    AutogradEngine::set_enabled(true);
    Tensor c = AutogradEngine::matmul_op(a, w, M, N, K);
    Tensor d = AutogradEngine::add_op(c, bias);
    Tensor e = AutogradEngine::mul_op(d, scale);
    float fwd = sum_loss(e);
    engine.backward(e);
    engine.clear();
    AutogradEngine::set_enabled(false);

    TEST_CHECK(std::isfinite(fwd), "chain forward finite");
    TEST_CHECK(a.has_grad(), "chain: a has grad");
    TEST_CHECK(w.has_grad(), "chain: w has grad");
    TEST_CHECK(bias.has_grad(), "chain: bias has grad");
    TEST_CHECK(scale.has_grad(), "chain: scale has grad");
    TEST_CHECK(all_finite(a.grad()), "chain: grad(a) finite");
    TEST_CHECK(all_finite(w.grad()), "chain: grad(w) finite");
    TEST_CHECK(all_finite(bias.grad()), "chain: grad(bias) finite");
    TEST_CHECK(all_finite(scale.grad()), "chain: grad(scale) finite");

    auto loss_fn = [&]() -> float {
        Tensor cc = AutogradEngine::matmul_op(a, w, M, N, K);
        Tensor dd = AutogradEngine::add_op(cc, bias);
        Tensor ee = AutogradEngine::mul_op(dd, scale);
        return sum_loss(ee);
    };
    float max_err = check_vs_numeric({&a, &w, &bias, &scale}, loss_fn, "matmul+add+mul chain");
    TEST_CHECK(max_err < kTol, "chain backward matches numeric grad");
    engine.reset();
}

static void test_silu_backward() {
    TEST_SUITE("autograd silu");
    auto& engine = AutogradEngine::instance();

    // Deterministic inputs spanning negative, exact zero, and positive values
    // (silu is smooth and bounded in curvature here, so f32 central differences
    // with kEps=1e-3 have O(eps_mach/kEps) ~ 1e-4 noise, well under kTol=1e-2).
    Tensor x(Shape{2, 4}, DType::F32);
    static constexpr float kVals[8] = {
        -2.0f, -1.25f, -0.5f, 0.0f, 0.25f, 0.75f, 1.5f, 2.25f
    };
    float* xd = x.data<float>();
    for (int64_t i = 0; i < x.numel(); i++) xd[i] = kVals[i];
    x.requires_grad(true);

    engine.reset();
    engine.register_parameter(&x);
    AutogradEngine::set_enabled(true);
    Tensor out = AutogradEngine::silu_op(x);
    float fwd = sum_loss(out);
    engine.backward(out);
    engine.clear();
    AutogradEngine::set_enabled(false);

    TEST_CHECK(std::isfinite(fwd), "silu forward finite");
    TEST_CHECK(x.has_grad(), "silu: x has grad");
    TEST_CHECK(all_finite(x.grad()), "silu: grad(x) finite");
    // Analytical check at x = 0: d/dx [x * sigmoid(x)]|_{x=0} = sigmoid(0) = 0.5
    TEST_CHECK(std::fabs(x.grad().data<float>()[3] - 0.5f) < 1e-5f,
               "silu: grad(0) equals 0.5");

    auto loss_fn = [&]() -> float {
        Tensor o = AutogradEngine::silu_op(x);
        return sum_loss(o);
    };
    float max_err = check_vs_numeric({&x}, loss_fn, "silu");
    TEST_CHECK(max_err < kTol, "silu backward matches numeric grad");
    engine.reset();
}

static void test_rms_norm_backward() {
    TEST_SUITE("autograd rms_norm");
    auto& engine = AutogradEngine::instance();
    // Matches the 1e-5 epsilon contract in rms_norm_grad().
    constexpr float kRmsEps = 1e-5f;

    // Multi-row input with non-uniform gamma exercises both the coupled
    // per-row Jacobian w.r.t. x and cross-row accumulation w.r.t. gamma.
    // Well-conditioned non-zero rows keep central-difference error well
    // below kTol=1e-2 at kEps=1e-3 in float32.
    Tensor x(Shape{2, 4}, DType::F32);
    Tensor gamma(Shape{4}, DType::F32);
    fill_det(x, 0.8f, 0.25f);
    fill_det(gamma, 0.5f, 1.0f);
    x.requires_grad(true);
    gamma.requires_grad(true);

    engine.reset();
    engine.register_parameter(&x);
    engine.register_parameter(&gamma);
    AutogradEngine::set_enabled(true);
    Tensor out = AutogradEngine::rms_norm_op(x, gamma, kRmsEps);
    float fwd = sum_loss(out);
    engine.backward(out);
    engine.clear();
    AutogradEngine::set_enabled(false);

    TEST_CHECK(std::isfinite(fwd), "rms_norm forward finite");
    TEST_CHECK(x.has_grad(), "rms_norm: x has grad");
    TEST_CHECK(gamma.has_grad(), "rms_norm: gamma has grad");
    TEST_CHECK(all_finite(x.grad()), "rms_norm: grad(x) finite");
    TEST_CHECK(all_finite(gamma.grad()), "rms_norm: grad(gamma) finite");

    auto loss_fn = [&]() -> float {
        Tensor o = AutogradEngine::rms_norm_op(x, gamma, kRmsEps);
        return sum_loss(o);
    };
    float max_err = check_vs_numeric({&x, &gamma}, loss_fn, "rms_norm");
    TEST_CHECK(max_err < kTol, "rms_norm backward matches numeric grad");
    engine.reset();
}

static void test_qk_norm_backward() {
    TEST_SUITE("autograd qk_norm (per-head RMSNorm before RoPE)");
    auto& engine = AutogradEngine::instance();

    TransformerConfig cfg;
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 16;
    cfg.norm_eps = 1e-5f;

    Attention attn(cfg);
    attn.q_norm.emplace(cfg.head_dim, cfg.norm_eps);
    attn.k_norm.emplace(cfg.head_dim, cfg.norm_eps);
    fill_det(attn.q_norm->weight, 0.3f, 1.0f);
    fill_det(attn.k_norm->weight, 0.3f, 0.9f);
    fill_det(attn.q_proj.weight, 0.2f, 0.05f);
    fill_det(attn.k_proj.weight, 0.2f, -0.03f);
    fill_det(attn.v_proj.weight, 0.2f, 0.02f);
    fill_det(attn.o_proj.weight, 0.2f, 0.0f);
    fill_det(attn.q_proj.bias, 0.1f, 0.1f);
    fill_det(attn.k_proj.bias, 0.1f, -0.05f);

    Tensor x(Shape{1, 2, 8}, DType::F32);
    fill_det(x, 0.4f, 0.1f);
    Tensor pos(Shape{1, 2}, DType::F32);
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    Tensor mask(Shape{1, 1, 2, 2}, DType::F32);
    mask.zero_();
    mask.data<float>()[3] = -INFINITY;
    KVCache cache;

    attn.q_norm->weight.requires_grad(true);
    attn.k_norm->weight.requires_grad(true);
    attn.q_proj.weight.requires_grad(true);

    engine.reset();
    engine.register_parameter(&attn.q_norm->weight);
    engine.register_parameter(&attn.k_norm->weight);
    engine.register_parameter(&attn.q_proj.weight);
    AutogradEngine::set_enabled(true);
    Tensor out = attn.forward(x, pos, mask, cache, 0);
    float fwd = sum_loss(out);
    engine.backward(out);
    engine.clear();
    AutogradEngine::set_enabled(false);

    TEST_CHECK(std::isfinite(fwd), "qk_norm forward finite");
    TEST_CHECK(attn.q_norm->weight.has_grad(), "qk_norm: q_norm weight has grad");
    TEST_CHECK(attn.k_norm->weight.has_grad(), "qk_norm: k_norm weight has grad");
    TEST_CHECK(attn.q_proj.weight.has_grad(), "qk_norm: q_proj weight has grad");

    // Numeric reference: same Attention on the inference path (autograd
    // disabled), central differences per parameter entry.
    auto loss_fn = [&]() -> float {
        KVCache c2;
        c2.init(1, cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim);
        Tensor o = attn.forward(x, pos, mask, c2, 0);
        return sum_loss(o);
    };
    float max_err = check_vs_numeric(
        {&attn.q_norm->weight, &attn.k_norm->weight, &attn.q_proj.weight}, loss_fn, "qk_norm");
    TEST_CHECK(max_err < kTol, "qk_norm backward matches numeric grad (norm-before-RoPE)");
    engine.reset();
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("Transformers-Fusion — Autograd Test Suite\n");
    printf("==========================================\n");

    test_matmul_backward();
    test_shared_weight_backward();
    test_add_backward();
    test_mul_backward();
    test_grad_chain();
    test_silu_backward();
    test_rms_norm_backward();
    test_qk_norm_backward();

    printf("\n==========================================\n");
    return TEST_REPORT() > 0 ? 1 : 0;
}
