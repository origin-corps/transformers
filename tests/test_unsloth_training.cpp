// test_unsloth_training.cpp - independently implemented Unsloth-style training
// primitives (chunked CE, fused SwiGLU, fused Q/K RoPE, recomputation).
#include "quant/autograd.h"
#include "quant/autograd_functions.h"
#include "quant/tensor.h"
#include "quant/test.h"

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

using namespace quant;

namespace {

constexpr float kTol = 1e-4f;

void fill_det(Tensor& t, float scale = 0.25f, float off = 0.0f) {
    float* d = t.data<float>();
    for (int64_t i = 0; i < t.numel(); ++i)
        d[i] = off + scale * (float)((i * 17 % 13) - 6) / 6.0f;
}

bool close_tensor(const Tensor& a, const Tensor& b, float tol = kTol) {
    if (a.shape() != b.shape() || a.numel() != b.numel()) return false;
    const float* ad = a.data<float>();
    const float* bd = b.data<float>();
    for (int64_t i = 0; i < a.numel(); ++i) {
        if (std::fabs(ad[i] - bd[i]) > tol * (1.0f + std::fabs(bd[i]))) return false;
    }
    return true;
}

std::vector<float> read_vec(const Tensor& t) {
    const float* d = t.data<float>();
    return std::vector<float>(d, d + t.numel());
}

void test_fused_swiglu_matches_composed() {
    TEST_SUITE("FusedSwiGLUFunction");
    Tensor gate(Shape{24}, DType::F32);
    Tensor up(Shape{24}, DType::F32);
    fill_det(gate, 0.4f, 0.05f);
    fill_det(up, 0.3f, -0.1f);
    Tensor grad_out(Shape{24}, DType::F32);
    fill_det(grad_out, 0.2f, 0.3f);

    FusedSwiGLUFunction fused;
    Tensor fused_out = fused.forward({gate, up})[0];
    auto fused_grads = fused.backward({grad_out});

    SiLUFunction silu;
    MulFunction mul;
    Tensor silu_out = silu.forward({gate})[0];
    Tensor ref_out = mul.forward({silu_out, up})[0];
    auto mul_grads = mul.backward({grad_out});
    auto silu_grads = silu.backward({mul_grads[0]});

    TEST_CHECK(close_tensor(fused_out, ref_out), "fused SwiGLU output matches silu(gate)*up");
    TEST_CHECK(close_tensor(fused_grads[0], silu_grads[0]), "fused SwiGLU grad_gate matches composed");
    TEST_CHECK(close_tensor(fused_grads[1], mul_grads[1]), "fused SwiGLU grad_up matches composed");
    TEST_CHECK(fused.saved.size() == 2, "fused SwiGLU saves only gate + up (no silu intermediate)");
}

void test_fused_chunked_cross_entropy_matches_materialized() {
    TEST_SUITE("FusedChunkedCrossEntropyFunction");
    const int64_t B = 5, K = 3, V = 7;
    Tensor hidden(Shape{B, K}, DType::F32);
    Tensor weight(Shape{V, K}, DType::F32);
    Tensor targets(Shape{B}, DType::F32);
    fill_det(hidden, 0.15f, 0.02f);
    fill_det(weight, 0.12f, -0.03f);
    float* td = targets.data<float>();
    for (int64_t i = 0; i < B; ++i) td[i] = (float)((i * 3) % V);
    // Include target clamping coverage without changing reference semantics.
    td[0] = -3.0f;
    td[B - 1] = (float)(V + 4);

    const float* hd = hidden.data<float>();
    const float* wd = weight.data<float>();
    Tensor logits(Shape{B, V}, DType::F32);
    float* ld = logits.data<float>();
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < V; ++c) {
            float dot = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                dot += hd[b * K + k] * wd[c * K + k];
            ld[b * V + c] = dot;
        }
    }

    Tensor grad_scalar(Shape{1}, DType::F32);
    grad_scalar.data<float>()[0] = 1.75f;
    CrossEntropyFunction ref;
    Tensor ref_loss = ref.forward({logits, targets})[0];
    Tensor ref_grad_logits = ref.backward({grad_scalar})[0];
    const float* rg = ref_grad_logits.data<float>();

    Tensor ref_grad_hidden(Shape{B, K}, DType::F32);
    Tensor ref_grad_weight(Shape{V, K}, DType::F32);
    ref_grad_hidden.zero_();
    ref_grad_weight.zero_();
    float* gh = ref_grad_hidden.data<float>();
    float* gw = ref_grad_weight.data<float>();
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t k = 0; k < K; ++k) {
            for (int64_t c = 0; c < V; ++c)
                gh[b * K + k] += rg[b * V + c] * wd[c * K + k];
        }
    }
    for (int64_t c = 0; c < V; ++c) {
        for (int64_t k = 0; k < K; ++k) {
            for (int64_t b = 0; b < B; ++b)
                gw[c * K + k] += rg[b * V + c] * hd[b * K + k];
        }
    }

    FusedChunkedCrossEntropyFunction fused_chunks(2);
    Tensor got_loss = fused_chunks.forward({hidden, weight, targets})[0];
    auto got_grads = fused_chunks.backward({grad_scalar});

    TEST_CHECK(std::fabs(ref_loss.data<float>()[0] - got_loss.data<float>()[0]) < 1e-4f,
               "chunked fused CE scalar loss matches materialized CE");
    TEST_CHECK(close_tensor(ref_grad_hidden, got_grads[0]), "chunked fused CE hidden grads match");
    TEST_CHECK(close_tensor(ref_grad_weight, got_grads[1]), "chunked fused CE output-weight grads match");
    TEST_CHECK(fused_chunks.saved.size() == 3, "chunked fused CE saves inputs, not [B,V] logits");

    // Chunk size is a scheduling knob; numerics must not depend on it.
    FusedChunkedCrossEntropyFunction chunk1(1);
    FusedChunkedCrossEntropyFunction chunk3(3);
    FusedChunkedCrossEntropyFunction chunk_all((int64_t)B + 4);
    Tensor loss1 = chunk1.forward({hidden, weight, targets})[0];
    Tensor loss3 = chunk3.forward({hidden, weight, targets})[0];
    Tensor loss_all = chunk_all.forward({hidden, weight, targets})[0];
    auto grads1 = chunk1.backward({grad_scalar});
    auto grads3 = chunk3.backward({grad_scalar});
    auto grads_all = chunk_all.backward({grad_scalar});
    TEST_CHECK(std::fabs(loss1.data<float>()[0] - got_loss.data<float>()[0]) < 1e-4f,
               "chunk size 1 loss invariance");
    TEST_CHECK(std::fabs(loss3.data<float>()[0] - got_loss.data<float>()[0]) < 1e-4f,
               "chunk size 3 loss invariance");
    TEST_CHECK(std::fabs(loss_all.data<float>()[0] - got_loss.data<float>()[0]) < 1e-4f,
               "single chunk loss invariance");
    TEST_CHECK(close_tensor(grads1[0], got_grads[0]) && close_tensor(grads1[1], got_grads[1]),
               "chunk size 1 grad invariance");
    TEST_CHECK(close_tensor(grads3[0], got_grads[0]) && close_tensor(grads3[1], got_grads[1]),
               "chunk size 3 grad invariance");
    TEST_CHECK(close_tensor(grads_all[0], got_grads[0]) && close_tensor(grads_all[1], got_grads[1]),
               "single chunk grad invariance");
}

void test_fused_rotary_qk_matches_two_rope_ops() {
    TEST_SUITE("FusedRotaryQKFunction");
    const int64_t B = 1, S = 3, D = 4;
    const int64_t Hq = 2, Hk = 1;
    const int64_t half = D / 2;
    Tensor q(Shape{B, Hq, S, D}, DType::F32);
    Tensor k(Shape{B, Hk, S, D}, DType::F32);
    Tensor cos(Shape{S, half}, DType::F32);
    Tensor sin(Shape{S, half}, DType::F32);
    fill_det(q, 0.2f, 0.05f);
    fill_det(k, 0.2f, -0.02f);
    fill_det(cos, 0.1f, 0.85f);
    fill_det(sin, 0.1f, 0.1f);
    // Use honest rotation caches rather than arbitrary vectors.
    float* cd = cos.data<float>();
    float* sd = sin.data<float>();
    for (int64_t p = 0; p < S; ++p) {
        for (int64_t d = 0; d < half; ++d) {
            float angle = 0.01f * (float)((p + 1) * (d + 1));
            cd[p * half + d] = std::cos(angle);
            sd[p * half + d] = std::sin(angle);
        }
    }
    Tensor grad_q(q.shape(), DType::F32);
    Tensor grad_k(k.shape(), DType::F32);
    fill_det(grad_q, 0.15f, 0.1f);
    fill_det(grad_k, 0.15f, -0.05f);

    FusedRotaryQKFunction fused(D, cos, sin, 0, S);
    auto fused_out = fused.forward({q, k});
    auto fused_grads = fused.backward({grad_q, grad_k});

    RotaryFunction q_rot(D, cos, sin, 0, S);
    RotaryFunction k_rot(D, cos, sin, 0, S);
    Tensor ref_q = q_rot.forward({q})[0];
    Tensor ref_k = k_rot.forward({k})[0];
    TEST_CHECK(close_tensor(fused_out[0], ref_q), "fused Q RoPE output matches RotaryFunction");
    TEST_CHECK(close_tensor(fused_out[1], ref_k), "fused K RoPE output matches RotaryFunction");

    RotaryFunction q_rot_back(D, cos, sin, 0, S);
    RotaryFunction k_rot_back(D, cos, sin, 0, S);
    q_rot_back.forward({q});
    k_rot_back.forward({k});
    Tensor ref_grad_q = q_rot_back.backward({grad_q})[0];
    Tensor ref_grad_k = k_rot_back.backward({grad_k})[0];
    TEST_CHECK(close_tensor(fused_grads[0], ref_grad_q), "fused Q RoPE backward matches");
    TEST_CHECK(close_tensor(fused_grads[1], ref_grad_k), "fused K RoPE backward matches");
}

std::pair<std::vector<float>, std::vector<float>> run_checkpointed_silu(bool checkpoint) {
    auto& engine = AutogradEngine::instance();
    engine.reset();
    engine.clear();
    AutogradEngine::set_enabled(true);

    Tensor x(Shape{16}, DType::F32);
    fill_det(x, 0.25f, 0.1f);
    x.requires_grad(true);
    engine.register_parameter(&x);
    if (checkpoint) AutogradEngine::set_checkpoint();
    Tensor out = AutogradEngine::silu_op(x);
    auto output = read_vec(out);
    Tensor seed(out.shape(), DType::F32);
    seed.fill(1.0f);
    out.set_grad(seed);
    engine.backward(out);
    auto grads = x.has_grad() ? read_vec(x.grad()) : std::vector<float>(x.numel(), 0.0f);
    engine.clear();
    AutogradEngine::set_enabled(false);
    return {output, grads};
}

void test_gradient_checkpoint_recomputation_preserves_values_and_grads() {
    TEST_SUITE("Gradient checkpointing memory strategy");
    auto baseline = run_checkpointed_silu(false);
    auto recomputed = run_checkpointed_silu(true);
    TEST_CHECK(baseline.first == recomputed.first,
               "checkpoint recomputation preserves forward outputs exactly");
    bool grads_match = baseline.second.size() == recomputed.second.size();
    if (grads_match) {
        for (size_t i = 0; i < baseline.second.size(); ++i) {
            if (std::fabs(baseline.second[i] - recomputed.second[i]) > 1e-6f) grads_match = false;
        }
    }
    TEST_CHECK(grads_match, "checkpoint recomputation preserves backward grads");

    int forward_calls = 0;
    CheckpointFn checkpointed(
        [&](const std::vector<Tensor>& inputs) -> std::vector<Tensor> {
            ++forward_calls;
            return {inputs[0].clone()};
        },
        [&](const std::vector<Tensor>& grad_output,
            const std::vector<Tensor>& recomputed) -> std::vector<Tensor> {
            (void)recomputed;
            return {grad_output[0]};
        });
    Tensor x(Shape{4}, DType::F32);
    x.fill(0.5f);
    Tensor g(Shape{4}, DType::F32);
    g.fill(1.0f);
    checkpointed.forward({x});
    checkpointed.backward({g});
    TEST_CHECK(forward_calls == 2, "CheckpointFn re-runs forward once in backward");
    TEST_CHECK(checkpointed.saved.size() == 1,
               "CheckpointFn retains inputs only, not fwd-computed intermediates");
}

} // namespace

int main() {
    test_fused_swiglu_matches_composed();
    test_fused_chunked_cross_entropy_matches_materialized();
    test_fused_rotary_qk_matches_two_rope_ops();
    test_gradient_checkpoint_recomputation_preserves_values_and_grads();
    return TEST_REPORT();
}
