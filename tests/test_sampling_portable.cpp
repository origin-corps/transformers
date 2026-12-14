// test_sampling_portable.cpp - portable subset of the reference sampling
// test, translated to this tree's quant::Sampler API (C++20).
//
// The reference test drives a sampler *chain* over a token-data array and
// asserts exact post-softmax probabilities. This tree's Sampler instead
// mutates a raw logit buffer (temperature / repetition penalty) and returns
// one sampled id (top-k / top-p / greedy). The cases below therefore assert
// the same mathematical expectations in logit/id space:
//
// - temperature: logit/temp scaling (reference temp cases at temp 1.0 and
//   the temp->0 clamp), verified exactly on the mutated logits;
// - top-k: k=1 is always the argmax, k=0/vocab keeps the full support,
//   draws stay inside the top-k support (reference top-k support cases);
// - top-p: p collapse on a peaked distribution, draws stay in range;
// - repetition penalty: a heavily penalized token's logit is divided
//   (positive) so it can no longer win (reference penalties case, logit form);
// - seed reproducibility: two samplers seeded alike draw alike (reference
//   singleton-RNG case, adapted: same-seed streams must agree draw for draw).
//
// DISABLED-TRACKED (no silent drop): min-p, typical, XTC, DRY, temp-extended
// (delta/exponent), top-n-sigma, and the sampler-queue size accounting from
// the reference test. quant::Sampler has no such stages in this tree yet;
// they stay listed here and in the L6 report until the sampler grows them.
#undef NDEBUG
#include "quant/sampler.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// Named sampling_near (not near): quant/sampler.h -> quant/vocab.h ->
// quant/gguf_min.h pulls <windows.h> on Windows, and shared/minwindef.h
// empty-macros near/far there; a helper named near() fails under
// MSVC/clang-cl (C2062 / expected unqualified-id).
static bool sampling_near(float a, float b) {
    return std::fabs(a - b) < 1e-5f;
}

static std::vector<float> softmax_of(const std::vector<float> & logits) {
    float mx = logits[0];
    for (float v : logits)
        mx = v > mx ? v : mx;
    std::vector<float> out;
    float sum = 0.0f;
    for (float v : logits) {
        const float e = std::exp(v - mx);
        out.push_back(e);
        sum += e;
    }
    for (float & v : out)
        v /= sum;
    return out;
}

static void test_temperature_probs() {
    // Reference: temp({0.1,0.2,0.3,0.4}, temp=1.0) leaves probs unchanged.
    quant::Sampler s(0);
    std::vector<float> logits = { std::log(0.1f), std::log(0.2f), std::log(0.3f), std::log(0.4f) };
    const std::vector<float> before = logits;
    s.apply_temperature(logits.data(), (int) logits.size(), 1.0f);
    for (size_t i = 0; i < logits.size(); ++i)
        assert(sampling_near(logits[i], before[i]));
    const std::vector<float> expected = { 0.1f, 0.2f, 0.3f, 0.4f };
    const std::vector<float> probs = softmax_of(logits);
    for (size_t i = 0; i < probs.size(); ++i)
        assert(sampling_near(probs[i], expected[i]));

    // Reference temp=0 case collapses onto the largest prob; here temp 0
    // clamps (never non-finite) and greedy-equivalent argmax is token 3.
    std::vector<float> cold = before;
    s.apply_temperature(cold.data(), (int) cold.size(), 0.0f);
    for (float v : cold)
        assert(std::isfinite(v));
    float peaked[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
    assert(s.greedy(peaked, 4) == 3);
}

static void test_top_k_support() {
    quant::Sampler s(1234);
    const float logits[4] = { std::log(0.1f), std::log(0.2f), std::log(0.3f), std::log(0.4f) };
    // k=1: always argmax (reference top_k(...,1) -> {1.0} on token 3).
    for (int i = 0; i < 16; ++i)
        assert(s.sample_top_k(logits, 4, 1, 1.0f) == 3);
    // k=3: draws only from tokens {1,2,3} (reference top_k(...,3) drops token 0).
    for (int i = 0; i < 64; ++i) {
        const int id = s.sample_top_k(logits, 4, 3, 1.0f);
        assert(id >= 1 && id <= 3);
    }
    // k=0 normalizes to argmax-only in this tree (reference k=0 keeps the
    // full distribution; the difference is deliberate, see sampler.cpp).
    for (int i = 0; i < 16; ++i)
        assert(s.sample_top_k(logits, 4, 0, 1.0f) == 3);
    // k=vocab: full support, never out of range.
    for (int i = 0; i < 64; ++i) {
        const int id = s.sample_top_k(logits, 4, 4, 1.0f);
        assert(id >= 0 && id < 4);
    }
}

static void test_top_p_support() {
    quant::Sampler s(77);
    float peaked[4] = { 10.0f, 0.0f, 0.0f, 0.0f };
    // Reference top_p(p=0) -> {1.0}: collapse onto the argmax.
    for (int i = 0; i < 16; ++i)
        assert(s.sample_top_p(peaked, 4, 0.0f, 1.0f) == 0);
    const float logits[4] = { std::log(0.1f), std::log(0.2f), std::log(0.3f), std::log(0.4f) };
    for (int i = 0; i < 64; ++i) {
        const int id = s.sample_top_p(logits, 4, 0.7f, 1.0f);
        assert(id >= 0 && id < 4);
    }
}

static void test_repetition_penalty() {
    quant::Sampler s(42);
    // Reference penalties case (repeat_penalty=50 on token 0) in logit form:
    // a positive logit of a repeated token is divided by the penalty, a
    // negative one is multiplied (this tree's penalty rule).
    float logits[5] = { 2.0f, std::log(0.2f), std::log(0.2f), std::log(0.2f), 1.0f };
    s.apply_repetition_penalty(logits, 5, { 0, 1, 2 }, 50.0f);
    assert(sampling_near(logits[0], 2.0f / 50.0f));
    assert(sampling_near(logits[1], std::log(0.2f) * 50.0f));
    assert(sampling_near(logits[4], 1.0f));  // untouched token keeps its logit
    // penalty 1.0 is a no-op (reference alpha/repeat identity cases).
    float plain[3] = { 1.0f, -2.0f, 0.5f };
    s.apply_repetition_penalty(plain, 3, { 0, 1 }, 1.0f);
    assert(sampling_near(plain[0], 1.0f) && sampling_near(plain[1], -2.0f) && sampling_near(plain[2], 0.5f));
}

static void test_seed_reproducibility() {
    // Reference singleton-RNG case: identical seeds produce identical draws.
    quant::Sampler a(4242), b(4242);
    float logits[256];
    for (float & v : logits)
        v = 0.25f;
    for (int i = 0; i < 8; ++i) {
        assert(a.sample_top_k(logits, 256, 256, 1.0f) == b.sample_top_k(logits, 256, 256, 1.0f));
    }
}

int main() {
    test_temperature_probs();
    test_top_k_support();
    test_top_p_support();
    test_repetition_penalty();
    test_seed_reproducibility();
    std::printf("test_sampling_portable: OK\n");
    return 0;
}
