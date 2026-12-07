// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored numeric test. Pins the seam
// sampler leaves (temp-ext, xtc, top-n-sigma, mirostat, mirostat-v2, dry,
// adaptive-p) against the pinned reference CPU apply logic @4f96610
// (src/llama-sampler.cpp: llama_sampler_temp_ext_apply,
// llama_sample_xtc_apply, llama_sampler_top_n_sigma_apply,
// llama_sampler_mirostat_apply, llama_sampler_mirostat_v2_apply,
// llama_sampler_dry_apply, llama_sampler_adaptive_p_apply, plus the
// softmax/temp/discrete-draw helpers they share). Expected values below
// are derived in the per-case comments from those formulas; RNG picks are
// predicted with a fresh std::mt19937 carrying the same fixed seed (the
// word-size engine and distribution calls the reference uses), so this
// file needs no expected-value table beyond the derivations. This test
// deliberately drives the sampler leaves only: no grammar cases.
#undef NDEBUG
#include "fusion/common/fusion_core_seam_bindings.h"
#include "quant/vocab.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)
#define CHECK_NEAR(a, b, tol)                                                            \
    do {                                                                                 \
        const double va_ = (a), vb_ = (b);                                               \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                                          \
            std::printf("FAIL %s:%d: %s=%.9g != %s=%.9g (tol %.3g)\n", __FILE__,         \
                        __LINE__, #a, va_, #b, vb_, (double)(tol));                      \
            ++failures;                                                                  \
        }                                                                                \
    } while (0)

static const float kNinf = -std::numeric_limits<float>::infinity();
static const fusion_core_sampler_ops * sops = nullptr;

// Float softmax mirroring the reference helper (max-subtract, float sum).
static std::vector<float> softmax_float(const std::vector<float> & logits) {
    float mx = logits[0];
    for (float v : logits) mx = std::max(mx, v);
    float sum = 0.0f;
    std::vector<float> out(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        out[i] = std::exp(logits[i] - mx);
        sum += out[i];
    }
    for (float & v : out) v /= sum;
    return out;
}

// Discrete draw over weights with a caller-owned engine, iterator form
// (same distribution call shape as the reference dist helper).
struct OracleProbIter {
    typedef std::input_iterator_tag iterator_category;
    typedef float value_type;
    typedef float * pointer;
    typedef float & reference;
    typedef std::ptrdiff_t difference_type;
    const fusion_token_data * data;
    bool operator==(const OracleProbIter & o) const { return data == o.data; }
    bool operator!=(const OracleProbIter & o) const { return data != o.data; }
    const float & operator*() const { return data->p; }
    OracleProbIter & operator++() { ++data; return *this; }
    OracleProbIter operator++(int) { OracleProbIter t = *this; ++data; return t; }
};

static int oracle_discrete(std::mt19937 & rng, const std::vector<float> & weights) {
    std::vector<fusion_token_data> tmp(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        tmp[i] = {static_cast<fusion_token>(i), 0.0f, weights[i]};
    }
    std::discrete_distribution<int> dist(OracleProbIter{tmp.data()}, OracleProbIter{tmp.data() + tmp.size()});
    return dist(rng);
}

static std::vector<float> log_probs(std::initializer_list<float> probs) {
    std::vector<float> out;
    for (float p : probs) out.push_back(std::log(p));
    return out;
}

// ---------------------------------------------------------------- temp-ext
// Reference: delta>0 -> dyn = min + (max-min)*pow(H/log n, exponent) with
// min=max(0,temp-delta), max=temp+delta, H = -sum(p log p); logits /= dyn.
// delta<=0 -> plain temp scaling, probs untouched.
static void test_temp_ext() {
    // probs [.1,.2,.3,.4]: H=1.2798542258, log4=1.3862943611,
    // H/log4=0.9232196723, dyn=0.5+1.0*0.9232196723=1.4232196723 (exp 1).
    {
        auto * s = sops->init_temp_ext(1.0f, 0.5f, 1.0f);
        std::vector<fusion_token_data> data = {{0, std::log(0.1f), 0}, {1, std::log(0.2f), 0},
                                               {2, std::log(0.3f), 0}, {3, std::log(0.4f), 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(arr.sorted);
        const float dyn = 1.4232196723f;
        CHECK(data[0].id == 3 && data[3].id == 0);
        CHECK_NEAR(data[0].logit, std::log(0.4f) / dyn, 5e-5);
        CHECK_NEAR(data[1].logit, std::log(0.3f) / dyn, 5e-5);
        CHECK_NEAR(data[3].logit, std::log(0.1f) / dyn, 5e-5);
        // softmax(ln(p)/dyn): [0.35600061, 0.29084712, 0.21874462, 0.13440765]
        CHECK_NEAR(data[0].p, 0.35600061, 5e-5);
        CHECK_NEAR(data[1].p, 0.29084712, 5e-5);
        CHECK_NEAR(data[2].p, 0.21874462, 5e-5);
        CHECK_NEAR(data[3].p, 0.13440765, 5e-5);
        sops->sampler_free(s);
    }
    // Exponent 2: dyn = 0.5 + 0.9232196723^2 = 1.3523345634.
    {
        auto * s = sops->init_temp_ext(1.0f, 0.5f, 2.0f);
        std::vector<fusion_token_data> data = {{0, std::log(0.1f), 0}, {1, std::log(0.2f), 0},
                                               {2, std::log(0.3f), 0}, {3, std::log(0.4f), 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(data[0].id == 3);
        CHECK_NEAR(data[0].logit, std::log(0.4f) / 1.3523345634f, 5e-5);
        CHECK_NEAR(data[0].p, 0.36152070, 5e-5);
        sops->sampler_free(s);
    }
    // Uniform probs: H=log n, ratio 1, dyn = max_temp = 1.5 for any exponent.
    {
        auto * s = sops->init_temp_ext(1.0f, 0.5f, 3.0f);
        const float l = std::log(0.25f);
        std::vector<fusion_token_data> data = {{0, l, 0}, {1, l, 0}, {2, l, 0}, {3, l, 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        for (auto & d : data) {
            CHECK_NEAR(d.logit, l / 1.5f, 5e-6);
            CHECK_NEAR(d.p, 0.25, 1e-6);
        }
        sops->sampler_free(s);
    }
    // delta == 0: plain temp, order and probs untouched (sentinel p kept).
    {
        auto * s = sops->init_temp_ext(2.0f, 0.0f, 9.0f);
        std::vector<fusion_token_data> data = {{0, 2.0f, 0.777f}, {1, -1.0f, 0.777f}, {2, 0.5f, 0.777f}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(data[0].id == 0 && data[1].id == 1 && data[2].id == 2);
        CHECK_NEAR(data[0].logit, 1.0, 1e-6);
        CHECK_NEAR(data[1].logit, -0.5, 1e-6);
        CHECK_NEAR(data[2].logit, 0.25, 1e-6);
        CHECK_NEAR(data[0].p, 0.777, 1e-6);
        sops->sampler_free(s);
    }
    // Single candidate with delta > 0: reference returns without scaling.
    {
        auto * s = sops->init_temp_ext(1.0f, 0.5f, 1.0f);
        std::vector<fusion_token_data> data = {{0, 3.0f, 0.0f}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK_NEAR(data[0].logit, 3.0, 1e-6);
        sops->sampler_free(s);
    }
}

// --------------------------------------------------------------------- xtc
// Reference: guards (prob<=0, threshold>0.5, size<2) run before the draw;
// then drop the leading sorted run with p >= threshold when the remaining
// size >= min_keep and the run is non-empty.
static std::vector<fusion_token_data> xtc_case(float prob, float thr, size_t min_keep, uint32_t seed,
                                               fusion_token_data_array * out_arr,
                                               std::vector<fusion_token_data> * keep) {
    auto * s = sops->init_xtc(prob, thr, min_keep, seed);
    // Shuffled ids/probs: 10->.5 11->.25 12->.125 13->.075 14->.05
    *keep = {{12, std::log(0.125f), 0.31f}, {10, std::log(0.5f), 0.31f}, {14, std::log(0.05f), 0.31f},
             {11, std::log(0.25f), 0.31f}, {13, std::log(0.075f), 0.31f}};
    *out_arr = {keep->data(), keep->size(), -1, false};
    sops->sampler_apply(s, out_arr);
    sops->sampler_free(s);
    return *keep;
}

static void test_xtc() {
    // thr=0.1: sorted [.5,.25,.125,.075,.05], leading run >=0.1 ends at
    // index 2, remaining 3 >= min_keep 1 -> drop ids 10,11.
    {
        fusion_token_data_array arr{};
        std::vector<fusion_token_data> keep;
        xtc_case(1.0f, 0.1f, 1, 7, &arr, &keep);
        CHECK(arr.size == 3);
        CHECK(arr.data[0].id == 12 && arr.data[1].id == 13 && arr.data[2].id == 14);
        CHECK_NEAR(arr.data[0].p, 0.125, 1e-5);
        CHECK_NEAR(arr.data[1].p, 0.075, 1e-5);
        CHECK_NEAR(arr.data[2].p, 0.05, 1e-5);
    }
    // Guards fire before softmax/draw: input order, logits, p untouched.
    for (auto [prob, thr] : {std::pair{0.0f, 0.1f}, std::pair{1.0f, 0.6f}}) {
        fusion_token_data_array arr{};
        std::vector<fusion_token_data> keep;
        xtc_case(prob, thr, 1, 7, &arr, &keep);
        CHECK(arr.size == 5);
        CHECK(arr.data[0].id == 12 && arr.data[1].id == 10);
        CHECK_NEAR(arr.data[0].p, 0.31, 1e-6);
        CHECK_NEAR(arr.data[1].logit, std::log(0.5f), 1e-6);
    }
    // min_keep blocks the drop: [.6,.3,.1] thr .05 run=3, remaining 1 < 3.
    {
        auto * s = sops->init_xtc(1.0f, 0.05f, 3, 7);
        std::vector<fusion_token_data> data = {{20, std::log(0.1f), 0}, {21, std::log(0.6f), 0}, {22, std::log(0.3f), 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 3);
        CHECK(data[0].id == 21 && data[2].id == 20);
        CHECK_NEAR(data[0].p, 0.6, 1e-5);
        sops->sampler_free(s);
    }
    // Whole array above threshold: [.4,.3,.2,.1] thr .05 -> keep only .1.
    {
        auto * s = sops->init_xtc(1.0f, 0.05f, 1, 7);
        std::vector<fusion_token_data> data = {{30, std::log(0.4f), 0}, {31, std::log(0.3f), 0},
                                               {32, std::log(0.2f), 0}, {33, std::log(0.1f), 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 1 && data[0].id == 33);
        sops->sampler_free(s);
    }
    // The chance draw is the first use of the seeded stream:
    // uniform_real<float>(0,1) on mt19937(123). prob == chance proceeds
    // (reference skips only when chance > prob); one ulp below skips.
    {
        std::mt19937 oracle(123);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        const float chance = dist(oracle);
        fusion_token_data_array arr{};
        std::vector<fusion_token_data> keep;
        xtc_case(std::nextafterf(chance, 0.0f), 0.1f, 1, 123, &arr, &keep);
        CHECK(arr.size == 5);
        xtc_case(chance, 0.1f, 1, 123, &arr, &keep);
        CHECK(arr.size == 3);
    }
}

// -------------------------------------------------------------- top-n-sigma
// Reference: stats over valid (!=-inf) logits; thr = max - n*std; mask
// logits below thr; probs are not rewritten.
static void test_top_n_sigma() {
    // [4,2,0,-2]: mean 1, var (9+1+1+9)/4=5, std=sqrt5=2.2360679.
    // n=1 -> thr 1.7639320 keeps {4,2}; n=0.5 -> thr 2.8819660 keeps {4}.
    {
        auto * s = sops->init_top_n_sigma(1.0f);
        std::vector<fusion_token_data> data = {{0, 4, 0.125f}, {1, 2, 0.125f}, {2, 0, 0.125f}, {3, -2, 0.125f}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK_NEAR(data[0].logit, 4, 1e-6);
        CHECK_NEAR(data[1].logit, 2, 1e-6);
        CHECK(data[2].logit == kNinf && data[3].logit == kNinf);
        CHECK_NEAR(data[2].p, 0.125, 1e-6); // stale p, per reference
        sops->sampler_free(s);
    }
    {
        auto * s = sops->init_top_n_sigma(0.5f);
        std::vector<fusion_token_data> data = {{0, 4, 0}, {1, 2, 0}, {2, 0, 0}, {3, -2, 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(data[1].logit == kNinf && data[0].logit == 4.0f);
        sops->sampler_free(s);
    }
    // -inf excluded from stats: valid [4,2,0] mean 2, var 8/3, std 1.6329932,
    // n=1 thr = 4-1.6329932 = 2.3670068 keeps only 4.
    {
        auto * s = sops->init_top_n_sigma(1.0f);
        std::vector<fusion_token_data> data = {{0, 4, 0}, {1, 2, 0}, {2, kNinf, 0}, {3, 0, 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(data[0].logit == 4.0f);
        CHECK(data[1].logit == kNinf && data[2].logit == kNinf && data[3].logit == kNinf);
        sops->sampler_free(s);
    }
    // Guards: n<=0 and size<=1 are no-ops.
    {
        auto * s = sops->init_top_n_sigma(0.0f);
        std::vector<fusion_token_data> data = {{0, 4, 0}, {1, -2, 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(data[1].logit == -2.0f);
        sops->sampler_free(s);
        s = sops->init_top_n_sigma(1.0f);
        std::vector<fusion_token_data> one = {{0, -5, 0}};
        fusion_token_data_array arr1{one.data(), one.size(), -1, false};
        sops->sampler_apply(s, &arr1);
        CHECK(one[0].logit == -5.0f);
        sops->sampler_free(s);
    }
}

// ---------------------------------------------------------------- mirostat
// v1 reference: s_hat from top-m sorted probs (t_i=log((i+2)/(i+1)),
// b_i=log(p_i/p_{i+1})), eps=s_hat-1,
// k = ((eps*2^mu)/(1-n_vocab^-eps))^(1/s_hat), keep int(k) clamped >=1,
// renormalize, discrete draw, mu -= eta*(-log2(p_pick)-tau).
static void test_mirostat_v1() {
    // Logits [4,3,2,1,0]: every b_i = 1; sum(t_i)=log5=1.6094379,
    // sum(t_i^2)=0.777... -> s_hat=2.0702589, eps=1.0702589.
    // tau=1.5 -> mu0=3, 2^mu=8, n_vocab=1000:
    // k = (1.0702589*8/(1-1000^-1.0702589))^(1/2.0702589) = 2.8222 -> keep 2.
    // Renormalized top-2 probs: [1/(1+e^-1), e^-1/(1+e^-1)] = [0.73105858, 0.26894142].
    const float tau = 1.5f, eta = 0.1f;
    auto * s = sops->init_mirostat(1000, 43, tau, eta, 100);
    std::mt19937 oracle(43);
    const std::vector<float> renorm2 = {0.73105858f, 0.26894142f};
    float mu = 3.0f;
    int first_selected = -1;
    for (int step = 0; step < 2; ++step) {
        // Oracle keep count for this step's mu, then the oracle draw.
        const std::vector<float> allp = softmax_float({4, 3, 2, 1, 0});
        float stb = 0, stt = 0;
        for (int i = 0; i < 4; ++i) {
            const float t = std::log((float)(i + 2) / (float)(i + 1));
            const float b = std::log(allp[i] / allp[i + 1]);
            stb += t * b;
            stt += t * t;
        }
        const float s_hat = stb / stt;
        const float eps = s_hat - 1.0f;
        const float k = std::pow((eps * std::pow(2.0f, mu)) / (1.0f - std::pow(1000.0f, -eps)), 1.0f / s_hat);
        const int keep = std::max(1, std::min(5, (int)k));
        CHECK(keep == 2);
        std::vector<float> w(allp.begin(), allp.begin() + keep);
        float wsum = 0;
        for (float v : w) wsum += v;
        for (float & v : w) v /= wsum;
        const int expected_idx = oracle_discrete(oracle, w);
        const float p_pick = w[expected_idx];
        mu = mu - eta * (-std::log2(p_pick) - tau);

        std::vector<fusion_token_data> data = {{0, 4, 0}, {1, 3, 0}, {2, 2, 0}, {3, 1, 0}, {4, 0, 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 2);
        CHECK_NEAR(arr.data[0].p, renorm2[0], 1e-5);
        CHECK_NEAR(arr.data[1].p, renorm2[1], 1e-5);
        CHECK(arr.selected == expected_idx);
        if (step == 0) first_selected = (int)arr.selected;
    }
    // Reset restores mu=2*tau and reseeds the stream: first draw repeats.
    sops->sampler_reset(s);
    {
        std::vector<fusion_token_data> data = {{0, 4, 0}, {1, 3, 0}, {2, 2, 0}, {3, 1, 0}, {4, 0, 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 2);
        CHECK(arr.selected == first_selected);
    }
    sops->sampler_free(s);
}

// v2 reference: keep sorted prefix with -log2(p) <= mu (at least 1),
// renormalize, draw, mu update as v1.
static void test_mirostat_v2() {
    // Probs [.5,.25,.125,.0625,.0625], surprises [1,2,3,4,4]; tau=1.5 ->
    // mu0=3 keeps first 3 (3 is not > 3), renormalized [4/7,2/7,1/7].
    {
        auto * s = sops->init_mirostat_v2(44, 1.5f, 0.1f);
        std::mt19937 oracle(44);
        float mu = 3.0f;
        for (int step = 0; step < 2; ++step) {
            const std::vector<float> probs = {0.5f, 0.25f, 0.125f, 0.0625f, 0.0625f};
            size_t keep = 0;
            while (keep < probs.size() && -std::log2(probs[keep]) <= mu) ++keep;
            if (keep == 0) keep = 1;
            std::vector<float> w(probs.begin(), probs.begin() + (ptrdiff_t)keep);
            float wsum = 0;
            for (float v : w) wsum += v;
            for (float & v : w) v /= wsum;
            const int expected_idx = oracle_discrete(oracle, w);
            mu = mu - 0.1f * (-std::log2(w[expected_idx]) - 1.5f);

            std::vector<fusion_token_data> data;
            for (int i = 0; i < 5; ++i) data.push_back({i, std::log(probs[static_cast<size_t>(i)]), 0.0f});
            fusion_token_data_array arr{data.data(), data.size(), -1, false};
            sops->sampler_apply(s, &arr);
            CHECK(arr.size == keep);
            if (step == 0) {
                CHECK(arr.size == 3);
                CHECK_NEAR(arr.data[0].p, 4.0 / 7.0, 1e-5);
                CHECK_NEAR(arr.data[1].p, 2.0 / 7.0, 1e-5);
                CHECK_NEAR(arr.data[2].p, 1.0 / 7.0, 1e-5);
            }
            CHECK(arr.selected == expected_idx);
        }
        sops->sampler_free(s);
    }
    // Every surprise > mu (mu0=0.2, top surprise 1): keep exactly the top
    // token; its renormalized p is 1, so the draw is forced.
    {
        auto * s = sops->init_mirostat_v2(45, 0.1f, 0.1f);
        std::vector<fusion_token_data> data = {{0, std::log(0.5f), 0}, {1, std::log(0.25f), 0},
                                               {2, std::log(0.125f), 0}, {3, std::log(0.125f), 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 1);
        CHECK(arr.selected == 0);
        CHECK_NEAR(data[0].p, 1.0, 1e-6);
        sops->sampler_free(s);
    }
}

// --------------------------------------------------------------- adaptive-p
// Reference: adapted = clamp(2*target - weighted/total); d=|(p-adapted)/0.3|;
// logit' = 5 - 10 d^2/(1+d); softmax; draw; accept() folds the ORIGINAL
// prob of the picked token into the EMA. Init EMA = target/(1-decay) over
// 1/(1-decay) with decay clamped to [0,0.99], so adapted starts at target.
static std::vector<float> adaptive_expected(const std::vector<float> & probs, float adapted) {
    std::vector<float> logits(probs.size());
    for (size_t i = 0; i < probs.size(); ++i) {
        const float d = std::abs((probs[i] - adapted) * (1.0f / 0.3f));
        logits[i] = 5.0f - 10.0f * d * d / (1.0f + d);
    }
    return softmax_float(logits);
}

static void test_adaptive_p() {
    const std::vector<float> probs = {0.5f, 0.25f, 0.125f, 0.125f};
    // decay 0, target .25: adapted=.25. d=[.8333,0,.4167,.4167];
    // logits'=[1.21212121, 5, 3.77450980, 3.77450980];
    // softmax=[0.01406546, 0.62116776, 0.18238339, 0.18238339].
    {
        auto * s = sops->init_adaptive_p(0.25f, 0.0f, 11);
        std::mt19937 oracle(11);
        const std::vector<float> expect1 = {0.01406546f, 0.62116776f, 0.18238339f, 0.18238339f};
        const int expected1 = oracle_discrete(oracle, expect1);
        std::vector<fusion_token_data> data;
        for (int i = 0; i < 4; ++i) data.push_back({20 + i, std::log(probs[static_cast<size_t>(i)]), 0.0f});
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        for (int i = 0; i < 4; ++i) CHECK_NEAR(data[static_cast<size_t>(i)].p, expect1[static_cast<size_t>(i)], 1e-5);
        CHECK(arr.selected == expected1);
        CHECK_NEAR(data[0].logit, 1.21212121, 1e-5);
        CHECK_NEAR(data[1].logit, 5.0, 1e-6);

        // Accept: decay 0 -> weighted = original p of the pick, total 1,
        // adapted2 = clamp(0.5 - p_pick, 0, 1).
        const fusion_token picked = data[static_cast<size_t>(arr.selected)].id;
        const float p_pick = probs[static_cast<size_t>(picked - 20)];
        sops->sampler_accept(s, picked);
        const float adapted2 = std::clamp(0.5f - p_pick, 0.0f, 1.0f);
        const std::vector<float> expect2 = adaptive_expected(probs, adapted2);
        const int expected2 = oracle_discrete(oracle, expect2);
        for (int i = 0; i < 4; ++i) data[static_cast<size_t>(i)].logit = std::log(probs[static_cast<size_t>(i)]);
        fusion_token_data_array arr2{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr2);
        for (int i = 0; i < 4; ++i) CHECK_NEAR(data[static_cast<size_t>(i)].p, expect2[static_cast<size_t>(i)], 1e-5);
        CHECK(arr2.selected == expected2);
        sops->sampler_free(s);
    }
    // Negative target: logits untouched, draw over the original probs.
    {
        auto * s = sops->init_adaptive_p(-0.5f, 0.5f, 12);
        std::mt19937 oracle(12);
        const int expected = oracle_discrete(oracle, probs);
        std::vector<fusion_token_data> data;
        for (int i = 0; i < 4; ++i) data.push_back({20 + i, std::log(probs[static_cast<size_t>(i)]), 0.0f});
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(data[static_cast<size_t>(i)].p, probs[static_cast<size_t>(i)], 1e-5);
            CHECK_NEAR(data[static_cast<size_t>(i)].logit, std::log(probs[static_cast<size_t>(i)]), 1e-6);
        }
        CHECK(arr.selected == expected);
        sops->sampler_free(s);
    }
    // Decay 5 clamps to 0.99: init weighted=25,total=100 (ratio .25).
    // After one accept of p_pick: weighted=p_pick+0.99*25, total=100,
    // adapted2 = 0.5 - (p_pick+24.75)/100. Unclamped decay would differ.
    {
        auto * s = sops->init_adaptive_p(0.25f, 5.0f, 13);
        std::mt19937 oracle(13);
        const std::vector<float> expect1 = adaptive_expected(probs, 0.25f);
        const int expected1 = oracle_discrete(oracle, expect1);
        std::vector<fusion_token_data> data;
        for (int i = 0; i < 4; ++i) data.push_back({20 + i, std::log(probs[static_cast<size_t>(i)]), 0.0f});
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        CHECK(arr.selected == expected1);
        const fusion_token picked = data[static_cast<size_t>(arr.selected)].id;
        const float p_pick = probs[static_cast<size_t>(picked - 20)];
        sops->sampler_accept(s, picked);
        const float adapted2 = std::clamp(0.5f - (p_pick + 24.75f) / 100.0f, 0.0f, 1.0f);
        const std::vector<float> expect2 = adaptive_expected(probs, adapted2);
        for (int i = 0; i < 4; ++i) data[static_cast<size_t>(i)].logit = std::log(probs[static_cast<size_t>(i)]);
        fusion_token_data_array arr2{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr2);
        for (int i = 0; i < 4; ++i) CHECK_NEAR(data[static_cast<size_t>(i)].p, expect2[static_cast<size_t>(i)], 1e-5);
        sops->sampler_free(s);
    }
    // Reset restores the EMA and reseeds: the first step repeats exactly.
    {
        auto * s = sops->init_adaptive_p(0.25f, 0.0f, 11);
        std::vector<fusion_token_data> data;
        for (int i = 0; i < 4; ++i) data.push_back({20 + i, std::log(probs[static_cast<size_t>(i)]), 0.0f});
        fusion_token_data_array arr{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr);
        const int64_t first = arr.selected;
        sops->sampler_accept(s, data[static_cast<size_t>(arr.selected)].id);
        for (auto & d : data) d.logit = std::log(probs[static_cast<size_t>(d.id - 20)]);
        fusion_token_data_array arr2{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr2);
        sops->sampler_reset(s);
        for (auto & d : data) d.logit = std::log(probs[static_cast<size_t>(d.id - 20)]);
        fusion_token_data_array arr3{data.data(), data.size(), -1, false};
        sops->sampler_apply(s, &arr3);
        CHECK(arr3.selected == first);
        CHECK_NEAR(data[0].p, 0.01406546, 1e-5);
        sops->sampler_free(s);
    }
}

// --------------------------------------------------------------------- dry
// Reference steps: (1) backward breaker scan limits rep_limit; (2) reverse
// Z counts over the last-N window clamped to rep_limit; (3) continuation
// token of each repeat (len >= allowed) keeps its max repeat; (4) penalty
// multiplier * base^(maxrep-allowed), exponent overflow-clamped, skipped
// for single-token breaker heads. Repeat counts below were derived by
// hand-running steps 1-3 (rat(i) = i-th token from the end).
static fusion_core_sampler * make_dry(const fusion_vocab * vocab, float mult, float base, int32_t allowed,
                                      int32_t last_n, const char ** breakers, size_t n_breakers,
                                      std::initializer_list<fusion_token> history) {
    auto * s = sops->init_dry(vocab, mult, base, allowed, last_n, breakers, n_breakers);
    for (fusion_token t : history) sops->sampler_accept(s, t);
    return s;
}

static void dry_expect(fusion_core_sampler * s, std::initializer_list<fusion_token> cand_ids,
                       std::initializer_list<float> expect_logits) {
    std::vector<fusion_token_data> data;
    for (fusion_token id : cand_ids) data.push_back({id, 10.0f, 0.0f});
    fusion_token_data_array arr{data.data(), data.size(), -1, true};
    sops->sampler_apply(s, &arr);
    size_t i = 0;
    for (float e : expect_logits) {
        CHECK_NEAR(data[i].logit, e, 1e-4);
        ++i;
    }
    sops->sampler_free(s);
}

static void test_dry() {
    // H=[1,2,3,1,2]: repeat counts [0,2,0,0,0]; continuation of the len-2
    // repeat is token 3 -> maxrep{3:2}. allowed=1: pen=2*2^(2-1)=4.
    dry_expect(make_dry(nullptr, 2.0f, 2.0f, 1, 100, nullptr, 0, {1, 2, 3, 1, 2}), {0, 1, 2, 3},
               {10, 10, 10, 6});
    // allowed=2 (equality): repeat_len 2 >= 2 still penalizes, exp 0: pen=2.
    dry_expect(make_dry(nullptr, 2.0f, 2.0f, 2, 100, nullptr, 0, {1, 2, 3, 1, 2}), {0, 1, 2, 3},
               {10, 10, 10, 8});
    // H=[0,1,2,0,1,2,0,1]: counts [0,2,0,0,5,0,0,0]; maxrep{2:5};
    // allowed=2: pen=1.5*1.5^3=5.0625. Input sorted=true -> apply clears it.
    {
        auto * s = make_dry(nullptr, 1.5f, 1.5f, 2, 100, nullptr, 0, {0, 1, 2, 0, 1, 2, 0, 1});
        std::vector<fusion_token_data> data = {{0, 10, 0}, {1, 10, 0}, {2, 10, 0}, {3, 10, 0}};
        fusion_token_data_array arr{data.data(), data.size(), -1, true};
        sops->sampler_apply(s, &arr);
        CHECK(!arr.sorted);
        CHECK_NEAR(data[2].logit, 10 - 5.0625, 1e-4);
        sops->sampler_free(s);
    }
    // Same history, last_n=4: window [1,2,0,1] has no repeat >= 2 -> none.
    dry_expect(make_dry(nullptr, 1.5f, 1.5f, 2, 4, nullptr, 0, {0, 1, 2, 0, 1, 2, 0, 1}), {0, 1, 2},
               {10, 10, 10});
    // H=[0,1,0,1,0,1]: counts [0,2,0,4,0,0]; maxrep{0:4}; allowed=2:
    // pen=2*3^2=18 -> logit 10-18=-8.
    dry_expect(make_dry(nullptr, 2.0f, 3.0f, 2, 100, nullptr, 0, {0, 1, 0, 1, 0, 1}), {0, 1, 2},
               {-8, 10, 10});
    // Disabled forms are no-ops: multiplier 0, base < 1, last_n 0.
    dry_expect(make_dry(nullptr, 0.0f, 2.0f, 1, 100, nullptr, 0, {1, 2, 3, 1, 2}), {3}, {10});
    dry_expect(make_dry(nullptr, 2.0f, 0.5f, 1, 100, nullptr, 0, {1, 2, 3, 1, 2}), {3}, {10});
    dry_expect(make_dry(nullptr, 2.0f, 2.0f, 1, 0, nullptr, 0, {1, 2, 3, 1, 2}), {3}, {10});
}

static void test_dry_breakers() {
    // Tiny vocab: 0=<unk> 1=a 2=b 3=ab 4=</s> 5=','.
    quant::VocabConfig cfg;
    cfg.type = quant::VocabType::Bpe;
    cfg.pre_type = quant::PreType::Default;
    cfg.tokens = {{"<unk>", 0.0f, quant::TokenAttr::Unknown},
                  {"a", 0.0f, quant::TokenAttr::Normal},
                  {"b", 0.0f, quant::TokenAttr::Normal},
                  {"ab", 0.0f, quant::TokenAttr::Normal},
                  {"</s>", 0.0f, quant::TokenAttr::Control},
                  {",", 0.0f, quant::TokenAttr::Normal}};
    cfg.merges = {"a b"};
    cfg.unk_id = 0;
    cfg.eos_id = 4;
    quant::Vocab vocab(cfg);
    const fusion_vocab * wv = fusion_core_seam_wrap_vocab(&vocab);

    // Breaker ",": token 5's piece contains ",", so its processed tail is
    // empty (single-token breaker). H=[5,0,1,5,0,1]: step1 finds 5 at
    // rat(2) -> rep_limit 2; step3 maxrep{5:2}; step4 exempts token 5.
    // Control (no breakers): maxrep{5:3}, pen = 2*2^(3-1) = 8.
    {
        const char * brs[] = {","};
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, brs, 1, {5, 0, 1, 5, 0, 1}), {0, 1, 5}, {10, 10, 10});
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, nullptr, 0, {5, 0, 1, 5, 0, 1}), {0, 1, 5}, {10, 10, 2});
    }
    // Breaker "ab": token 3 contains it (tail []); token 1 ("a") is a
    // prefix match with tail tokenize("b")=[2]. H=[0,0,1,2,1,2] ends in
    // a,b: step1 matches head 1 at rat(1) with tail [2]==rat(0) ->
    // rep_limit 0 < allowed 1 -> no penalties at all.
    // Control: counts [0,0,0,2,0,0], maxrep{1:2}, pen = 2*2^(2-1) = 4.
    {
        const char * brs[] = {"ab"};
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, brs, 1, {0, 0, 1, 2, 1, 2}), {0, 1, 2, 3}, {10, 10, 10, 10});
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, nullptr, 0, {0, 0, 1, 2, 1, 2}), {0, 1, 2, 3}, {10, 6, 10, 10});
    }
}

int main() {
    sops = fusion_core_seam_sampler_ops();
    if (!sops) {
        std::printf("no sampler ops\n");
        return 1;
    }
    test_temp_ext();
    test_xtc();
    test_top_n_sigma();
    test_mirostat_v1();
    test_mirostat_v2();
    test_adaptive_p();
    test_dry();
    test_dry_breakers();
    if (failures == 0) {
        std::printf("test_fusion_sampler_numerics: ALL OK\n");
        return 0;
    }
    std::printf("test_fusion_sampler_numerics: %d failure(s)\n", failures);
    return 1;
}
