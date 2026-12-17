// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored numeric test. Pins the
// sampler-remainder leaves against the pinned reference CPU apply logic
// @4f96610 (src/llama-sampler.cpp: llama_sampler_min_p_apply,
// llama_sampler_typical_apply, llama_sampler_infill_apply,
// llama_sampler_dry_apply + llama_sampler_init_dry breaker processing,
// llama_sampler_temp_ext_apply, llama_sampler_dist init/reset and
// get_rng_seed). Expected values are derived in the per-case comments
// from those formulas. This test deliberately drives sampler leaves
// only: no grammar cases (test_fusion_seams is never run for this).
//
// Bounds asserted as bounds, not as verified numerics: the temp-ext
// graph-backend variant has no execution path in this seam (the ops
// table carries only the CPU candidate-array apply), so only the
// dyn-temp formula shared with the CPU leaf is pinned here, on inputs
// where the graph clamp is inactive; graph-only divergences (prob
// clamp at 1e-10, log(0)*exponent at entropy 0, division by a zero
// dyn_temp) are documented in fusion_core_seam_bindings.cpp. The
// resolved value of FUSION_DEFAULT_SEED is intentionally
// non-reproducible (random_device when it has entropy, else the
// system_clock count, exactly as upstream get_rng_seed); only the raw
// seed retention and fixed-seed replay are pinned numerically.
#undef NDEBUG
#include "fusion/common/fusion_core_seam_bindings.h"
#include "quant/vocab.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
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
#define CHECK_NEAR(a, b, tol)                                                                                \
    do {                                                                                                     \
        const double va_ = (a), vb_ = (b);                                                                   \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                                                              \
            std::printf("FAIL %s:%d: %s=%.9g != %s=%.9g (tol %.3g)\n", __FILE__, __LINE__, #a, va_, #b, vb_, \
                        (double) (tol));                                                                     \
            ++failures;                                                                                      \
        }                                                                                                    \
    } while (0)

static const float kNinf = -std::numeric_limits<float>::infinity();
static const fusion_core_sampler_ops * sops = nullptr;

// ------------------------------------------------------------------ min-p
// Pinned: threshold on logits, min_logit = max_logit + log(p). Unsorted
// input keeps, in original order, every logit >= min_logit when that
// count is >= min_keep (no sort, no prob recompute, size shrinks);
// otherwise sort descending and truncate at the first index >=
// min_keep whose logit is below min_logit (first token always kept).
static void test_min_p() {
    // Unsorted success: probs [.5,.25,.125,.075,.05] on ids shuffled
    // [12,10,14,11,13], p=0.2 -> min_logit = log(.5)+log(.2) = log(.1).
    // Kept in input order: 12(.125), 10(.5), 11(.25); size 3, still
    // unsorted, sentinel p=0.31 untouched (no softmax recomputation).
    {
        auto * s = sops->init_min_p(0.2f, 1);
        std::vector<fusion_token_data> data = { { 12, std::log(0.125f), 0.31f },
                                                { 10, std::log(0.5f), 0.31f },
                                                { 14, std::log(0.05f), 0.31f },
                                                { 11, std::log(0.25f), 0.31f },
                                                { 13, std::log(0.075f), 0.31f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 3);
        CHECK(!arr.sorted);
        CHECK(data[0].id == 12 && data[1].id == 10 && data[2].id == 11);
        CHECK_NEAR(data[0].p, 0.31, 1e-6);  // stale p preserved, per pinned form
        CHECK_NEAR(data[0].logit, std::log(0.125f), 1e-6);
        sops->sampler_free(s);
    }
    // Unsorted filter (3 kept) below min_keep=4 -> sorted fallback:
    // desc [.5,.25,.125,.075,.05], min_logit log(.1); first index>=4
    // below threshold is i=4 -> size 4, sorted flag set.
    {
        auto * s = sops->init_min_p(0.2f, 4);
        std::vector<fusion_token_data> data = { { 12, std::log(0.125f), 0.0f },
                                                { 10, std::log(0.5f), 0.0f },
                                                { 14, std::log(0.05f), 0.0f },
                                                { 11, std::log(0.25f), 0.0f },
                                                { 13, std::log(0.075f), 0.0f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 4);
        CHECK(arr.sorted);
        CHECK(data[0].id == 10 && data[1].id == 11 && data[2].id == 12 && data[3].id == 13);
        sops->sampler_free(s);
    }
    // Sorted input skips the unsorted pass: p=0.3, min_logit =
    // log(.5*.3) = log(.15): keep [.5,.25], break at .125 (i=2 >= 1).
    {
        auto * s = sops->init_min_p(0.3f, 1);
        std::vector<fusion_token_data> data = { { 10, std::log(0.5f), 0.0f },
                                                { 11, std::log(0.25f), 0.0f },
                                                { 12, std::log(0.125f), 0.0f },
                                                { 13, std::log(0.075f), 0.0f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, true };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 2);
        CHECK(data[0].id == 10 && data[1].id == 11);
        sops->sampler_free(s);
    }
    // Equality boundary: logit exactly max_logit + logf(p) is kept (>=).
    // max logit 0.0, second logit logf(0.2) computed identically.
    {
        auto * s = sops->init_min_p(0.2f, 1);
        std::vector<fusion_token_data> data = { { 30, 0.0f, 0.0f },
                                                { 31, (float) std::log(0.2), 0.0f },
                                                { 32, -3.0f, 0.0f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 2);
        CHECK(data[1].id == 31);
        sops->sampler_free(s);
    }
    // min_keep=0 with p>1: log(p)>0 so the unsorted filter is empty and
    // the fallback keeps exactly the first (max) token.
    {
        auto * s = sops->init_min_p(1.5f, 0);
        std::vector<fusion_token_data> data = { { 40, 1.0f, 0.0f }, { 41, 3.0f, 0.0f }, { 42, 2.0f, 0.0f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 1);
        CHECK(data[0].id == 41 && arr.sorted);
        sops->sampler_free(s);
    }
    // Guard p<=0: untouched order, size, logits, sentinel p, sorted flag.
    {
        auto * s = sops->init_min_p(0.0f, 1);
        std::vector<fusion_token_data> data = { { 50, -1.0f, 0.31f }, { 51, 2.0f, 0.31f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 2 && !arr.sorted);
        CHECK(data[0].id == 50 && data[1].logit == 2.0f);
        CHECK_NEAR(data[0].p, 0.31, 1e-6);
        sops->sampler_free(s);
    }
}

// ---------------------------------------------------------------- typical
// Pinned: float softmax (logit-sorted), H = -sum(p log p), score =
// |-log(p) - H|, cumulative cut first crossing p past min_keep
// (min_keep==0 cuts at the first crossing), size shrinks in score
// order, p>=1 is a pre-softmax no-op.
// Probs [.5,.3,.15,.05]: H = 1.1421200430; -log p = [.6931472, 1.2039728,
// 1.8971200, 2.9957323]; scores = [.4489729, .0618528, .7549999,
// 1.8536122]. Score order: .3, .5, .15, .05. (The rejected
// |p - exp(-H)| order would be .3, .15, .5, .05 since exp(-H)=0.3191417
// gives distances [.1808583, .0191417, .1691417, .2691417].)
static std::vector<fusion_token_data> typical_data() {
    // Shuffled ids: 60->.05, 61->.5, 62->.15, 63->.3.
    return { { 60, std::log(0.05f), 0.31f },
             { 61, std::log(0.5f), 0.31f },
             { 62, std::log(0.15f), 0.31f },
             { 63, std::log(0.3f), 0.31f } };
}

static void test_typical() {
    // p=0.9, min_keep=1: cum in score order .3, .8, .95 -> cut after
    // the third (.15): ids [63, 61, 62], size 3, sorted cleared,
    // probs recomputed by the pinned float softmax (~input probs).
    {
        auto * s = sops->init_typical(0.9f, 1);
        auto data = typical_data();
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 3);
        CHECK(!arr.sorted);
        CHECK(data[0].id == 63 && data[1].id == 61 && data[2].id == 62);
        CHECK_NEAR(data[0].p, 0.3, 1e-5);
        CHECK_NEAR(data[1].p, 0.5, 1e-5);
        CHECK_NEAR(data[2].p, 0.15, 1e-5);
        sops->sampler_free(s);
    }
    // p=0.35, min_keep=3: cum .3 (no), .8 crosses at i=1 but 1 < 3-1 so
    // no cut; i=2 cum .95 crosses and 2 >= 2 -> keep 3.
    {
        auto * s = sops->init_typical(0.35f, 3);
        auto data = typical_data();
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 3);
        CHECK(data[0].id == 63 && data[1].id == 61 && data[2].id == 62);
        sops->sampler_free(s);
    }
    // p=0.35, min_keep=0: first crossing cuts immediately -> keep 2.
    {
        auto * s = sops->init_typical(0.35f, 0);
        auto data = typical_data();
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 2);
        CHECK(data[0].id == 63 && data[1].id == 61);
        sops->sampler_free(s);
    }
    // Guard p>=1: no softmax, no reorder, sentinel p and flags intact.
    {
        auto * s = sops->init_typical(1.0f, 1);
        auto data = typical_data();
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 4 && !arr.sorted);
        CHECK(data[0].id == 60 && data[1].id == 61);
        CHECK_NEAR(data[0].p, 0.31, 1e-6);
        sops->sampler_free(s);
    }
}

// ------------------------------------------------------------------ infill
// Tiny BPE vocab for the cases below is built per-test. Pinned steps:
// (a) 3*p_eog*size > p_txt -> EOG-only renormalized; (b) prefix merge;
// (c) 0.2 non-EOG pass; (d) no surviving non-EOG -> single EOT logit 1;
// (e) renormalize, 1/(n_non_eog+1) pass, renormalize.
static quant::Vocab make_infill_vocab() {
    quant::VocabConfig cfg;
    cfg.type = quant::VocabType::Bpe;
    cfg.pre_type = quant::PreType::Default;
    cfg.tokens = { { "<unk>", 0.0f, quant::TokenAttr::Unknown },    // 0
                   { "a", 0.0f, quant::TokenAttr::Normal },         // 1
                   { "ab", 0.0f, quant::TokenAttr::Normal },        // 2
                   { "abc", 0.0f, quant::TokenAttr::Normal },       // 3
                   { "b", 0.0f, quant::TokenAttr::Normal },         // 4
                   { "c", 0.0f, quant::TokenAttr::Normal },         // 5
                   { "</s>", 0.0f, quant::TokenAttr::Control },     // 6 (eos)
                   { "<eot>", 0.0f, quant::TokenAttr::Control } };  // 7 (eot)
    cfg.unk_id = 0;
    cfg.eos_id = 6;
    cfg.eot_id = 7;
    return quant::Vocab(cfg);
}

static void test_infill() {
    quant::Vocab vocab = make_infill_vocab();
    const fusion_vocab * wv = fusion_core_seam_wrap_vocab(&vocab);

    // EOG branch: probs eog .6, txt .2/.1/.1 (size 4): p_txt=.4,
    // 3*.6*4=7.2 > .4 -> keep only the EOG token renormalized to 1.
    {
        auto * s = sops->init_infill(wv);
        std::vector<fusion_token_data> data = { { 1, std::log(0.2f), 0.0f },
                                                { 6, std::log(0.6f), 0.0f },
                                                { 4, std::log(0.1f), 0.0f },
                                                { 5, std::log(0.1f), 0.0f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 1);
        CHECK(data[0].id == 6);
        CHECK_NEAR(data[0].p, 1.0, 1e-6);
        sops->sampler_free(s);
    }
    // Merge + thresholds. Sorted probs: abc .32, ab .26, a .20, b .10,
    // c .10, eog .02 (size 6): p_txt=.98, 3*.02*6=.36 <= .98 (normal
    // path). Prefix merges (piece a < ab < abc): ab merges into abc
    // (.32+.26=.58), a merges into abc (.58+.20=.78); ab/a zeroed.
    // 0.2 pass keeps abc (.78) and the EOG (.02, always kept):
    // n_non_eog=1, p_sum=.80 -> [.975, .025]. Second pass thold=1/2:
    // both survive, p_sum=1. Final [abc .975, eog .025], size 2.
    {
        auto * s = sops->init_infill(wv);
        std::vector<fusion_token_data> data = { { 6, std::log(0.02f), 0.0f }, { 2, std::log(0.26f), 0.0f },
                                                { 3, std::log(0.32f), 0.0f }, { 1, std::log(0.20f), 0.0f },
                                                { 5, std::log(0.10f), 0.0f }, { 4, std::log(0.10f), 0.0f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 2);
        CHECK(data[0].id == 3 && data[1].id == 6);
        CHECK_NEAR(data[0].p, 0.975, 1e-5);
        CHECK_NEAR(data[1].p, 0.025, 1e-5);
        CHECK_NEAR(data[0].logit, std::log(0.32f), 1e-6);  // survivor logit unchanged
        sops->sampler_free(s);
    }
    // No surviving non-EOG. Dedicated vocab with merge-free pieces
    // a,b,c,d,e. Probs eog=.04 + five txt at .192 = 1. Pre-check:
    // p_txt=.96, 3*p_eog*size = 3*.04*6 = .72 <= .96 (normal path;
    // .72 would exceed p_txt only when size > p_txt/(3*p_eog)). No
    // piece is a prefix of another. 0.2 pass drops all five non-EOG
    // tokens (.192 < .2); only the EOG token remains; n_non_eog==0 ->
    // single EOT token id, logit 1. p keeps the surviving head's
    // (EOG's) renormalized prob: with only EOG left in the candidate
    // set passed INTO the 0.2 pass... note the renormalized p is not
    // recomputed; upstream returns with p unchanged from whatever
    // preceded the filter. We assert only id + logit + size, which are
    // pinned; p at this point is whatever the EOG token carried after
    // softmax scaling (EOG-branch renormalization is NOT applied on
    // this path).
    {
        quant::VocabConfig cfg;
        cfg.type = quant::VocabType::Bpe;
        cfg.tokens = { { "<unk>", 0.0f, quant::TokenAttr::Unknown }, { "a", 0.0f, quant::TokenAttr::Normal },
                       { "b", 0.0f, quant::TokenAttr::Normal },      { "c", 0.0f, quant::TokenAttr::Normal },
                       { "d", 0.0f, quant::TokenAttr::Normal },      { "e", 0.0f, quant::TokenAttr::Normal },
                       { "</s>", 0.0f, quant::TokenAttr::Control },     // eos=6
                       { "<eot>", 0.0f, quant::TokenAttr::Control } };  // eot=7
        cfg.unk_id = 0;
        cfg.eos_id = 6;
        cfg.eot_id = 7;
        quant::Vocab vocab2(cfg);
        auto * s = sops->init_infill(fusion_core_seam_wrap_vocab(&vocab2));
        std::vector<fusion_token_data> data;
        for (int id = 1; id <= 5; ++id)
            data.push_back({ id, std::log(0.192f), 0.0f });
        data.push_back({ 6, std::log(0.04f), 0.0f });
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 1);
        CHECK(data[0].id == 7);  // token_eot, not eos (6)
        CHECK_NEAR(data[0].logit, 1.0, 1e-6);
        sops->sampler_free(s);
    }
    // No vocab: documented no-op bound (upstream requires a vocab).
    {
        auto * s = sops->init_infill(nullptr);
        std::vector<fusion_token_data> data = { { 1, 1.0f, 0.31f }, { 2, -1.0f, 0.31f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 2 && data[0].id == 1);
        CHECK_NEAR(data[0].p, 0.31, 1e-6);
        sops->sampler_free(s);
    }
}

// --------------------------------------------------------------------- dry
// Shared hand derivation for the single-token-breaker pattern
// H=[X,A,B,X,A,B], allowed=1, mult=2, base=2 (pinned steps 1-4):
// control (no breakers): rep_limit=6, reverse-Z counts
// [0,0,3,0,0,0], maxrep{X:3}, pen = 2*2^(3-1) = 8 -> X logit 10-8=2.
// With X a single-token breaker (empty tail): step 1 finds X at rat(2)
// with seq_len 0 -> rep_limit=2, counts clamp to [0,0,2,0,0,0],
// maxrep{X:2}, but step 4 exempts single-token breaker heads -> 10.
static fusion_core_sampler * make_dry(const fusion_vocab * vocab,
                                      float mult,
                                      float base,
                                      int32_t allowed,
                                      int32_t last_n,
                                      const char ** breakers,
                                      size_t n_breakers,
                                      std::initializer_list<fusion_token> history) {
    auto * s = sops->init_dry(vocab, mult, base, allowed, last_n, breakers, n_breakers);
    for (fusion_token t : history)
        sops->sampler_accept(s, t);
    return s;
}

static void dry_expect(fusion_core_sampler * s,
                       std::initializer_list<fusion_token> cand_ids,
                       std::initializer_list<float> expect_logits) {
    std::vector<fusion_token_data> data;
    for (fusion_token id : cand_ids)
        data.push_back({ id, 10.0f, 0.0f });
    fusion_token_data_array arr{ data.data(), data.size(), -1, true };
    sops->sampler_apply(s, &arr);
    size_t i = 0;
    for (float e : expect_logits) {
        CHECK_NEAR(data[i].logit, e, 1e-4);
        ++i;
    }
    sops->sampler_free(s);
}

// H=[X,A,B,X,A,B] for the given X,A,B ids (see derivation above).
static void dry_pattern_case(const fusion_vocab * wv,
                             fusion_token x,
                             fusion_token a,
                             fusion_token b,
                             const char ** breakers,
                             size_t n_breakers) {
    dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, breakers, n_breakers, { x, a, b, x, a, b }), { x, a, b },
               { 2, 10, 10 });
}

static quant::Vocab make_bpe_vocab(std::vector<quant::TokenData> tokens) {
    quant::VocabConfig cfg;
    cfg.type = quant::VocabType::Bpe;
    cfg.pre_type = quant::PreType::Default;
    cfg.tokens = std::move(tokens);
    cfg.unk_id = 0;
    cfg.eos_id = static_cast<quant::TokenId>(cfg.tokens.size()) - 1;
    return quant::Vocab(cfg);
}

static void test_dry_exotic() {
    // ---- 40-char truncation -------------------------------------------
    // Breaker is 40*'a' + 10*'b' (50 chars); init truncates to the
    // first 40 chars (40*'a'). Token X (id 1) is exactly 40*'a', so its
    // detokenized word contains the truncated breaker -> (X,[]) single
    // breaker -> exempt (logit 10). Without truncation the 50-char
    // breaker would leave X a prefix head with tail tokenize(10*'b')
    // (non-empty), not exempt. Control (no breakers) gives the
    // pattern penalty 2 on X.
    {
        const std::string long_a(40, 'a');
        quant::Vocab vocab = make_bpe_vocab({ { "<unk>", 0.0f, quant::TokenAttr::Unknown },
                                              { long_a, 0.0f, quant::TokenAttr::Normal },  // 1 = X
                                              { "a", 0.0f, quant::TokenAttr::Normal },     // 2
                                              { "b", 0.0f, quant::TokenAttr::Normal },     // 3 = A
                                              { "c", 0.0f, quant::TokenAttr::Normal },     // 4 = B
                                              { "</s>", 0.0f, quant::TokenAttr::Control } });
        const fusion_vocab * wv = fusion_core_seam_wrap_vocab(&vocab);
        const std::string breaker = std::string(40, 'a') + std::string(10, 'b');
        const char * brs[] = { breaker.c_str() };
        dry_pattern_case(wv, 1, 3, 4, nullptr, 0);  // control: X -> 2
        // With truncated breaker: X exempt.
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, brs, 1, { 1, 3, 4, 1, 3, 4 }), { 1, 3, 4 }, { 10, 10, 10 });
    }
    // ---- 64-breaker cap ------------------------------------------------
    // Distinct breakers are inserted into the seen set; processing
    // stops (break) when the seen size exceeds 64, so the 65th distinct
    // breaker is never processed. Fillers "?0".."?63" match no vocab
    // word (no '?' in any piece) and contribute nothing.
    {
        quant::Vocab vocab = make_bpe_vocab({ { "<unk>", 0.0f, quant::TokenAttr::Unknown },
                                              { ",", 0.0f, quant::TokenAttr::Normal },  // 1 = X
                                              { "b", 0.0f, quant::TokenAttr::Normal },  // 2 = A
                                              { "c", 0.0f, quant::TokenAttr::Normal },  // 3 = B
                                              { "</s>", 0.0f, quant::TokenAttr::Control } });
        const fusion_vocab * wv = fusion_core_seam_wrap_vocab(&vocab);
        dry_pattern_case(wv, 1, 2, 3, nullptr, 0);  // control: X -> 2
        // 63 fillers + "," = 64 distinct: "," processed -> X exempt.
        {
            std::vector<std::string> storage;
            for (int i = 0; i < 63; ++i)
                storage.push_back("?" + std::to_string(i));
            storage.push_back(",");
            std::vector<const char *> brs;
            for (auto & st : storage)
                brs.push_back(st.c_str());
            dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, brs.data(), brs.size(), { 1, 2, 3, 1, 2, 3 }), { 1, 2, 3 },
                       { 10, 10, 10 });
        }
        // 64 fillers + "," = 65th distinct: break before processing ->
        // X penalized exactly as control (logit 2).
        {
            std::vector<std::string> storage;
            for (int i = 0; i < 64; ++i)
                storage.push_back("?" + std::to_string(i));
            storage.push_back(",");
            std::vector<const char *> brs;
            for (auto & st : storage)
                brs.push_back(st.c_str());
            dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, brs.data(), brs.size(), { 1, 2, 3, 1, 2, 3 }), { 1, 2, 3 },
                       { 2, 10, 10 });
        }
    }
    // ---- 20-token tail clamp ------------------------------------------
    // Breaker S = "a" + 25*'b'. Token W="a" (id1) is a prefix head:
    // tail = tokenize(25*'b') = 25 b-tokens, clamped to the first 20.
    // History H = [W] + 25*b. Step 1 (rat: 25 b's then W at i=25):
    // tail [b]*20 matches rat(24..5) -> rep_limit = 25-20 = 5 exactly
    // (unclamped 25 would give rep_limit 0; clamp 19 would give 6).
    // Step 2 counts over reverse [b*25, W] clamped to 5:
    // [0,1,2,3,4,5,5,...,5,0]; step 3 maxrep{b:5}. Penalties (mult=2,
    // base=2): allowed=2 -> 2*2^3=16 -> b logit -6; allowed=5 -> 2*2^0
    // =2 -> 8; allowed=6 -> rep_limit 5 < 6 -> no penalties (10).
    {
        quant::Vocab vocab = make_bpe_vocab({ { "<unk>", 0.0f, quant::TokenAttr::Unknown },
                                              { "a", 0.0f, quant::TokenAttr::Normal },  // 1 = W
                                              { "b", 0.0f, quant::TokenAttr::Normal },  // 2 = b
                                              { "</s>", 0.0f, quant::TokenAttr::Control } });
        const fusion_vocab * wv = fusion_core_seam_wrap_vocab(&vocab);
        const std::string breaker = "a" + std::string(25, 'b');
        const char * brs[] = { breaker.c_str() };
        auto make_tail_dry = [&](int32_t allowed) {
            auto * s = sops->init_dry(wv, 2.0f, 2.0f, allowed, 100, brs, 1);
            sops->sampler_accept(s, 1);
            for (int i = 0; i < 25; ++i)
                sops->sampler_accept(s, 2);
            return s;
        };
        dry_expect(make_tail_dry(2), { 1, 2 }, { 10, -6 });
        dry_expect(make_tail_dry(5), { 1, 2 }, { 10, 8 });
        dry_expect(make_tail_dry(6), { 1, 2 }, { 10, 10 });
    }
    // ---- byte-piece breaker -------------------------------------------
    // SPM vocab: X (id1) is the byte token <0x61> (Byte attr); its
    // detokenized piece is the single byte 'a'. Breaker "a" is contained
    // in X's word "a" -> (X,[]) single breaker -> exempt.
    {
        quant::VocabConfig cfg;
        cfg.type = quant::VocabType::Spm;
        cfg.tokens = { { "<unk>", 0.0f, quant::TokenAttr::Unknown },
                       { "<0x61>", 0.0f, quant::TokenAttr::Byte },  // 1 = X, piece "a"
                       { "b", 0.0f, quant::TokenAttr::Normal },     // 2 = A
                       { "c", 0.0f, quant::TokenAttr::Normal },     // 3 = B
                       { "</s>", 0.0f, quant::TokenAttr::Control } };
        cfg.unk_id = 0;
        cfg.eos_id = 4;
        quant::Vocab vocab(cfg);
        const fusion_vocab * wv = fusion_core_seam_wrap_vocab(&vocab);
        dry_pattern_case(wv, 1, 2, 3, nullptr, 0);  // control: X -> 2
        const char * brs[] = { "a" };
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, brs, 1, { 1, 2, 3, 1, 2, 3 }), { 1, 2, 3 }, { 10, 10, 10 });
        // Discrimination: the stored <0xXX> placeholder is NOT what
        // breaker matching sees; breaker "<0x61>" cannot match piece "a".
        const char * raw_brs[] = { "<0x61>" };
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, raw_brs, 1, { 1, 2, 3, 1, 2, 3 }), { 1, 2, 3 }, { 2, 10, 10 });
    }
    // ---- SPM metaspace-piece breaker ----------------------------------
    // SPM token X (id1) stored as U+2581+"a"; its piece unescapes the
    // marker to " a" (add_space_prefix=false, so detokenize keeps the
    // leading space). Breaker " a" matches only through that unescape
    // (the stored text bytes are E2 96 81 61, no 0x20) -> (X,[]) exempt.
    {
        quant::VocabConfig cfg;
        cfg.type = quant::VocabType::Spm;
        cfg.add_space_prefix = false;
        const std::string sp = "\xE2\x96\x81";
        cfg.tokens = { { "<unk>", 0.0f, quant::TokenAttr::Unknown },
                       { sp + "a", 0.0f, quant::TokenAttr::Normal },  // 1 = X, piece " a"
                       { "b", 0.0f, quant::TokenAttr::Normal },       // 2 = A
                       { "c", 0.0f, quant::TokenAttr::Normal },       // 3 = B
                       { "</s>", 0.0f, quant::TokenAttr::Control } };
        cfg.unk_id = 0;
        cfg.eos_id = 4;
        quant::Vocab vocab(cfg);
        const fusion_vocab * wv = fusion_core_seam_wrap_vocab(&vocab);
        dry_pattern_case(wv, 1, 2, 3, nullptr, 0);  // control: X -> 2
        const char * brs[] = { " a" };
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, brs, 1, { 1, 2, 3, 1, 2, 3 }), { 1, 2, 3 }, { 10, 10, 10 });
        // Discrimination: matching reads the unescaped piece, not raw
        // stored U+2581 bytes; breaker U+2581+"a" cannot match " a".
        const std::string raw_breaker = sp + "a";
        const char * raw_brs[] = { raw_breaker.c_str() };
        dry_expect(make_dry(wv, 2.0f, 2.0f, 1, 100, raw_brs, 1, { 1, 2, 3, 1, 2, 3 }), { 1, 2, 3 }, { 2, 10, 10 });
    }
}

// ------------------------------------------------------------------- temp
// Pinned llama_sampler_temp_apply -> llama_sampler_temp_impl
// (@4f96610 lines 266-292, 2028-2032): temp <= 0 keeps only the FIRST
// argmax (strictly-greater scan; ties lose) and sets the rest to -inf;
// temp > 0 divides every logit. Order, size, sorted flag, and stale p
// are untouched in both branches.
static void test_temp_nonpositive() {
    // temp == 0: argmax (logit 2) kept, others -inf, sentinel p kept.
    {
        auto * s = sops->init_temp(0.0f);
        std::vector<fusion_token_data> data = { { 0, 2.0f, 0.777f }, { 1, -1.0f, 0.777f }, { 2, 0.5f, 0.777f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == 3 && !arr.sorted);
        CHECK(data[0].id == 0 && data[1].id == 1 && data[2].id == 2);
        CHECK_NEAR(data[0].logit, 2.0, 1e-6);
        CHECK(data[1].logit == kNinf && data[2].logit == kNinf);
        CHECK_NEAR(data[1].p, 0.777, 1e-6);
        sops->sampler_free(s);
    }
    // temp < 0 with an argmax tie: first max (index 1) kept; the equal
    // logit at index 2 is not strictly greater, so it is masked.
    {
        auto * s = sops->init_temp(-2.5f);
        std::vector<fusion_token_data> data = {
            { 0, -1.0f, 0.777f }, { 1, 3.0f, 0.777f }, { 2, 3.0f, 0.777f }, { 3, -5.0f, 0.777f }
        };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(data[0].logit == kNinf);
        CHECK_NEAR(data[1].logit, 3.0, 1e-6);
        CHECK(data[2].logit == kNinf && data[3].logit == kNinf);
        sops->sampler_free(s);
    }
    // temp > 0 regression: plain division, -inf stays -inf, p untouched.
    {
        auto * s = sops->init_temp(2.0f);
        std::vector<fusion_token_data> data = { { 0, 2.0f, 0.777f }, { 1, -1.0f, 0.777f }, { 2, kNinf, 0.777f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK_NEAR(data[0].logit, 1.0, 1e-6);
        CHECK_NEAR(data[1].logit, -0.5, 1e-6);
        CHECK(data[2].logit == kNinf);
        CHECK_NEAR(data[0].p, 0.777, 1e-6);
        sops->sampler_free(s);
    }
    // temp == 0, single candidate: kept unchanged.
    {
        auto * s = sops->init_temp(0.0f);
        std::vector<fusion_token_data> data = { { 7, -3.0f, 0.777f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK_NEAR(data[0].logit, -3.0, 1e-6);
        sops->sampler_free(s);
    }
    // Adjacent, already pinned via scale_temp: temp-ext delta <= 0 with
    // temp <= 0 takes the same temp_impl argmax path (no p recompute).
    {
        auto * s = sops->init_temp_ext(-1.0f, 0.0f, 1.0f);
        std::vector<fusion_token_data> data = { { 0, 2.0f, 0.777f }, { 1, -1.0f, 0.777f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK_NEAR(data[0].logit, 2.0, 1e-6);
        CHECK(data[1].logit == kNinf);
        CHECK_NEAR(data[1].p, 0.777, 1e-6);
        sops->sampler_free(s);
    }
    // Adjacent dyn_temp == 0: temp=0, delta=0.5 -> min_temp=max(0,-0.5)
    // =0, max_temp=0.5; one-hot softmax (others -inf) gives H=0, so
    // dyn = 0 + 0.5*powf(0,1) = 0 -> temp_impl(0) argmax-only, then the
    // pinned double renormalization yields p=[1,0,0].
    {
        auto * s = sops->init_temp_ext(0.0f, 0.5f, 1.0f);
        std::vector<fusion_token_data> data = { { 0, 5.0f, 0.0f }, { 1, kNinf, 0.0f }, { 2, kNinf, 0.0f } };
        fusion_token_data_array arr{ data.data(), data.size(), -1, true };
        sops->sampler_apply(s, &arr);
        CHECK_NEAR(data[0].logit, 5.0, 1e-6);
        CHECK(data[1].logit == kNinf && data[2].logit == kNinf);
        CHECK_NEAR(data[0].p, 1.0, 1e-6);
        CHECK_NEAR(data[1].p, 0.0, 1e-6);
        sops->sampler_free(s);
    }
}

// ------------------------------------------------------- temp-ext (graph
// domain) + default-seed / dist reset
static void test_temp_ext_graph_domain() {
    // Shared dyn-temp formula (CPU leaf and graph variant): probs
    // [.1,.2,.3,.4] (all >> the graph clamp 1e-10, so the clamp is
    // inactive and both paths compute the same normalized entropy):
    // H = 1.2798542258, log4 = 1.3862943611, ratio = 0.9232196723,
    // temp=1 delta=.5 exponent=1 -> dyn = .5 + 1.0*ratio = 1.4232196723.
    // Graph path then emits logits/dyn; CPU leaf scales logits by dyn
    // and renormalizes probs in double. Assert the CPU (only path this
    // seam can execute) logits equal the graph textual form on this
    // domain. Probs after scaling (same derivation as the numerics
    // test): softmax(ln(p)/dyn) in sorted order
    // [.35600061, .29084712, .21874462, .13440765].
    auto * s = sops->init_temp_ext(1.0f, 0.5f, 1.0f);
    std::vector<fusion_token_data> data = {
        { 0, std::log(0.1f), 0 }, { 1, std::log(0.2f), 0 }, { 2, std::log(0.3f), 0 }, { 3, std::log(0.4f), 0 }
    };
    fusion_token_data_array arr{ data.data(), data.size(), -1, false };
    sops->sampler_apply(s, &arr);
    const float dyn = 1.4232196723f;
    CHECK(data[0].id == 3 && data[3].id == 0);
    CHECK_NEAR(data[0].logit, std::log(0.4f) / dyn, 5e-5);
    CHECK_NEAR(data[3].logit, std::log(0.1f) / dyn, 5e-5);
    CHECK_NEAR(data[2].p, 0.21874462, 5e-5);
    sops->sampler_free(s);
}

static void test_dist_seed_paths() {
    const std::vector<float> logits = { std::log(0.4f), std::log(0.3f), std::log(0.2f), std::log(0.1f) };
    auto apply_dist = [&](fusion_core_sampler * s) {
        std::vector<fusion_token_data> data;
        for (int i = 0; i < 4; ++i)
            data.push_back({ i, logits[static_cast<size_t>(i)], 0.0f });
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        return static_cast<int>(arr.selected);
    };
    // Fixed seed: two instances replay the same first pick (the stream
    // is seeded verbatim from the non-default seed, rng_seed_from is
    // the identity there), and reset reseeds to that same stream start
    // even after advancing it (pinned dist reset).
    {
        auto * s1 = sops->init_dist(12345);
        auto * s2 = sops->init_dist(12345);
        const int first1 = apply_dist(s1);
        const int first2 = apply_dist(s2);
        CHECK(first1 >= 0 && first1 < 4);
        CHECK(first1 == first2);
        for (int i = 0; i < 20; ++i)
            (void) apply_dist(s1);
        sops->sampler_reset(s1);
        CHECK(apply_dist(s1) == first1);
        sops->sampler_free(s1);
        sops->sampler_free(s2);
    }
    // Default seed: the raw seed is retained for get_seed, resolution
    // goes through the entropy/clock source (by design not pinned to a
    // value), and apply/reset still yield a valid selection.
    {
        auto * s = sops->init_dist(FUSION_DEFAULT_SEED);
        CHECK(sops->sampler_get_seed(s) == FUSION_DEFAULT_SEED);
        const int pick = apply_dist(s);
        CHECK(pick >= 0 && pick < 4);
        sops->sampler_reset(s);
        const int pick2 = apply_dist(s);
        CHECK(pick2 >= 0 && pick2 < 4);
        sops->sampler_free(s);
    }
}

// Pinned `llama_sampler_dist_apply` size==0 sets selected=-1; the
// seam's shared size==0 guard must route Dist here without returning
// early. Other samplers are unaffected. Nothing is drawn.
static void test_dist_empty_candidates() {
    auto * s = sops->init_dist(12345);
    fusion_token_data_array arr{ nullptr, 0, 77, false };
    sops->sampler_apply(s, &arr);
    CHECK(arr.size == 0);
    CHECK(arr.selected == -1);
    sops->sampler_free(s);
}

// Pinned `llama_sampler_dist_apply` outputs captured from a scratch
// build of pinned llama.cpp @4f96610 `llama_sampler_init_dist(12345)`
// on identical inputs; original order + ids + size + probs + logits +
// selected verified. Fixed-seed replay vs pinned upstream, not just
// Fusion-internal replay. Expected values printed by pinned upstream
// `%.9g`; checked here at 1e-5. No re-sorting inside Dist.
static void test_dist_pinned_fixed_seed() {
    const uint32_t seed = 12345;
    auto apply = [&](fusion_core_sampler * s, std::vector<fusion_token_data> & data, bool sorted) {
        fusion_token_data_array arr{ data.data(), data.size(), -1, sorted };
        sops->sampler_apply(s, &arr);
        return arr;
    };
    // shuffled original-order probs id12=.125 id10=.5 id14=.05
    // id11=.25 id13=.075; size 5; ids/order/logits preserved; selected
    // index 3 (id 11); output p original probs (already summing 1).
    {
        auto * s = sops->init_dist(seed);
        std::vector<fusion_token_data> data = { { 12, std::log(0.125f), 0.31f },
                                                { 10, std::log(0.5f), 0.31f },
                                                { 14, std::log(0.05f), 0.31f },
                                                { 11, std::log(0.25f), 0.31f },
                                                { 13, std::log(0.075f), 0.31f } };
        const std::vector<float> logits_before = { data[0].logit, data[1].logit, data[2].logit, data[3].logit,
                                                   data[4].logit };
        auto arr = apply(s, data, false);
        CHECK(arr.size == 5 && !arr.sorted);
        CHECK(arr.selected == 3);
        CHECK(arr.data[arr.selected].id == 11);
        const fusion_token ids_expect[] = { 12, 10, 14, 11, 13 };
        const float p_expect[] = { 0.125f, 0.5f, 0.049999997f, 0.25f, 0.0749999955f };
        for (size_t i = 0; i < 5; ++i) {
            CHECK(arr.data[i].id == ids_expect[i]);
            CHECK_NEAR(arr.data[i].p, p_expect[i], 1e-5);
            CHECK_NEAR(arr.data[i].logit, logits_before[i], 1e-6);
        }
        sops->sampler_free(s);
    }
    // sorted descending logits ids 10 .5,11 .25,12 .125,13 .075,
    // 14 .05; selected index 3 (id 13); output renormalized p + stable
    // ids/order/logits.
    {
        auto * s = sops->init_dist(seed);
        std::vector<fusion_token_data> data = { { 10, std::log(0.5f), 0.0f },
                                                { 11, std::log(0.25f), 0.0f },
                                                { 12, std::log(0.125f), 0.0f },
                                                { 13, std::log(0.075f), 0.0f },
                                                { 14, std::log(0.05f), 0.0f } };
        auto arr = apply(s, data, true);
        CHECK(arr.size == 5 && arr.sorted);
        CHECK(arr.selected == 3);
        CHECK(arr.data[arr.selected].id == 13);
        const fusion_token ids_expect[] = { 10, 11, 12, 13, 14 };
        const float p_expect[] = { 0.5f, 0.25f, 0.125f, 0.0749999955f, 0.049999997f };
        for (size_t i = 0; i < 5; ++i) {
            CHECK(arr.data[i].id == ids_expect[i]);
            CHECK_NEAR(arr.data[i].p, p_expect[i], 1e-5);
        }
        sops->sampler_free(s);
    }
    // size 1: order/size intact; one RNG draw consumed; p forced 1;
    // selected 0. Fixed-seed replay next on a fresh pinned/Fusion
    // stream reproduces (Fusion replay tested in test_dist_seed_paths;
    // pinned size1 output captured at id42 logit ln(.7) selected id42
    // printed %.9g as -0.356674969; logit not a checked output here
    // because it is preserved, value printed by pinned harness).
    {
        auto * s = sops->init_dist(seed);
        std::vector<fusion_token_data> data = { { 42, std::log(0.7f), 0.0f } };
        auto arr = apply(s, data, false);
        CHECK(arr.size == 1);
        CHECK(arr.selected == 0);
        CHECK(arr.data[0].id == 42);
        CHECK_NEAR(arr.data[0].p, 1.0, 1e-6);
        CHECK_NEAR(arr.data[0].logit, std::log(0.7f), 1e-6);
        sops->sampler_free(s);
    }
    // simple ids 0..3 probs .4 .3 .2 .1; selected id 2 (pinned pick).
    {
        auto * s = sops->init_dist(seed);
        std::vector<fusion_token_data> data = { { 0, std::log(0.4f), 0.0f },
                                                { 1, std::log(0.3f), 0.0f },
                                                { 2, std::log(0.2f), 0.0f },
                                                { 3, std::log(0.1f), 0.0f } };
        auto arr = apply(s, data, false);
        CHECK(arr.size == 4);
        CHECK(arr.selected == 2);
        CHECK(arr.data[arr.selected].id == 2);
        const float p_expect[] = { 0.400000006f, 0.299999982f, 0.199999988f, 0.100000001f };
        for (size_t i = 0; i < 4; ++i)
            CHECK_NEAR(arr.data[i].p, p_expect[i], 1e-5);
        sops->sampler_free(s);
    }
}

// Random-distribution correctness (not just matching one pick): fixed
// seed, N independent draws over ids 0..3 with probs .4/.3/.2/.1 in
// original order; empirical frequencies match within .01; per-draw
// probs sum to 1; ids/order/size unchanged; selected index valid.
// Fixed-seed exact match vs pinned already tested above. N=40000,
// tolerance .01 deterministic under this seeded stream.
static void test_dist_random_distribution() {
    auto * s = sops->init_dist(12345);
    const int n_draws = 40000;
    const int n_tokens = 4;
    const double expect[n_tokens] = { 0.4, 0.3, 0.2, 0.1 };
    long counts[n_tokens] = { 0, 0, 0, 0 };
    for (int step = 0; step < n_draws; ++step) {
        std::vector<fusion_token_data> data;
        for (int i = 0; i < n_tokens; ++i) {
            data.push_back({ i, std::log(static_cast<float>(expect[static_cast<size_t>(i)])), 0.0f });
        }
        // logits ln(p), p=.4/.3/.2/.1 (already sums to 1); output
        // order unchanged; size unchanged; output probs match p.
        fusion_token_data_array arr{ data.data(), data.size(), -1, false };
        sops->sampler_apply(s, &arr);
        CHECK(arr.size == static_cast<size_t>(n_tokens));
        CHECK(arr.selected >= 0 && arr.selected < n_tokens);
        CHECK(arr.data[arr.selected].id == arr.selected);
        float p_sum = 0.0f;
        for (int i = 0; i < n_tokens; ++i) {
            CHECK(arr.data[i].id == i);
            p_sum += arr.data[i].p;
        }
        CHECK_NEAR(p_sum, 1.0, 1e-5);
        ++counts[arr.selected];
    }
    for (int i = 0; i < n_tokens; ++i) {
        const double got = static_cast<double>(counts[i]) / n_draws;
        if (std::fabs(got - expect[static_cast<size_t>(i)]) > 0.01) {
            std::printf("FAIL %s:%d: token %d freq=%.6f expect %.6f\n", __FILE__, __LINE__, i, got, expect[i]);
            ++failures;
        }
    }
    sops->sampler_free(s);
}

// Full output replay across sampler_reset, not only selected replay:
// ids/order, size, probs, logits, selected, sorted flag. Fixed seed.
static void test_dist_reset_full_replay() {
    auto * s = sops->init_dist(12345);
    struct Snapshot {
        std::vector<fusion_token_data> data;
        size_t size;
        int64_t selected;
        bool sorted;
    };
    auto run = [&]() {
        std::vector<fusion_token_data> data = { { 0, std::log(0.4f), 0.0f },
                                                { 1, std::log(0.3f), 0.0f },
                                                { 2, std::log(0.2f), 0.0f },
                                                { 3, std::log(0.1f), 0.0f } };
        const bool sorted = false;
        fusion_token_data_array arr{ data.data(), data.size(), -1, sorted };
        sops->sampler_apply(s, &arr);
        return Snapshot{ data, arr.size, arr.selected, arr.sorted };
    };
    auto first = run();
    (void) run();
    sops->sampler_reset(s);
    auto replay = run();
    CHECK(first.size == replay.size);
    CHECK(first.selected == replay.selected);
    CHECK(first.sorted == replay.sorted);
    CHECK(first.data.size() == replay.data.size());
    for (size_t i = 0; i < first.data.size(); ++i) {
        CHECK(first.data[i].id == replay.data[i].id);
        CHECK_NEAR(first.data[i].p, replay.data[i].p, 1e-7);
        CHECK_NEAR(first.data[i].logit, replay.data[i].logit, 1e-7);
    }
    sops->sampler_free(s);
}

int main() {
    sops = fusion_core_seam_sampler_ops();
    if (!sops) {
        std::printf("no sampler ops\n");
        return 1;
    }
    test_min_p();
    test_typical();
    test_infill();
    test_dry_exotic();
    test_temp_nonpositive();
    test_temp_ext_graph_domain();
    test_dist_seed_paths();
    test_dist_empty_candidates();
    test_dist_pinned_fixed_seed();
    test_dist_reset_full_replay();
    test_dist_random_distribution();
    if (failures == 0) {
        std::printf("test_fusion_sampler_remainder: ALL OK\n");
        return 0;
    }
    std::printf("test_fusion_sampler_remainder: %d failure(s)\n", failures);
    return 1;
}
