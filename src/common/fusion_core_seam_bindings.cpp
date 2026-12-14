// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored bindings filling the
// fusion_core_seam.h tables from landed Fusion engines (quant::Vocab
// tokenize/piece APIs, quant::Grammar stack machine, quant::Sampler
// primitives). Sampler leaf semantics that have no quant::Sampler
// primitive (min-p/typical/xtc/top-n-sigma/mirostat/adaptive-p/dry) are
// implemented here directly over the candidate array. The temp-ext, dry,
// adaptive-p, xtc, mirostat, mirostat-v2, and top-n-sigma leaves follow the
// pinned reference CPU apply logic @4f96610 and are pinned numerically by
// tests/test_fusion_sampler_numerics.cpp; min-p, typical, and infill follow
// the pinned applies as well (sampler-remainder wave, numerically verified
// in tests/test_fusion_sampler_remainder.cpp).
// DRY breaker preprocessing follows the pinned overlapping-token expansion
// (40-char truncation, 64-breaker cap, 20-token tail cap).
// Bounds that remain, by construction of this seam: (1) there is no
// graph/backend sampler op in fusion_core_sampler_ops (only the CPU
// candidate-array apply), so the upstream temp-ext graph variant
// (llama_sampler_temp_ext_backend_apply, @4f96610 lines 2234-2297) has no
// execution path here; its dyn-temp formula is the same formula the CPU
// leaf implements, but the graph path additionally clamps probs to
// [1e-10,1] before entropy and divides logits by dyn_temp textually, so
// it diverges from the CPU leaf where a prob is below the clamp, where
// entropy is 0 with exponent 0 (graph log(0)*0 is NaN, CPU powf(0,0)=1),
// and where dyn_temp is 0 (graph division by zero, CPU temp_impl keeps
// only the argmax). (2) The default-seed entropy source is exactly the
// upstream get_rng_seed choice (@4f96610 lines 341-352, rng_seed_from
// below): std::random_device when its entropy() is non-zero, otherwise
// the system_clock count; the resolved default value is therefore
// intentionally not reproducible, only its source is pinned.
// The context-dependent seam ops are real: get_candidates serves the
// candidate storage an executor filled through fusion_context_set_logits
// (include/context/fusion_context.h), get_sampled_token returns the token
// recorded through fusion_context_set_sampled_token, and synchronize is a
// non-null op (CPU storage is written synchronously, so there is nothing
// to wait for). Proven end-to-end, without grammar, by
// tests/test_fusion_context_path.cpp.

#include "fusion/common/fusion_core_seam_bindings.h"
#include "fusion/common/fusion_core_seam.h"

#include "quant/grammar.h"
#include "quant/sampler.h"
#include "quant/vocab.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>

static_assert(sizeof(fusion_token_data) == sizeof(quant::TokenCandidate));
static_assert(offsetof(fusion_token_data, id) == offsetof(quant::TokenCandidate, id));
static_assert(offsetof(fusion_token_data, logit) == offsetof(quant::TokenCandidate, logit));
static_assert(offsetof(fusion_token_data, p) == offsetof(quant::TokenCandidate, p));

int64_t fusion_time_us_default() {
    using namespace std::chrono;
    return static_cast<int64_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

double fusion_time_ms_default() {
    return static_cast<double>(fusion_time_us_default()) / 1000.0;
}

// ---------------------------------------------------------------- context
// Real (if minimal) FusionContext: candidate storage fed by an executor
// through fusion_context_set_logits. get_candidates serves this storage;
// sampled-token reads return what the executor recorded. Executor-produced
// logits come from quant/arch_executor.h (FusionExecutor::run); the caller
// copies them into this context, samples through the seam sampler ops, and
// records the chosen token back with fusion_context_set_sampled_token.
// Exercised end-to-end by tests/test_arch_executor.cpp (feed + greedy) and
// tests/test_fusion_context_path.cpp (full contract). This context holds
// exactly one position: the seam idx argument is ignored (see seam_*
// below), so multi-position callers set_logits per position.

struct fusion_context {
    std::vector<fusion_token_data> store;
    // mutable: the seam serves this view through a const context pointer
    // (get_candidates takes const fusion_context*) while sampler_apply is
    // specified to mutate candidates in place. The backing store is owned
    // here; the view is re-pointed on every successful set_logits.
    mutable fusion_token_data_array view{};
    fusion_token sampled = FUSION_TOKEN_NULL;
    bool has_logits = false;
};

fusion_context * fusion_context_create() {
    return new fusion_context();
}

void fusion_context_destroy(fusion_context * ctx) {
    delete ctx;
}

bool fusion_context_set_logits(fusion_context * ctx, const float * logits, int32_t n) {
    if (!ctx || !logits || n <= 0) {
        return false;
    }
    ctx->store.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        ctx->store[static_cast<size_t>(i)] = fusion_token_data{i, logits[i], 0.0f};
    }
    ctx->view = fusion_token_data_array{ctx->store.data(), ctx->store.size(), -1, false};
    ctx->sampled = FUSION_TOKEN_NULL;
    ctx->has_logits = true;
    return true;
}

void fusion_context_set_sampled_token(fusion_context * ctx, fusion_token token) {
    if (ctx) {
        ctx->sampled = token;
    }
}

fusion_token fusion_context_last_sampled(const fusion_context * ctx) {
    return ctx ? ctx->sampled : FUSION_TOKEN_NULL;
}

static fusion_token_data_array * seam_get_candidates(const fusion_context * ctx, int /*idx*/) {
    // idx is ignored: this context stores a single (most recently set)
    // position. Returns nullptr until the first successful set_logits.
    if (!ctx || !ctx->has_logits) {
        return nullptr;
    }
    return &ctx->view;
}

static fusion_token seam_get_sampled_token(const fusion_context * ctx, int /*idx*/) {
    // idx is ignored (single-position context, as above); returns the
    // recorded token, or FUSION_TOKEN_NULL when none was recorded.
    return ctx ? ctx->sampled : FUSION_TOKEN_NULL;
}

static void seam_synchronize(fusion_context * /*ctx*/) {
    // Real semantics, not a placeholder: candidates live in CPU-owned
    // storage written synchronously by fusion_context_set_logits on the
    // calling thread, so after set_logits returns the values are already
    // visible to get_candidates and there is nothing to wait for. The op
    // preserves candidates and the sampled token, and is null-safe. The
    // sampling loop calls it before reading candidates, so the table slot
    // must stay non-null (may-be-nullptr in the seam header only covers
    // backends with asynchronous execution).
}

// ---------------------------------------------------------------- vocab ops

const quant::Vocab * fusion_core_seam_unwrap_vocab(const fusion_vocab * vocab) {
    return reinterpret_cast<const quant::Vocab *>(vocab);
}

const fusion_vocab * fusion_core_seam_wrap_vocab(const quant::Vocab * vocab) {
    return reinterpret_cast<const fusion_vocab *>(vocab);
}

static int32_t seam_vocab_n_tokens(const fusion_vocab * vocab) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    return v ? static_cast<int32_t>(v->n_tokens()) : 0;
}

static fusion_token_attr seam_vocab_get_attr(const fusion_vocab * vocab, fusion_token id) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    if (!v) {
        return FUSION_TOKEN_ATTR_UNKNOWN;
    }
    const uint16_t bits = static_cast<uint16_t>(v->token_attr(id)) & 0x7Fu;
    return static_cast<fusion_token_attr>(bits);
}

static const char * seam_vocab_get_text(const fusion_vocab * vocab, fusion_token id) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    return v ? v->token_text(id).c_str() : "";
}

static bool seam_vocab_is_eog(const fusion_vocab * vocab, fusion_token id) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    return v ? v->is_eog(id) : false;
}

static int32_t seam_vocab_tokenize(const fusion_vocab * vocab, const char * text, size_t len,
                                   fusion_token * out, int32_t out_capacity,
                                   bool add_special, bool parse_special) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    if (!v || !text) {
        return 0;
    }
    const std::vector<quant::TokenId> toks =
        v->tokenize(std::string(text, len), add_special, parse_special);
    if (static_cast<int32_t>(toks.size()) > out_capacity) {
        return -static_cast<int32_t>(toks.size());
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        out[i] = toks[i];
    }
    return static_cast<int32_t>(toks.size());
}

static int64_t seam_vocab_token_to_piece(const fusion_vocab * vocab, fusion_token id,
                                         char * buf, int32_t len, int32_t lstrip, bool special) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    if (!v) {
        return 0;
    }
    std::string piece = v->token_to_piece(id);
    if (!special && v->is_control(id)) {
        piece.clear();
    }
    if (lstrip > 0) {
        size_t drop = 0;
        while (drop < piece.size() && drop < static_cast<size_t>(lstrip) && piece[drop] == ' ') {
            ++drop;
        }
        piece.erase(0, drop);
    }
    const int64_t needed = static_cast<int64_t>(piece.size());
    if (!buf || len <= 0) {
        return needed;
    }
    if (needed > len) {
        return -needed;
    }
    std::memcpy(buf, piece.data(), static_cast<size_t>(needed));
    return needed;
}

static const fusion_token * seam_vocab_get_suppress(const fusion_vocab * vocab, int32_t * n_suppress) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    if (!v) {
        if (n_suppress) *n_suppress = 0;
        return nullptr;
    }
    const auto & vec = v->get_suppress_tokens();
    if (n_suppress) {
        *n_suppress = static_cast<int32_t>(vec.size());
    }
    return vec.empty() ? nullptr : vec.data();
}

static fusion_token seam_vocab_bos(const fusion_vocab * vocab) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    return v ? v->token_bos() : FUSION_TOKEN_NULL;
}

static fusion_token seam_vocab_eos(const fusion_vocab * vocab) {
    const auto * v = fusion_core_seam_unwrap_vocab(vocab);
    return v ? v->token_eos() : FUSION_TOKEN_NULL;
}

static const fusion_vocab_ops kVocabOps = {
    .n_tokens          = seam_vocab_n_tokens,
    .get_attr          = seam_vocab_get_attr,
    .get_text          = seam_vocab_get_text,
    .is_eog            = seam_vocab_is_eog,
    .tokenize          = seam_vocab_tokenize,
    .token_to_piece    = seam_vocab_token_to_piece,
    .get_suppress_tokens = seam_vocab_get_suppress,
    .bos_token         = seam_vocab_bos,
    .eos_token         = seam_vocab_eos,
};

const fusion_vocab_ops * fusion_core_seam_vocab_ops() {
    return &kVocabOps;
}

// ---------------------------------------------------------------- sampler ops

struct fusion_core_sampler {
    enum class Kind {
        Chain, Greedy, Dist, Temp, TempExt, TopK, TopP, MinP, Typical, Xtc,
        TopNSigma, Mirostat, MirostatV2, Penalties, Dry, AdaptiveP,
        Grammar, GrammarLazy, Infill, LogitBias,
    };
    Kind kind = Kind::Greedy;
    float f0 = 0.0f, f1 = 0.0f;
    int32_t i0 = 0;
    size_t sz0 = 0;
    uint32_t seed = 0;
    // Pinned `llama_sampler_dist` RNG stream (@4f96610): std::mt19937
    // seeded through get_rng_seed; draws are std::uniform_real_distribution
    // <double>. `rng` currently serves only Kind::Dist; other kinds that
    // hold `seed` (xtc/mirostat/adaptive-p/logit-bias...) use `rng_ref`
    // for pinned `std::mt19937` draws. (Seeding `rng` harmlessly in
    // other kinds' init functions reproduces nothing because `rng` is
    // not read there.)
    std::mt19937 rng;
    // Pinned-reference RNG stream (word-size engine, reference distribution
    // calls) for xtc/mirostat/adaptive-p, so fixed seeds reproduce the
    // reference draws draw-for-draw.
    std::mt19937 rng_ref;
    float temp_ext_exponent = 1.0f;
    std::vector<std::unique_ptr<fusion_core_sampler>> children;
    std::unique_ptr<quant::Grammar> grammar;
    std::unique_ptr<quant::Grammar> grammar_initial;
    const quant::Vocab * vocab = nullptr;
    std::vector<fusion_token> history;
    std::unordered_map<fusion_token, int> counts;
    int32_t n_vocab = 0;
    float rep_pen = 1.0f, freq_pen = 0.0f, pres_pen = 0.0f;
    int32_t pen_last_n = 0;
    float dry_mult = 0.0f, dry_base = 0.0f;
    int32_t dry_allowed = 0, dry_last = 0;
    // Processed breakers: head token -> tail token sequences (empty tail =
    // single-token breaker), as built by the overlapping-token expansion.
    std::unordered_multimap<fusion_token, std::vector<fusion_token>> dry_processed_breakers;
    // Reused DRY apply scratch (capacities persist across applies).
    std::vector<int> dry_repeat_count;
    std::unordered_map<fusion_token, int> dry_max_token_repeat;
    float miro_mu = 0.0f;
    float miro_tau = 0.0f, miro_eta = 0.0f;
    int32_t miro_m = 0;
    // Adaptive-p EMA state (f0 = target, f1 = decay clamped to [0, 0.99]).
    float adaptive_weighted_sum = 0.0f, adaptive_total_weight = 0.0f;
    std::vector<float> adaptive_original_probs;
    fusion_token adaptive_pending_id = FUSION_TOKEN_NULL;
    int64_t adaptive_pending_idx = -1;
    std::vector<fusion_logit_bias> biases;
};

namespace {

void ensure_probs(fusion_token_data_array * cur) {
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < cur->size; ++i) {
        mx = std::max(mx, cur->data[i].logit);
    }
    double sum = 0.0;
    for (size_t i = 0; i < cur->size; ++i) {
        const float l = cur->data[i].logit;
        cur->data[i].p = (l == -std::numeric_limits<float>::infinity())
                             ? 0.0f
                             : std::exp(l - mx);
        sum += cur->data[i].p;
    }
    if (sum > 0.0) {
        for (size_t i = 0; i < cur->size; ++i) {
            cur->data[i].p = static_cast<float>(cur->data[i].p / sum);
        }
    }
}

void sort_desc_by_logit(fusion_token_data_array * cur) {
    fusion_token sel_id = FUSION_TOKEN_NULL;
    if (cur->selected >= 0 && static_cast<size_t>(cur->selected) < cur->size) {
        sel_id = cur->data[cur->selected].id;
    }
    std::sort(cur->data, cur->data + cur->size,
              [](const fusion_token_data & a, const fusion_token_data & b) { return a.logit > b.logit; });
    cur->sorted = true;
    cur->selected = -1;
    if (sel_id != FUSION_TOKEN_NULL) {
        for (size_t i = 0; i < cur->size; ++i) {
            if (cur->data[i].id == sel_id) {
                cur->selected = static_cast<int64_t>(i);
                break;
            }
        }
    }
}

void sort_desc_by_prob(fusion_token_data_array * cur) {
    fusion_token sel_id = FUSION_TOKEN_NULL;
    if (cur->selected >= 0 && static_cast<size_t>(cur->selected) < cur->size) {
        sel_id = cur->data[cur->selected].id;
    }
    std::sort(cur->data, cur->data + cur->size,
              [](const fusion_token_data & a, const fusion_token_data & b) { return a.p > b.p; });
    cur->sorted = true;
    cur->selected = -1;
    if (sel_id != FUSION_TOKEN_NULL) {
        for (size_t i = 0; i < cur->size; ++i) {
            if (cur->data[i].id == sel_id) {
                cur->selected = static_cast<int64_t>(i);
                break;
            }
        }
    }
}

// Mirrors the pinned seed helper: the default seed draws fresh entropy
// (clock fallback when the entropy source is a PRNG), any other seed is
// used verbatim.
uint32_t rng_seed_from(uint32_t seed) {
    if (seed == FUSION_DEFAULT_SEED) {
        static const bool is_rd_prng = std::random_device().entropy() == 0;
        if (is_rd_prng) {
            return static_cast<uint32_t>(std::chrono::system_clock::now().time_since_epoch().count());
        }
        std::random_device rd;
        return rd();
    }
    return seed;
}

// Softmax over the candidate array in float order, optionally sorting by
// logit first; when already sorted the head logit is the max (mixing the
// two is the reference helper's contract, kept deliberately).
void softmax_probs(fusion_token_data_array * cur, bool do_sort) {
    if (do_sort && !cur->sorted) {
        sort_desc_by_logit(cur);
    }
    float max_l = cur->data[0].logit;
    if (!cur->sorted) {
        for (size_t i = 1; i < cur->size; ++i) {
            max_l = std::max(max_l, cur->data[i].logit);
        }
    }
    float cum_sum = 0.0f;
    for (size_t i = 0; i < cur->size; ++i) {
        const float p = std::exp(cur->data[i].logit - max_l);
        cur->data[i].p = p;
        cum_sum += p;
    }
    for (size_t i = 0; i < cur->size; ++i) {
        cur->data[i].p /= cum_sum;
    }
}

// Temperature scaling: non-positive temps keep only the first argmax.
void scale_temp(fusion_token_data_array * cur, float temp) {
    const float ninf = -std::numeric_limits<float>::infinity();
    if (temp <= 0.0f) {
        size_t max_i = 0;
        float max_l = cur->data[0].logit;
        for (size_t i = 1; i < cur->size; ++i) {
            if (cur->data[i].logit > max_l) {
                cur->data[max_i].logit = ninf;
                max_i = i;
                max_l = cur->data[i].logit;
            } else {
                cur->data[i].logit = ninf;
            }
        }
        return;
    }
    for (size_t i = 0; i < cur->size; ++i) {
        cur->data[i].logit /= temp;
    }
}

// Discrete draw over p with the word-size engine (reference dist form);
// the iterator view avoids a per-draw weight copy.
struct ProbIterator {
    typedef std::input_iterator_tag iterator_category;
    typedef float value_type;
    typedef float * pointer;
    typedef float & reference;
    typedef std::ptrdiff_t difference_type;
    const fusion_token_data * data;
    bool operator==(const ProbIterator & other) const { return data == other.data; }
    bool operator!=(const ProbIterator & other) const { return data != other.data; }
    const float & operator*() const { return data->p; }
    ProbIterator & operator++() { ++data; return *this; }
    ProbIterator operator++(int) { ProbIterator tmp = *this; ++data; return tmp; }
};

int sample_discrete_ref(fusion_core_sampler * s, fusion_token_data_array * cur) {
    std::discrete_distribution<int> dist(ProbIterator{cur->data}, ProbIterator{cur->data + cur->size});
    return dist(s->rng_ref);
}

void mirostat_update_mu(fusion_core_sampler * s, float p_pick) {
    const float observed_surprise = -std::log2(p_pick);
    s->miro_mu -= s->miro_eta * (observed_surprise - s->miro_tau);
}

fusion_core_sampler * make_sampler(fusion_core_sampler::Kind kind) {
    auto * s = new fusion_core_sampler();
    s->kind = kind;
    return s;
}

void apply_leaf(fusion_core_sampler * s, fusion_token_data_array * cur); // fwd (chain recursion)

void apply_grammar_leaf(fusion_core_sampler * s, fusion_token_data_array * cur) {
    if (!s->grammar) {
        return;
    }
    // quant::CandidateArray has no `selected` field (layout differs from
    // fusion_token_data_array), so bridge through a temporary copy instead
    // of reinterpret_cast: same (id, logit, p) element layout per element.
    std::vector<quant::TokenCandidate> tmp;
    tmp.reserve(cur->size);
    for (size_t i = 0; i < cur->size; ++i) {
        tmp.push_back(quant::TokenCandidate{cur->data[i].id, cur->data[i].logit, cur->data[i].p});
    }
    quant::CandidateArray qa{tmp.data(), tmp.size(), cur->sorted};
    quant::grammar_apply(*s->grammar, &qa);
    for (size_t i = 0; i < cur->size; ++i) {
        cur->data[i].logit = tmp[i].logit;
        cur->data[i].p = tmp[i].p;
    }
    cur->sorted = qa.sorted;
}

void pick_weighted(fusion_core_sampler * s, fusion_token_data_array * cur) {
    // Pinned `llama_sampler_dist_apply` (@4f96610), no re-sorting:
    // original candidate order; float p = expf(logit - max_l); `sum_cum`
    // accumulated in original order; `sum_tgt = sum_cum * rnd`;
    // `sum_run >= sum_tgt`; one uniform draw for size==1; renormalize in
    // original order; `llama_sample_dist` equivalent.
    if (cur->size == 0) {
        cur->selected = -1;
        return;
    }
    cur->selected = 0;
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    if (cur->size == 1) {
        (void)dist(s->rng); // keep RNG aligned; output prob is forced
        cur->data[0].p = 1.0f;
        return;
    }
    float max_l = cur->data[0].logit;
    if (!cur->sorted) {
        for (size_t i = 1; i < cur->size; ++i) {
            max_l = std::max(max_l, cur->data[i].logit);
        }
    }
    double sum_cum = 0.0;
    for (size_t i = 0; i < cur->size; ++i) {
        // std::exp (double overload, narrowed to float) -- std::expf is
        // not a member of namespace std on libstdc++/libc++ (MSVC accepts
        // it via <cmath> extensions; GCC/Clang CI legs reject it).
        const float p = static_cast<float>(std::exp(static_cast<double>(cur->data[i].logit) - max_l));
        cur->data[i].p = p;
        sum_cum += p;
    }
    const double rnd = dist(s->rng);
    const double sum_tgt = sum_cum * rnd;
    double sum_run = 0.0;
    bool found = false;
    for (size_t i = 0; i < cur->size; ++i) {
        if (!found) {
            sum_run += cur->data[i].p;
            if (sum_run >= sum_tgt) {
                cur->selected = static_cast<int64_t>(i);
                found = true;
            }
        }
        cur->data[i].p /= sum_cum; // normalize in original order
    }
    if (!found) {
        cur->selected = static_cast<int64_t>(cur->size) - 1; // fallback
    }
}

// DRY breaker preprocessing (pinned form): every vocab word containing
// the breaker string contributes an empty tail; words matching a prefix of
// the breaker contribute the tokenized remainder as tail, cached per match
// length and clamped to max_tail_len tokens.
void dry_add_breaker_sequences(const quant::Vocab & vocab, const std::vector<std::string> & vocab_words,
                               const std::string & str,
                               std::unordered_multimap<fusion_token, std::vector<fusion_token>> & out,
                               int max_tail_len) {
    std::vector<std::vector<fusion_token>> tail_cache(str.size() + 1);
    std::vector<bool> tail_cached(str.size() + 1, false);
    for (fusion_token token_id = 0; token_id < static_cast<fusion_token>(vocab_words.size()); ++token_id) {
        const std::string & word = vocab_words[static_cast<size_t>(token_id)];
        if (word.find(str) != std::string::npos) {
            out.emplace(token_id, std::vector<fusion_token>());
        } else {
            const size_t word_len = word.size();
            const size_t str_len = str.size();
            size_t pos = static_cast<size_t>(-1);
            while ((pos = word.find(str[0], pos + 1)) != std::string::npos) {
                bool match = true;
                size_t i = 1;
                for (; i < str_len && i + pos < word_len; ++i) {
                    if (word[pos + i] != str[i]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    if (!tail_cached[i]) {
                        tail_cache[i] = vocab.tokenize(str.substr(i), false, false);
                        if (max_tail_len >= 0 && static_cast<int>(tail_cache[i].size()) > max_tail_len) {
                            tail_cache[i].resize(static_cast<size_t>(max_tail_len));
                        }
                        tail_cached[i] = true;
                    }
                    const std::vector<fusion_token> & tokenization = tail_cache[i];
                    auto range = out.equal_range(token_id);
                    bool found = false;
                    for (auto it = range.first; it != range.second; ++it) {
                        if (tokenization == it->second) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        out.emplace(token_id, tokenization);
                    }
                }
            }
        }
    }
}

// DRY apply (pinned steps): restart-sequence limit scanned backwards,
// reverse Z-algorithm over the repeat window, then per-token penalties
// logit -= multiplier * base^(max_repeat - allowed), skipped for
// single-token breaker heads. Window rat(i) reads i-th token from the end.
void apply_dry_leaf(fusion_core_sampler * s, fusion_token_data_array * cur) {
    if (s->dry_mult == 0.0f || s->dry_base < 1.0f || s->dry_last == 0) {
        return;
    }
    const int last_n_repeat = std::min(static_cast<int>(s->history.size()), s->dry_last);
    if (last_n_repeat <= s->dry_allowed) {
        return;
    }
    const fusion_token * window = s->history.data() + (s->history.size() - static_cast<size_t>(last_n_repeat));
    const auto rat = [&](int i) -> fusion_token { return window[static_cast<size_t>(last_n_repeat - 1 - i)]; };

    // Step 1: longest matching breaker tail bounds the repeat length.
    int rep_limit = last_n_repeat;
    for (int i = 0; i < last_n_repeat; ++i) {
        const fusion_token token = rat(i);
        auto range = s->dry_processed_breakers.equal_range(token);
        if (range.first == range.second) {
            continue;
        }
        int longest_match = -1;
        for (auto it = range.first; it != range.second; ++it) {
            const int seq_len = static_cast<int>(it->second.size());
            if (seq_len > longest_match && seq_len <= i) {
                bool match = true;
                for (int offset = 0; offset < seq_len; ++offset) {
                    if (it->second[static_cast<size_t>(offset)] != rat(i - offset - 1)) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    longest_match = seq_len;
                }
            }
        }
        if (longest_match >= 0) {
            rep_limit = i - longest_match;
            break;
        }
    }
    if (rep_limit < s->dry_allowed) {
        return;
    }

    // Step 2: reverse Z-algorithm; repeat_count[last-k] is the match length
    // of the suffix ending near k, clamped to rep_limit.
    s->dry_repeat_count.assign(static_cast<size_t>(last_n_repeat), 0);
    std::vector<int> & repeat_count = s->dry_repeat_count;
    {
        const int last = last_n_repeat - 1;
        int rt = 0;
        int lt = 0;
        for (int k = 1; k < last_n_repeat; ++k) {
            if (k > rt) {
                int n = 0;
                while (n + k < last_n_repeat && rat(n) == rat(n + k)) {
                    ++n;
                }
                repeat_count[static_cast<size_t>(last - k)] = std::min(n, rep_limit);
                if (n > 0) {
                    lt = k;
                    rt = k + n - 1;
                }
            } else {
                const int p = k - lt;
                const int right_part_len = rt - k + 1;
                if (repeat_count[static_cast<size_t>(last - p)] < right_part_len) {
                    repeat_count[static_cast<size_t>(last - k)] =
                        std::min(repeat_count[static_cast<size_t>(last - p)], rep_limit);
                } else {
                    int i = rt + 1;
                    while (i < last_n_repeat && rat(i) == rat(i - k)) {
                        ++i;
                    }
                    repeat_count[static_cast<size_t>(last - k)] = std::min(i - k, rep_limit);
                    lt = k;
                    rt = i - 1;
                }
            }
        }
    }

    // Step 3: token following each repeat (the would-be continuation) gets
    // the maximum repeat length ending in it.
    s->dry_max_token_repeat.clear();
    std::unordered_map<fusion_token, int> & max_token_repeat = s->dry_max_token_repeat;
    for (int i = 0; i < last_n_repeat - 1; ++i) {
        const int repeat_len = repeat_count[static_cast<size_t>(i)];
        if (repeat_len >= s->dry_allowed) {
            const fusion_token token = rat(last_n_repeat - 2 - i);
            auto it = max_token_repeat.find(token);
            if (it == max_token_repeat.end() || it->second < repeat_len) {
                max_token_repeat[token] = repeat_len;
            }
        }
    }

    // Step 4: penalties, exponent clamped against float overflow.
    const float float_max_log = 88.7228391f;
    int max_exponent = 0;
    if (s->dry_base > 1.000001f) {
        max_exponent = static_cast<int>(float_max_log / std::log(s->dry_base));
    }
    for (size_t i = 0; i < cur->size; ++i) {
        const auto it = max_token_repeat.find(cur->data[i].id);
        if (it == max_token_repeat.end()) {
            continue;
        }
        bool is_single_token_breaker = false;
        auto range = s->dry_processed_breakers.equal_range(cur->data[i].id);
        for (auto jt = range.first; jt != range.second; ++jt) {
            if (jt->second.empty()) {
                is_single_token_breaker = true;
                break;
            }
        }
        if (!is_single_token_breaker) {
            int repeat_exp = it->second - s->dry_allowed;
            if (max_exponent > 0 && repeat_exp > max_exponent) {
                repeat_exp = max_exponent;
            }
            const float penalty = s->dry_mult * std::pow(s->dry_base, static_cast<float>(repeat_exp));
            cur->data[i].logit -= penalty;
        }
    }
    cur->sorted = false;
}

void apply_leaf(fusion_core_sampler * s, fusion_token_data_array * cur) {
    if (!s || !cur) {
        return;
    }
    if (cur->size == 0) {
        if (s->kind == fusion_core_sampler::Kind::Dist) {
            cur->selected = -1;   // pinned llama_sampler_dist size==0
        }
        return;
    }
    const float ninf = -std::numeric_limits<float>::infinity();
    switch (s->kind) {
        case fusion_core_sampler::Kind::Chain: {
            for (auto & ch : s->children) {
                apply_leaf(ch.get(), cur);
            }
            if (cur->selected < 0 || cur->data[cur->selected].logit == ninf) {
                size_t best = 0;
                for (size_t i = 1; i < cur->size; ++i) {
                    if (cur->data[i].logit > cur->data[best].logit) {
                        best = i;
                    }
                }
                cur->selected = static_cast<int64_t>(best);
            }
            break;
        }
        case fusion_core_sampler::Kind::Greedy: {
            size_t best = 0;
            for (size_t i = 1; i < cur->size; ++i) {
                if (cur->data[i].logit > cur->data[best].logit) {
                    best = i;
                }
            }
            cur->selected = static_cast<int64_t>(best);
            break;
        }
        case fusion_core_sampler::Kind::Dist: {
            pick_weighted(s, cur);
            break;
        }
        case fusion_core_sampler::Kind::Temp: {
            // Pinned llama_sampler_temp_apply -> llama_sampler_temp_impl
            // (@4f96610 lines 266-292, 2028-2032): temp <= 0 keeps only
            // the first argmax (rest -inf); temp > 0 divides logits.
            // scale_temp above is that pinned helper verbatim.
            scale_temp(cur, s->f0);
            break;
        }
        case fusion_core_sampler::Kind::TempExt: {
            // Dynamic temperature from normalized entropy (pinned form):
            // dyn = min_temp + (max_temp-min_temp)*pow(H/log(size), exp),
            // min/max = temp -/+ delta (min clamped at 0); logits scale by
            // dyn and probs are recomputed. delta <= 0 is plain temp.
            if (s->f1 > 0.0f) {
                if (cur->size <= 1) {
                    break;
                }
                const float min_temp = std::max(0.0f, s->f0 - s->f1);
                const float max_temp = s->f0 + s->f1;
                const float max_entropy = -std::log(1.0f / static_cast<float>(cur->size));
                softmax_probs(cur, true);
                float entropy = 0.0f;
                for (size_t i = 0; i < cur->size; ++i) {
                    const float prob = cur->data[i].p;
                    if (prob > 0.0f) {
                        entropy -= prob * std::log(prob);
                    }
                }
                const float normalized_entropy = entropy / max_entropy;
                const float dyn_temp = min_temp + (max_temp - min_temp) *
                                                    std::pow(normalized_entropy, s->temp_ext_exponent);
                scale_temp(cur, dyn_temp);
                const double max_l_double = static_cast<double>(cur->data[0].logit);
                double cum_sum_double = 0.0;
                for (size_t i = 0; i < cur->size; ++i) {
                    const double p = std::exp(static_cast<double>(cur->data[i].logit) - max_l_double);
                    cur->data[i].p = static_cast<float>(p);
                    cum_sum_double += p;
                }
                for (size_t i = 0; i < cur->size; ++i) {
                    cur->data[i].p = static_cast<float>(cur->data[i].p / cum_sum_double);
                }
            } else {
                scale_temp(cur, s->f0);
            }
            break;
        }
        case fusion_core_sampler::Kind::TopK: {
            if (s->i0 <= 0) {
                break;
            }
            sort_desc_by_logit(cur);
            for (size_t i = static_cast<size_t>(s->i0); i < cur->size; ++i) {
                cur->data[i].logit = ninf;
                cur->data[i].p = 0.0f;
            }
            break;
        }
        case fusion_core_sampler::Kind::TopP: {
            ensure_probs(cur);
            sort_desc_by_prob(cur);
            double acc = 0.0;
            for (size_t i = 0; i < cur->size; ++i) {
                acc += cur->data[i].p;
                if (acc > s->f0 && i + 1 >= (s->sz0 ? s->sz0 : 1) + 1 - 1) {
                    // keep at least min_keep entries (sz0), cut after crossing
                }
                if (acc > s->f0) {
                    for (size_t j = i + 1; j < cur->size; ++j) {
                        if (j >= (s->sz0 ? s->sz0 : 1)) {
                            cur->data[j].logit = ninf;
                            cur->data[j].p = 0.0f;
                        }
                    }
                    break;
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::MinP: {
            // Pinned CPU form (@4f96610 llama_sampler_min_p_apply): a logit
            // threshold max_logit + log(p), never a prob recomputation.
            // Unsorted input first tries an order-preserving filter and
            // only falls back to a descending sort + prefix truncate when
            // that filter keeps fewer than min_keep. Kept candidates are
            // prefix-compacted by shrinking size (not -inf masking), and
            // their logit/p fields are left exactly as supplied.
            if (s->f0 <= 0.0f || cur->size == 0) {
                break;
            }
            bool applied = false;
            if (!cur->sorted) {
                float max_logit = -std::numeric_limits<float>::max();
                for (size_t i = 0; i < cur->size; ++i) {
                    max_logit = std::max(max_logit, cur->data[i].logit);
                }
                const float min_logit = max_logit + std::log(s->f0);
                size_t kept = 0;
                for (size_t i = 0; i < cur->size; ++i) {
                    if (cur->data[i].logit >= min_logit) {
                        ++kept;
                    }
                }
                if (kept > 0 && kept >= s->sz0) {
                    const bool has_sel = cur->selected >= 0 &&
                                         static_cast<size_t>(cur->selected) < cur->size;
                    const fusion_token sel_id = has_sel ? cur->data[cur->selected].id : FUSION_TOKEN_NULL;
                    size_t write = 0;
                    for (size_t i = 0; i < cur->size; ++i) {
                        if (cur->data[i].logit >= min_logit) {
                            cur->data[write++] = cur->data[i];
                        }
                    }
                    cur->size = write;
                    if (has_sel) {
                        cur->selected = -1;
                        for (size_t i = 0; i < cur->size; ++i) {
                            if (cur->data[i].id == sel_id) {
                                cur->selected = static_cast<int64_t>(i);
                                break;
                            }
                        }
                    }
                    applied = true;
                }
            }
            if (!applied) {
                if (!cur->sorted) {
                    sort_desc_by_logit(cur);
                }
                const float min_logit = cur->data[0].logit + std::log(s->f0);
                size_t i = 1; // first token always matches
                for (; i < cur->size; ++i) {
                    if (cur->data[i].logit < min_logit && i >= s->sz0) {
                        break;
                    }
                }
                cur->size = i;
                if (cur->selected >= static_cast<int64_t>(cur->size)) {
                    cur->selected = -1;
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::Typical: {
            // Pinned CPU form (@4f96610 llama_sampler_typical_apply):
            // float softmax (sorted), entropy H, per-token score
            // |-log(p) - H|, indices sorted by that score, cumulative p
            // cut at the first index past p that also satisfies
            // min_keep (min_keep==0 cuts at the first crossing), then
            // prefix-compact by shrinking size in score order. The score
            // is a log-space distance, not |p - exp(-H)|; ranking tokens
            // on opposite sides of exp(-H) can differ between the two.
            // p >= 1 is a no-op before any softmax. A p that underflowed
            // to 0 contributes the 0*log(0) limit (0) to H here; the
            // pinned float loop forms NaN for that term instead, which
            // would leave the order undefined.
            if (s->f0 >= 1.0f) {
                break;
            }
            const bool has_sel = cur->selected >= 0 &&
                                 static_cast<size_t>(cur->selected) < cur->size;
            const fusion_token sel_id = has_sel ? cur->data[cur->selected].id : FUSION_TOKEN_NULL;
            softmax_probs(cur, true);
            float entropy = 0.0f;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].p > 0.0f) {
                    entropy += -cur->data[i].p * std::log(cur->data[i].p);
                }
            }
            std::vector<float> shifted_scores(cur->size);
            for (size_t i = 0; i < cur->size; ++i) {
                shifted_scores[i] = std::fabs(-std::log(cur->data[i].p) - entropy);
            }
            std::vector<size_t> indices(cur->size);
            std::iota(indices.begin(), indices.end(), size_t{0});
            std::sort(indices.begin(), indices.end(),
                      [&](size_t a, size_t b) { return shifted_scores[a] < shifted_scores[b]; });
            float cum_sum = 0.0f;
            size_t last_idx = indices.size();
            for (size_t i = 0; i < indices.size(); ++i) {
                cum_sum += cur->data[indices[i]].p;
                if (cum_sum > s->f0 && (s->sz0 == 0 || i >= s->sz0 - 1)) {
                    last_idx = i + 1;
                    break;
                }
            }
            std::vector<fusion_token_data> cur_p_new;
            cur_p_new.reserve(last_idx);
            for (size_t i = 0; i < last_idx; ++i) {
                cur_p_new.push_back(cur->data[indices[i]]);
            }
            std::copy(cur_p_new.begin(), cur_p_new.end(), cur->data);
            cur->size = cur_p_new.size();
            cur->sorted = false;
            if (has_sel) {
                cur->selected = -1;
                for (size_t i = 0; i < cur->size; ++i) {
                    if (cur->data[i].id == sel_id) {
                        cur->selected = static_cast<int64_t>(i);
                        break;
                    }
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::Xtc: {
            // With probability f0, drop the leading run of tokens whose
            // sorted probability is >= threshold (pinned form); the draw
            // happens only after the cheap guards pass.
            if (s->f0 <= 0.0f || s->f1 > 0.5f || cur->size < 2) {
                break;
            }
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            const float chance = dist(s->rng_ref);
            if (chance > s->f0) {
                break;
            }
            softmax_probs(cur, true);
            size_t pos_last = 0;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].p >= s->f1) {
                    pos_last = i;
                } else {
                    break;
                }
            }
            if (cur->size - pos_last >= s->sz0 && pos_last > 0) {
                // Remove the dropped run (reference advances the data
                // pointer; shifting keeps this array's storage contract).
                std::move(cur->data + pos_last, cur->data + cur->size, cur->data);
                cur->size -= pos_last;
                if (cur->selected >= 0) {
                    cur->selected = (static_cast<size_t>(cur->selected) >= pos_last)
                                        ? cur->selected - static_cast<int64_t>(pos_last)
                                        : -1;
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::TopNSigma: {
            // Sigma filter over valid logits (pinned form): mean/std over
            // non -inf logits; mask logits below max - n*std. Probs are
            // left stale, exactly as the reference leaves them.
            if (s->f0 <= 0.0f || cur->size <= 1) {
                break;
            }
            float max_l = cur->data[0].logit;
            float logits_sum = 0.0f;
            size_t valid_count = 0;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].logit != ninf) {
                    max_l = std::max(max_l, cur->data[i].logit);
                    logits_sum += cur->data[i].logit;
                    ++valid_count;
                }
            }
            const float mean = valid_count > 0 ? logits_sum / static_cast<float>(valid_count) : 0.0f;
            float acc = 0.0f;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].logit != ninf) {
                    const float d = cur->data[i].logit - mean;
                    acc += d * d;
                }
            }
            const float std_dev = valid_count > 0 ? std::sqrt(acc / static_cast<float>(valid_count)) : 0.0f;
            const float thr = max_l - s->f0 * std_dev;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].logit < thr) {
                    cur->data[i].logit = ninf;
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::Mirostat: {
            // Estimate the Zipf exponent from the top-m sorted probs, cut
            // to the derived k, sample, then adapt mu (pinned form). The
            // reference bound is size_t(m-1), so m<=0 estimates over the
            // whole array and m==1 estimates over nothing; the reference
            // divides by sum(t^2) unguarded, so a zero estimate (m==1 or
            // a single candidate) keeps the full array here instead.
            softmax_probs(cur, true);
            const size_t estimate_n = (s->miro_m == 1 || cur->size < 2)
                                          ? 0
                                          : std::min(s->miro_m <= 0 ? cur->size - 1
                                                                     : static_cast<size_t>(s->miro_m - 1),
                                                     cur->size - 1);
            float sum_ti_bi = 0.0f;
            float sum_ti_sq = 0.0f;
            for (size_t i = 0; i < estimate_n; ++i) {
                const float t_i = std::log(static_cast<float>(i + 2) / static_cast<float>(i + 1));
                const float b_i = std::log(cur->data[i].p / cur->data[i + 1].p);
                sum_ti_bi += t_i * b_i;
                sum_ti_sq += t_i * t_i;
            }
            if (sum_ti_sq > 0.0f && s->n_vocab > 0) {
                const float s_hat = sum_ti_bi / sum_ti_sq;
                const float epsilon_hat = s_hat - 1.0f;
                const float k = std::pow((epsilon_hat * std::pow(2.0f, s->miro_mu)) /
                                             (1.0f - std::pow(static_cast<float>(s->n_vocab), -epsilon_hat)),
                                         1.0f / s_hat);
                size_t keep = cur->size;
                if (std::isfinite(k) && k >= 1.0f) {
                    keep = std::min(static_cast<size_t>(k), cur->size);
                    keep = std::max(keep, size_t{1});
                } else if (std::isfinite(k)) {
                    keep = 1;
                }
                cur->size = keep;
            }
            softmax_probs(cur, true);
            const int idx = sample_discrete_ref(s, cur);
            cur->selected = idx;
            mirostat_update_mu(s, cur->data[idx].p);
            break;
        }
        case fusion_core_sampler::Kind::MirostatV2: {
            // Keep the sorted prefix with surprise <= mu (always at least
            // the top token), renormalize, sample, adapt mu (pinned form).
            softmax_probs(cur, true);
            size_t keep = 0;
            while (keep < cur->size && -std::log2(cur->data[keep].p) <= s->miro_mu) {
                ++keep;
            }
            cur->size = keep == 0 ? 1 : keep;
            softmax_probs(cur, true);
            const int idx = sample_discrete_ref(s, cur);
            cur->selected = idx;
            mirostat_update_mu(s, cur->data[idx].p);
            break;
        }
        case fusion_core_sampler::Kind::Penalties: {
            const size_t hist_begin = (s->pen_last_n > 0 && static_cast<size_t>(s->pen_last_n) < s->history.size())
                                          ? s->history.size() - static_cast<size_t>(s->pen_last_n)
                                          : 0;
            std::unordered_map<fusion_token, int> win;
            for (size_t i = hist_begin; i < s->history.size(); ++i) {
                win[s->history[i]]++;
            }
            for (size_t i = 0; i < cur->size; ++i) {
                auto it = win.find(cur->data[i].id);
                if (it == win.end()) continue;
                float & l = cur->data[i].logit;
                if (l == ninf) continue;
                if (l <= 0.0f) {
                    l *= s->rep_pen;
                } else {
                    l /= s->rep_pen;
                }
                l -= s->freq_pen * static_cast<float>(it->second);
                l -= s->pres_pen;
            }
            break;
        }
        case fusion_core_sampler::Kind::Dry: {
            apply_dry_leaf(s, cur);
            break;
        }
        case fusion_core_sampler::Kind::AdaptiveP: {
            // Reshape logits towards the EMA-adapted target probability
            // (pinned form): logit' = 5 - 10*d^2/(1+d) with
            // d = |(p - adapted) / 0.3|, then sample. A negative target
            // samples the untouched distribution instead.
            softmax_probs(cur, false);
            if (s->f0 < 0.0f) {
                cur->selected = sample_discrete_ref(s, cur);
                break;
            }
            s->adaptive_original_probs.resize(cur->size);
            for (size_t i = 0; i < cur->size; ++i) {
                s->adaptive_original_probs[i] = cur->data[i].p;
            }
            const float target = std::clamp(s->f0, 0.0f, 1.0f);
            const float adapted_target = std::clamp(s->adaptive_total_weight == 0.0f
                                                        ? target
                                                        : 2.0f * target - s->adaptive_weighted_sum / s->adaptive_total_weight,
                                                    0.0f, 1.0f);
            constexpr float inv_width = 1.0f / 0.3f;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].logit == ninf) {
                    continue;
                }
                const float dist = std::abs((cur->data[i].p - adapted_target) * inv_width);
                cur->data[i].logit = 5.0f - 10.0f * dist * dist / (1.0f + dist);
            }
            softmax_probs(cur, false);
            const int idx = sample_discrete_ref(s, cur);
            cur->selected = idx;
            s->adaptive_pending_id = cur->data[idx].id;
            s->adaptive_pending_idx = idx;
            break;
        }
        case fusion_core_sampler::Kind::Grammar:
        case fusion_core_sampler::Kind::GrammarLazy: {
            apply_grammar_leaf(s, cur);
            break;
        }
        case fusion_core_sampler::Kind::Infill: {
            // Pinned CPU form (@4f96610 llama_sampler_infill_apply). The
            // sampler itself holds no prefix/suffix prompt state (that
            // lives in the caller, which feeds prefix tokens through the
            // context before sampling and suffix tokens after); its own
            // contract is exactly: softmax+sort, EOG-vs-text prob sums
            // with the 3*p_eog*size > p_txt early EOG-only branch,
            // common-prefix token merging into the higher-prob token,
            // a 0.2 non-EOG threshold pass, the single-EOT fallback when
            // no non-EOG token survives, renormalization, then a second
            // 1/(n_non_eog+1) threshold pass and renormalization.
            // Pieces use the upstream token_to_piece(special=false)
            // rule: Unknown/Control tokens have an empty piece and can
            // never be a merge head. Without a vocab there is no EOG
            // classification or piece source, so the leaf is a no-op
            // (upstream requires a non-null vocab at init).
            if (!s->vocab) {
                break;
            }
            const quant::Vocab * vocab = s->vocab;
            const bool has_sel = cur->selected >= 0 &&
                                 static_cast<size_t>(cur->selected) < cur->size;
            const fusion_token sel_id = has_sel ? cur->data[cur->selected].id : FUSION_TOKEN_NULL;
            const auto remap_selected = [&]() {
                if (!has_sel) {
                    return;
                }
                cur->selected = -1;
                for (size_t i = 0; i < cur->size; ++i) {
                    if (cur->data[i].id == sel_id) {
                        cur->selected = static_cast<int64_t>(i);
                        break;
                    }
                }
            };
            const auto piece_of = [&](fusion_token id) -> std::string {
                if (id < 0 || static_cast<uint32_t>(id) >= vocab->n_tokens()) {
                    return std::string();
                }
                if (vocab->is_control(id) || vocab->is_unknown(id)) {
                    return std::string();
                }
                return vocab->token_to_piece(id);
            };
            softmax_probs(cur, true);
            float p_txt_sum = 0.0f;
            float p_eog_sum = 0.0f;
            for (size_t i = 0; i < cur->size; ++i) {
                if (vocab->is_eog(cur->data[i].id)) {
                    p_eog_sum += cur->data[i].p;
                } else {
                    p_txt_sum += cur->data[i].p;
                }
            }
            if (3.0f * p_eog_sum * static_cast<float>(cur->size) > p_txt_sum) {
                // Keep just the EOG tokens, renormalized.
                const size_t size_org = cur->size;
                float p_sum = 0.0f;
                size_t write = 0;
                for (size_t i = 0; i < size_org; ++i) {
                    if (vocab->is_eog(cur->data[i].id)) {
                        p_sum += cur->data[i].p;
                        cur->data[write++] = cur->data[i];
                    }
                }
                cur->size = write;
                if (p_sum > 0.0f) {
                    for (size_t i = 0; i < cur->size; ++i) {
                        cur->data[i].p /= p_sum;
                    }
                }
                remap_selected();
                break;
            }
            // Combine tokens sharing a common prefix: merge token i1's
            // prob into i0 when i0's piece is a prefix of i1's, keeping
            // the higher-prob side as the survivor (logit -inf, p 0 on
            // the merged-away side).
            for (size_t i0 = 0; i0 < cur->size; ++i0) {
                const std::string piece0 = piece_of(cur->data[i0].id);
                for (size_t i1 = 0; i1 < cur->size; ++i1) {
                    // Upstream checks the head inside the inner loop: a
                    // head merged away as the lower-prob side ends its
                    // own inner scan but later heads still run.
                    if (cur->data[i0].logit == ninf) {
                        break;
                    }
                    if (i0 == i1 || cur->data[i1].logit == ninf) {
                        continue;
                    }
                    const std::string piece1 = piece_of(cur->data[i1].id);
                    if (!piece0.empty() && piece0.size() <= piece1.size() &&
                        piece1.compare(0, piece0.size(), piece0) == 0) {
                        size_t dst = i0;
                        size_t src = i1;
                        if (cur->data[i1].p > cur->data[i0].p) {
                            std::swap(dst, src);
                        }
                        cur->data[dst].p += cur->data[src].p;
                        cur->data[src].logit = ninf;
                        cur->data[src].p = 0.0f;
                    }
                }
            }
            // First threshold pass (0.2), EOG tokens always kept.
            size_t n_non_eog = 0;
            {
                const size_t size_org = cur->size;
                float p_sum = 0.0f;
                size_t write = 0;
                for (size_t i = 0; i < size_org; ++i) {
                    const bool is_eog = vocab->is_eog(cur->data[i].id);
                    if (cur->data[i].p < 0.2f && !is_eog) {
                        continue;
                    }
                    if (!is_eog) {
                        ++n_non_eog;
                    }
                    p_sum += cur->data[i].p;
                    cur->data[write++] = cur->data[i];
                }
                cur->size = write;
                if (n_non_eog == 0) {
                    // Reduce to the single EOT token (p left as the
                    // surviving head's prob, exactly as upstream).
                    cur->size = 1;
                    fusion_token eot = vocab->token_eot();
                    if (eot == FUSION_TOKEN_NULL) {
                        eot = vocab->token_eos();
                    }
                    if (eot != FUSION_TOKEN_NULL) {
                        cur->data[0].id = eot;
                    }
                    cur->data[0].logit = 1.0f;
                    remap_selected();
                    break;
                }
                if (p_sum > 0.0f) {
                    for (size_t i = 0; i < cur->size; ++i) {
                        cur->data[i].p /= p_sum;
                    }
                }
            }
            // Second threshold pass (1/(n_non_eog+1)), then renormalize.
            {
                const size_t size_org = cur->size;
                const float thold = 1.0f / static_cast<float>(n_non_eog + 1);
                float p_sum = 0.0f;
                size_t write = 0;
                for (size_t i = 0; i < size_org; ++i) {
                    const bool is_eog = vocab->is_eog(cur->data[i].id);
                    if (cur->data[i].p < thold && !is_eog) {
                        continue;
                    }
                    p_sum += cur->data[i].p;
                    cur->data[write++] = cur->data[i];
                }
                cur->size = write;
                if (p_sum > 0.0f) {
                    for (size_t i = 0; i < cur->size; ++i) {
                        cur->data[i].p /= p_sum;
                    }
                }
            }
            remap_selected();
            break;
        }
        case fusion_core_sampler::Kind::LogitBias: {
            for (auto & b : s->biases) {
                for (size_t i = 0; i < cur->size; ++i) {
                    if (cur->data[i].id == b.token && cur->data[i].logit != ninf) {
                        cur->data[i].logit += b.bias;
                    }
                }
            }
            break;
        }
    }
}

std::unique_ptr<fusion_core_sampler> clone_sampler(const fusion_core_sampler * s) {
    if (!s) {
        return nullptr;
    }
    auto out = std::make_unique<fusion_core_sampler>();
    out->kind = s->kind;
    out->f0 = s->f0; out->f1 = s->f1; out->i0 = s->i0; out->sz0 = s->sz0;
    out->seed = s->seed; out->rng = s->rng; out->rng_ref = s->rng_ref;
    out->temp_ext_exponent = s->temp_ext_exponent;
    out->vocab = s->vocab;
    out->history = s->history; out->counts = s->counts;
    out->n_vocab = s->n_vocab; out->rep_pen = s->rep_pen;
    out->freq_pen = s->freq_pen; out->pres_pen = s->pres_pen; out->pen_last_n = s->pen_last_n;
    out->dry_mult = s->dry_mult; out->dry_base = s->dry_base;
    out->dry_allowed = s->dry_allowed; out->dry_last = s->dry_last;
    out->dry_processed_breakers = s->dry_processed_breakers;
    out->dry_repeat_count = s->dry_repeat_count;
    out->dry_max_token_repeat = s->dry_max_token_repeat;
    out->miro_mu = s->miro_mu; out->miro_tau = s->miro_tau; out->miro_eta = s->miro_eta; out->miro_m = s->miro_m;
    out->adaptive_weighted_sum = s->adaptive_weighted_sum;
    out->adaptive_total_weight = s->adaptive_total_weight;
    out->adaptive_original_probs = s->adaptive_original_probs;
    out->adaptive_pending_id = s->adaptive_pending_id;
    out->adaptive_pending_idx = s->adaptive_pending_idx;
    out->biases = s->biases;
    out->children.clear();
    out->children.reserve(s->children.size());
    for (auto & ch : s->children) {
        out->children.push_back(clone_sampler(ch.get()));
    }
    out->grammar = s->grammar ? quant::grammar_clone(*s->grammar) : nullptr;
    out->grammar_initial = s->grammar_initial
                               ? quant::grammar_clone(*s->grammar_initial)
                               : nullptr;
    return out;
}

void free_sampler(fusion_core_sampler * s) {
    delete s;
}

const char * sampler_kind_name(fusion_core_sampler::Kind k) {
    switch (k) {
        case fusion_core_sampler::Kind::Chain: return "chain";
        case fusion_core_sampler::Kind::Greedy: return "greedy";
        case fusion_core_sampler::Kind::Dist: return "dist";
        case fusion_core_sampler::Kind::Temp: return "temp";
        case fusion_core_sampler::Kind::TempExt: return "temp-ext";
        case fusion_core_sampler::Kind::TopK: return "top-k";
        case fusion_core_sampler::Kind::TopP: return "top-p";
        case fusion_core_sampler::Kind::MinP: return "min-p";
        case fusion_core_sampler::Kind::Typical: return "typical";
        case fusion_core_sampler::Kind::Xtc: return "xtc";
        case fusion_core_sampler::Kind::TopNSigma: return "top-n-sigma";
        case fusion_core_sampler::Kind::Mirostat: return "mirostat";
        case fusion_core_sampler::Kind::MirostatV2: return "mirostat-v2";
        case fusion_core_sampler::Kind::Penalties: return "penalties";
        case fusion_core_sampler::Kind::Dry: return "dry";
        case fusion_core_sampler::Kind::AdaptiveP: return "adaptive-p";
        case fusion_core_sampler::Kind::Grammar: return "grammar";
        case fusion_core_sampler::Kind::GrammarLazy: return "grammar-lazy";
        case fusion_core_sampler::Kind::Infill: return "infill";
        case fusion_core_sampler::Kind::LogitBias: return "logit-bias";
    }
    return "unknown";
}

} // namespace

static fusion_core_sampler * seam_chain_init(const fusion_chain_params *) {
    return make_sampler(fusion_core_sampler::Kind::Chain);
}
static void seam_chain_add(fusion_core_sampler * chain, fusion_core_sampler * s) {
    if (chain && s) {
        chain->children.emplace_back(s);
    }
}
static fusion_core_sampler * seam_chain_get(const fusion_core_sampler * chain, size_t index) {
    return (chain && index < chain->children.size()) ? chain->children[index].get() : nullptr;
}
static size_t seam_chain_n(const fusion_core_sampler * chain) {
    return chain ? chain->children.size() : 0;
}
static fusion_core_sampler * seam_init_greedy() {
    return make_sampler(fusion_core_sampler::Kind::Greedy);
}
static fusion_core_sampler * seam_init_dist(uint32_t seed) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Dist);
    s->seed = seed;
    // Pinned get_rng_seed resolution (@4f96610 llama_sampler_init_dist):
    // a non-default seed is used verbatim; FUSION_DEFAULT_SEED resolves
    // through rng_seed_from (random_device, or system_clock when the
    // device has no entropy). s->seed keeps the raw seed for get_seed.
    s->rng.seed(rng_seed_from(seed));
    return s;
}
static fusion_core_sampler * seam_init_temp(float temp) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Temp);
    s->f0 = temp;
    return s;
}
static fusion_core_sampler * seam_init_temp_ext(float temp, float delta, float exponent) {
    auto * s = make_sampler(fusion_core_sampler::Kind::TempExt);
    s->f0 = temp;
    s->f1 = delta;
    s->temp_ext_exponent = exponent;
    return s;
}
static fusion_core_sampler * seam_init_top_k(int32_t k) {
    auto * s = make_sampler(fusion_core_sampler::Kind::TopK);
    s->i0 = k;
    return s;
}
static fusion_core_sampler * seam_init_top_p(float p, size_t min_keep) {
    auto * s = make_sampler(fusion_core_sampler::Kind::TopP);
    s->f0 = p;
    s->sz0 = min_keep;
    return s;
}
static fusion_core_sampler * seam_init_min_p(float p, size_t min_keep) {
    auto * s = make_sampler(fusion_core_sampler::Kind::MinP);
    s->f0 = p;
    s->sz0 = min_keep;
    return s;
}
static fusion_core_sampler * seam_init_typical(float p, size_t min_keep) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Typical);
    s->f0 = p;
    s->sz0 = min_keep;
    return s;
}
static fusion_core_sampler * seam_init_xtc(float probability, float threshold, size_t min_keep, uint32_t seed) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Xtc);
    s->f0 = probability;
    s->f1 = threshold;
    s->sz0 = min_keep;
    s->seed = seed;
    s->rng.seed(seed);
    s->rng_ref.seed(rng_seed_from(seed));
    return s;
}
static fusion_core_sampler * seam_init_top_n_sigma(float n_sigma) {
    auto * s = make_sampler(fusion_core_sampler::Kind::TopNSigma);
    s->f0 = n_sigma;
    return s;
}
static fusion_core_sampler * seam_init_mirostat(int32_t n_vocab, uint32_t seed, float tau, float eta, int32_t m) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Mirostat);
    s->n_vocab = n_vocab;
    s->seed = seed;
    s->rng.seed(seed);
    s->rng_ref.seed(rng_seed_from(seed));
    s->miro_tau = tau;
    s->miro_eta = eta;
    s->miro_m = m;
    s->miro_mu = 2.0f * tau;
    return s;
}
static fusion_core_sampler * seam_init_mirostat_v2(uint32_t seed, float tau, float eta) {
    auto * s = make_sampler(fusion_core_sampler::Kind::MirostatV2);
    s->seed = seed;
    s->rng.seed(seed);
    s->rng_ref.seed(rng_seed_from(seed));
    s->miro_tau = tau;
    s->miro_eta = eta;
    s->miro_mu = 2.0f * tau;
    return s;
}
static fusion_core_sampler * seam_init_penalties(int32_t n_vocab, int32_t penalty_last_n,
                                                 float penalty_repeat, float penalty_freq, float penalty_present) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Penalties);
    s->n_vocab = n_vocab;
    s->pen_last_n = penalty_last_n;
    s->rep_pen = penalty_repeat;
    s->freq_pen = penalty_freq;
    s->pres_pen = penalty_present;
    return s;
}
static fusion_core_sampler * seam_init_dry(const fusion_vocab * vocab, float dry_multiplier, float dry_base,
                                          int32_t dry_allowed_length, int32_t dry_penalty_last_n,
                                          const char ** seq_breakers, size_t num_breakers) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Dry);
    s->vocab = fusion_core_seam_unwrap_vocab(vocab);
    s->dry_mult = dry_multiplier;
    s->dry_base = dry_base;
    s->dry_allowed = dry_allowed_length;
    s->dry_last = std::max(dry_penalty_last_n, 0);
    const bool dry_enabled = (dry_multiplier != 0.0f && dry_base >= 1.0f && s->dry_last != 0);
    if (dry_enabled && seq_breakers && num_breakers > 0 && s->vocab) {
        constexpr int max_char_len = 40;
        constexpr int max_seq_len = 20;
        constexpr size_t max_breakers = 64;
        // Detokenize the vocabulary once for every breaker scan.
        std::vector<std::string> vocab_words;
        vocab_words.reserve(s->vocab->n_tokens());
        for (uint32_t token_id = 0; token_id < s->vocab->n_tokens(); ++token_id) {
            vocab_words.push_back(s->vocab->detokenize({static_cast<fusion_token>(token_id)}, true));
        }
        std::unordered_set<std::string> seen_breakers;
        for (size_t i = 0; i < num_breakers; ++i) {
            if (!seq_breakers[i] || std::strlen(seq_breakers[i]) == 0) {
                continue;
            }
            std::string sequence_break(seq_breakers[i]);
            if (static_cast<int>(sequence_break.size()) > max_char_len) {
                sequence_break.resize(static_cast<size_t>(max_char_len));
            }
            if (!seen_breakers.insert(sequence_break).second) {
                continue;
            }
            if (seen_breakers.size() > max_breakers) {
                break;
            }
            dry_add_breaker_sequences(*s->vocab, vocab_words, sequence_break,
                                      s->dry_processed_breakers, max_seq_len);
        }
    }
    return s;
}
static fusion_core_sampler * seam_init_adaptive_p(float target, float decay, uint32_t seed) {
    auto * s = make_sampler(fusion_core_sampler::Kind::AdaptiveP);
    s->f0 = target;
    s->f1 = std::clamp(decay, 0.0f, 0.99f);
    s->seed = seed;
    s->rng.seed(seed);
    s->rng_ref.seed(rng_seed_from(seed));
    // EMA starts at the target: weighted/total == target before any accept.
    s->adaptive_weighted_sum = target / (1.0f - s->f1);
    s->adaptive_total_weight = 1.0f / (1.0f - s->f1);
    s->adaptive_pending_id = FUSION_TOKEN_NULL;
    s->adaptive_pending_idx = -1;
    return s;
}
static fusion_core_sampler * make_grammar_sampler(const fusion_vocab * vocab, const char * grammar_str,
                                                  const char * grammar_root, bool lazy,
                                                  const char ** trigger_patterns, size_t num_trigger_patterns,
                                                  const fusion_token * trigger_tokens, size_t num_trigger_tokens) {
    const quant::Vocab * v = fusion_core_seam_unwrap_vocab(vocab);
    if (!v || !grammar_str || !grammar_root) {
        return nullptr;
    }
    auto g = quant::grammar_init(v, grammar_str, grammar_root, lazy,
                                 trigger_patterns, num_trigger_patterns,
                                 trigger_tokens, num_trigger_tokens);
    if (!g) {
        return nullptr;
    }
    auto * s = make_sampler(lazy ? fusion_core_sampler::Kind::GrammarLazy : fusion_core_sampler::Kind::Grammar);
    s->vocab = v;
    s->grammar_initial = quant::grammar_clone(*g);
    s->grammar = std::move(g);
    return s;
}
static fusion_core_sampler * seam_init_grammar(const fusion_vocab * vocab, const char * grammar_str, const char * grammar_root) {
    return make_grammar_sampler(vocab, grammar_str, grammar_root, false, nullptr, 0, nullptr, 0);
}
static fusion_core_sampler * seam_init_grammar_lazy(const fusion_vocab * vocab, const char * grammar_str, const char * grammar_root,
                                                    const char ** trigger_patterns, size_t num_trigger_patterns,
                                                    const fusion_token * trigger_tokens, size_t num_trigger_tokens) {
    return make_grammar_sampler(vocab, grammar_str, grammar_root, true,
                                trigger_patterns, num_trigger_patterns,
                                trigger_tokens, num_trigger_tokens);
}
static fusion_core_sampler * seam_init_infill(const fusion_vocab * vocab) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Infill);
    s->vocab = fusion_core_seam_unwrap_vocab(vocab);
    return s;
}
static fusion_core_sampler * seam_init_logit_bias(int32_t n_vocab, int32_t n_logit_bias, const fusion_logit_bias * logit_bias) {
    auto * s = make_sampler(fusion_core_sampler::Kind::LogitBias);
    s->n_vocab = n_vocab;
    if (logit_bias && n_logit_bias > 0) {
        s->biases.assign(logit_bias, logit_bias + n_logit_bias);
    }
    return s;
}
static void seam_sampler_free(fusion_core_sampler * s) {
    free_sampler(s);
}
static void seam_sampler_apply_fn(fusion_core_sampler * s, fusion_token_data_array * candidates) {
    apply_leaf(s, candidates);
}
static void seam_sampler_accept(fusion_core_sampler * s, fusion_token token) {
    if (!s) {
        return;
    }
    if (s->kind == fusion_core_sampler::Kind::Chain) {
        for (auto & ch : s->children) {
            seam_sampler_accept(ch.get(), token);
        }
        return;
    }
    if ((s->kind == fusion_core_sampler::Kind::Grammar || s->kind == fusion_core_sampler::Kind::GrammarLazy) && s->grammar) {
        const std::string piece = s->vocab ? s->vocab->token_to_piece(token) : std::string();
        quant::grammar_accept_token(*s->grammar, token, piece);
        return;
    }
    if (s->kind == fusion_core_sampler::Kind::AdaptiveP) {
        // Feed the EMA the pre-transform probability of the accepted token.
        if (s->adaptive_pending_id == token && s->adaptive_pending_id != FUSION_TOKEN_NULL &&
            s->adaptive_pending_idx >= 0 &&
            static_cast<size_t>(s->adaptive_pending_idx) < s->adaptive_original_probs.size()) {
            s->adaptive_weighted_sum =
                s->adaptive_original_probs[static_cast<size_t>(s->adaptive_pending_idx)] +
                s->f1 * s->adaptive_weighted_sum;
            s->adaptive_total_weight = 1.0f + s->f1 * s->adaptive_total_weight;
        }
        s->adaptive_pending_id = FUSION_TOKEN_NULL;
        s->adaptive_pending_idx = -1;
        return;
    }
    if (s->kind == fusion_core_sampler::Kind::Penalties) {
        s->history.push_back(token);
        s->counts[token]++;
    }
    if (s->kind == fusion_core_sampler::Kind::Dry &&
        !(s->dry_mult == 0.0f || s->dry_base < 1.0f || s->dry_last == 0)) {
        s->history.push_back(token);
        s->counts[token]++;
        // Keep only the penalty window (the reference ring buffer bound).
        if (static_cast<int>(s->history.size()) > s->dry_last) {
            s->history.erase(s->history.begin(),
                             s->history.begin() + static_cast<ptrdiff_t>(s->history.size() - static_cast<size_t>(s->dry_last)));
        }
    }
}
static void seam_sampler_reset(fusion_core_sampler * s) {
    if (!s) {
        return;
    }
    if (s->kind == fusion_core_sampler::Kind::Chain) {
        for (auto & ch : s->children) {
            seam_sampler_reset(ch.get());
        }
        return;
    }
    s->history.clear();
    s->counts.clear();
    s->miro_mu = 2.0f * s->miro_tau;
    if (s->kind == fusion_core_sampler::Kind::AdaptiveP) {
        s->adaptive_weighted_sum = s->f0 / (1.0f - s->f1);
        s->adaptive_total_weight = 1.0f / (1.0f - s->f1);
        s->adaptive_pending_id = FUSION_TOKEN_NULL;
        s->adaptive_pending_idx = -1;
    }
    if (s->kind == fusion_core_sampler::Kind::Dry) {
        s->dry_repeat_count.clear();
        s->dry_max_token_repeat.clear();
    }
    if (s->kind == fusion_core_sampler::Kind::Xtc || s->kind == fusion_core_sampler::Kind::Mirostat ||
        s->kind == fusion_core_sampler::Kind::MirostatV2 || s->kind == fusion_core_sampler::Kind::AdaptiveP) {
        s->rng_ref.seed(rng_seed_from(s->seed));
    }
    if (s->kind == fusion_core_sampler::Kind::Dist) {
        // Pinned dist reset (@4f96610 llama_sampler_dist_reset) reseeds
        // from the stored seed through get_rng_seed, so a fixed seed
        // replays the same stream and the default seed re-resolves.
        s->rng.seed(rng_seed_from(s->seed));
    }
    if (s->grammar_initial) {
        s->grammar = quant::grammar_clone(*s->grammar_initial);
    }
}
static fusion_core_sampler * seam_sampler_clone(fusion_core_sampler * s) {
    return clone_sampler(s).release();
}
static void seam_sampler_copy(fusion_core_sampler * dst, fusion_core_sampler * src) {
    if (!dst || !src || dst == src) {
        return;
    }
    auto tmp = clone_sampler(src);
    *dst = std::move(*tmp);
}
static uint32_t seam_sampler_get_seed(const fusion_core_sampler * s) {
    return s ? s->seed : 0;
}
static const char * seam_sampler_name(const fusion_core_sampler * s) {
    return s ? sampler_kind_name(s->kind) : "unknown";
}
static int32_t seam_vocab_n_tokens2(const fusion_vocab * vocab) {
    return seam_vocab_n_tokens(vocab);
}
static void seam_perf_noop(const fusion_context *, const fusion_core_sampler *) {}
static void seam_perf_reset_noop(fusion_context *) {}

static const fusion_core_sampler_ops kSamplerOps = {
    .chain_init            = seam_chain_init,
    .chain_default_params  = nullptr,
    .chain_add             = seam_chain_add,
    .chain_get             = seam_chain_get,
    .chain_n               = seam_chain_n,
    .init_greedy           = seam_init_greedy,
    .init_dist             = seam_init_dist,
    .init_temp             = seam_init_temp,
    .init_temp_ext         = seam_init_temp_ext,
    .init_top_k            = seam_init_top_k,
    .init_top_p            = seam_init_top_p,
    .init_min_p            = seam_init_min_p,
    .init_typical          = seam_init_typical,
    .init_xtc              = seam_init_xtc,
    .init_top_n_sigma      = seam_init_top_n_sigma,
    .init_mirostat         = seam_init_mirostat,
    .init_mirostat_v2      = seam_init_mirostat_v2,
    .init_penalties        = seam_init_penalties,
    .init_dry              = seam_init_dry,
    .init_adaptive_p       = seam_init_adaptive_p,
    .init_grammar          = seam_init_grammar,
    .init_grammar_lazy     = seam_init_grammar_lazy,
    .init_infill           = seam_init_infill,
    .init_logit_bias       = seam_init_logit_bias,
    .sampler_free          = seam_sampler_free,
    .sampler_apply         = seam_sampler_apply_fn,
    .sampler_accept        = seam_sampler_accept,
    .sampler_reset         = seam_sampler_reset,
    .sampler_clone         = seam_sampler_clone,
    .sampler_copy          = seam_sampler_copy,
    .sampler_get_seed      = seam_sampler_get_seed,
    .sampler_name          = seam_sampler_name,
    .get_candidates        = seam_get_candidates,
    .vocab_n_tokens        = seam_vocab_n_tokens2,
    .get_sampled_token     = seam_get_sampled_token,
    .synchronize           = seam_synchronize,
    .perf_print            = seam_perf_noop,
    .perf_reset            = seam_perf_reset_noop,
    .time_ms               = fusion_time_ms_default,
    .time_us               = fusion_time_us_default,
};

const fusion_core_sampler_ops * fusion_core_seam_sampler_ops() {
    return &kSamplerOps;
}
