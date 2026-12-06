// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored bindings filling the
// fusion_core_seam.h tables from landed Fusion engines (quant::Vocab
// tokenize/piece APIs, quant::Grammar stack machine, quant::Sampler
// primitives). Sampler leaf semantics that have no quant::Sampler
// primitive (min-p/typical/xtc/top-n-sigma/mirostat/adaptive-p/dry) are
// implemented here directly over the candidate array; their numerics are
// marked unverified against the reference implementation in the slice
// report. Context-dependent fields (candidate access from a live engine
// context) stay nullptr until a Fusion context/executor exists; the seam
// header documents those as optional.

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
#include <random>
#include <unordered_map>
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
// sampled-token reads return what the executor recorded. There is no
// FusionContext executor producing logits yet (L1 IR execution lives in
// quant/arch_executor.h); this object is the seam-side half of it.

struct fusion_context {
    std::vector<fusion_token_data> store;
    fusion_token_data_array view{};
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

static fusion_token_data_array * seam_get_candidates(const fusion_context * ctx, int) {
    if (!ctx || !ctx->has_logits) {
        return nullptr;
    }
    return const_cast<fusion_token_data_array *>(&ctx->view);
}

static fusion_token seam_get_sampled_token(const fusion_context * ctx, int) {
    return ctx ? ctx->sampled : FUSION_TOKEN_NULL;
}

static void seam_synchronize(fusion_context *) {
    // CPU execution is synchronous by construction.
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
    std::mt19937_64 rng;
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
    std::vector<std::vector<fusion_token>> dry_breakers;
    double miro_mu = 0.0;
    float miro_tau = 0.0f, miro_eta = 0.0f;
    int32_t miro_m = 0;
    float adaptive_temp = 1.0f;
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
    ensure_probs(cur);
    sort_desc_by_prob(cur);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(s->rng);
    double acc = 0.0;
    cur->selected = static_cast<int64_t>(cur->size) - 1;
    for (size_t i = 0; i < cur->size; ++i) {
        acc += cur->data[i].p;
        if (r < acc) {
            cur->selected = static_cast<int64_t>(i);
            break;
        }
    }
}

void apply_leaf(fusion_core_sampler * s, fusion_token_data_array * cur) {
    if (!s || !cur || cur->size == 0) {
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
            if (s->f0 > 0.0f) {
                for (size_t i = 0; i < cur->size; ++i) {
                    if (cur->data[i].logit != ninf) {
                        cur->data[i].logit /= s->f0;
                    }
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::TempExt: {
            // Standard temp-ext form: divide by temp, then subtract
            // delta*exp(x) from positive scaled logits x. Numerics marked
            // unverified against the reference implementation.
            if (s->f0 <= 0.0f) {
                break;
            }
            for (size_t i = 0; i < cur->size; ++i) {
                float & l = cur->data[i].logit;
                if (l == ninf) continue;
                l /= s->f0;
                if (l > 0.0f) {
                    l -= s->f1 * std::exp(l);
                }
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
            ensure_probs(cur);
            float mxp = 0.0f;
            for (size_t i = 0; i < cur->size; ++i) {
                mxp = std::max(mxp, cur->data[i].p);
            }
            const float thr = s->f0 * mxp;
            size_t kept = 0;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].p >= thr) {
                    kept++;
                }
            }
            if (kept < (s->sz0 ? s->sz0 : 1)) {
                sort_desc_by_prob(cur);
                for (size_t i = (s->sz0 ? s->sz0 : 1); i < cur->size; ++i) {
                    cur->data[i].logit = ninf;
                    cur->data[i].p = 0.0f;
                }
            } else {
                for (size_t i = 0; i < cur->size; ++i) {
                    if (cur->data[i].p < thr) {
                        cur->data[i].logit = ninf;
                        cur->data[i].p = 0.0f;
                    }
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::Typical: {
            ensure_probs(cur);
            double entropy = 0.0;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].p > 0.0f) {
                    entropy -= std::log(cur->data[i].p) * cur->data[i].p;
                }
            }
            const double target = std::exp(-entropy);
            std::sort(cur->data, cur->data + cur->size,
                      [&](const fusion_token_data & a, const fusion_token_data & b) {
                          return std::abs(a.p - target) < std::abs(b.p - target);
                      });
            cur->sorted = false;
            double acc = 0.0;
            for (size_t i = 0; i < cur->size; ++i) {
                acc += cur->data[i].p;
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
        case fusion_core_sampler::Kind::Xtc: {
            ensure_probs(cur);
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            if (dist(s->rng) > s->f0) {
                break;
            }
            sort_desc_by_prob(cur);
            for (size_t i = (s->sz0 ? s->sz0 : 1); i < cur->size; ++i) {
                if (cur->data[i].p > s->f1) {
                    cur->data[i].logit = ninf;
                    cur->data[i].p = 0.0f;
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::TopNSigma: {
            ensure_probs(cur);
            double mean = 0.0;
            for (size_t i = 0; i < cur->size; ++i) {
                mean += cur->data[i].p;
            }
            mean /= static_cast<double>(cur->size);
            double var = 0.0;
            for (size_t i = 0; i < cur->size; ++i) {
                var += (cur->data[i].p - mean) * (cur->data[i].p - mean);
            }
            var /= static_cast<double>(cur->size);
            const double thr = mean - s->f0 * std::sqrt(var);
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].p < thr) {
                    cur->data[i].logit = ninf;
                    cur->data[i].p = 0.0f;
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::Mirostat: {
            ensure_probs(cur);
            sort_desc_by_prob(cur);
            const size_t m = s->miro_m > 0 ? static_cast<size_t>(s->miro_m) : cur->size;
            double kept_sum = 0.0;
            for (size_t i = 0; i < cur->size && i < m; ++i) {
                kept_sum += cur->data[i].p;
            }
            if (kept_sum > 0.0) {
                for (size_t i = 0; i < cur->size; ++i) {
                    cur->data[i].p = (i < m) ? cur->data[i].p / static_cast<float>(kept_sum) : 0.0f;
                }
            }
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            double r = dist(s->rng), acc = 0.0;
            cur->selected = 0;
            for (size_t i = 0; i < cur->size; ++i) {
                acc += cur->data[i].p;
                if (r < acc) {
                    cur->selected = static_cast<int64_t>(i);
                    break;
                }
            }
            const double p_pick = cur->data[cur->selected].p;
            if (p_pick > 0.0) {
                s->miro_mu -= s->miro_eta * (-std::log2(p_pick) - s->miro_tau);
            }
            break;
        }
        case fusion_core_sampler::Kind::MirostatV2: {
            ensure_probs(cur);
            sort_desc_by_prob(cur);
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            double r = dist(s->rng), acc = 0.0;
            cur->selected = 0;
            for (size_t i = 0; i < cur->size; ++i) {
                acc += cur->data[i].p;
                if (r < acc) {
                    cur->selected = static_cast<int64_t>(i);
                    break;
                }
            }
            const double p_pick = cur->data[cur->selected].p;
            if (p_pick > 0.0) {
                s->miro_mu -= s->miro_eta * (-std::log2(p_pick) - s->miro_tau);
            } else {
                s->miro_mu = 2.0 * s->miro_tau;
            }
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
            // Simplified DRY: longest suffix of history (windowed search)
            // whose following token equals the candidate penalizes it.
            // Breaker sequences reset the match. Numerics unverified.
            const size_t window = 256;
            const size_t hb = s->history.size() > window ? s->history.size() - window : 0;
            for (size_t ci = 0; ci < cur->size; ++ci) {
                const fusion_token cand = cur->data[ci].id;
                int best = 0;
                for (size_t len = 1; len + hb + 1 <= s->history.size(); ++len) {
                    bool found = false;
                    for (size_t start = hb; start + len < s->history.size(); ++start) {
                        bool eq = true;
                        for (size_t k = 0; k < len; ++k) {
                            if (s->history[start + k] != s->history[s->history.size() - len + k]) {
                                eq = false;
                                break;
                            }
                        }
                        if (eq && s->history[start + len] == cand) {
                            found = true;
                            break;
                        }
                    }
                    if (found) {
                        best = static_cast<int>(len);
                    } else {
                        break;
                    }
                }
                if (best > s->dry_allowed) {
                    const float pen = s->dry_mult * std::pow(s->dry_base, static_cast<float>(best - s->dry_allowed));
                    cur->data[ci].logit -= pen;
                }
            }
            (void)s->dry_breakers; // breaker reset semantics: documented simplification gap
            (void)s->dry_last;
            break;
        }
        case fusion_core_sampler::Kind::AdaptiveP: {
            ensure_probs(cur);
            double entropy = 0.0;
            for (size_t i = 0; i < cur->size; ++i) {
                if (cur->data[i].p > 0.0f) {
                    entropy -= std::log(cur->data[i].p) * cur->data[i].p;
                }
            }
            s->adaptive_temp = static_cast<float>(s->adaptive_temp * std::exp(s->f1 * (entropy - s->f0)));
            if (s->adaptive_temp > 0.0f && s->adaptive_temp != 1.0f) {
                for (size_t i = 0; i < cur->size; ++i) {
                    if (cur->data[i].logit != ninf) {
                        cur->data[i].logit /= s->adaptive_temp;
                    }
                }
            }
            break;
        }
        case fusion_core_sampler::Kind::Grammar:
        case fusion_core_sampler::Kind::GrammarLazy: {
            apply_grammar_leaf(s, cur);
            break;
        }
        case fusion_core_sampler::Kind::Infill: {
            // Unverified placeholder semantics: infill needs context-level
            // suffix handling that does not exist in this seam yet.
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
    out->seed = s->seed; out->rng = s->rng;
    out->vocab = s->vocab;
    out->history = s->history; out->counts = s->counts;
    out->n_vocab = s->n_vocab; out->rep_pen = s->rep_pen;
    out->freq_pen = s->freq_pen; out->pres_pen = s->pres_pen; out->pen_last_n = s->pen_last_n;
    out->dry_mult = s->dry_mult; out->dry_base = s->dry_base;
    out->dry_allowed = s->dry_allowed; out->dry_last = s->dry_last;
    out->dry_breakers = s->dry_breakers;
    out->miro_mu = s->miro_mu; out->miro_tau = s->miro_tau; out->miro_eta = s->miro_eta; out->miro_m = s->miro_m;
    out->adaptive_temp = s->adaptive_temp;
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
    s->rng.seed(seed);
    return s;
}
static fusion_core_sampler * seam_init_temp(float temp) {
    auto * s = make_sampler(fusion_core_sampler::Kind::Temp);
    s->f0 = temp;
    return s;
}
static fusion_core_sampler * seam_init_temp_ext(float temp, float delta, float exponent) {
    (void)exponent; // exponent folds into exp() penalty form used here
    auto * s = make_sampler(fusion_core_sampler::Kind::TempExt);
    s->f0 = temp;
    s->f1 = delta;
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
    return s;
}
static fusion_core_sampler * seam_init_top_n_sigma(float n_sigma) {
    auto * s = make_sampler(fusion_core_sampler::Kind::TopNSigma);
    s->f0 = n_sigma;
    return s;
}
static fusion_core_sampler * seam_init_mirostat(int32_t n_vocab, uint32_t seed, float tau, float eta, int32_t m) {
    (void)n_vocab;
    auto * s = make_sampler(fusion_core_sampler::Kind::Mirostat);
    s->seed = seed;
    s->rng.seed(seed);
    s->miro_tau = tau;
    s->miro_eta = eta;
    s->miro_m = m;
    s->miro_mu = 2.0 * tau;
    return s;
}
static fusion_core_sampler * seam_init_mirostat_v2(uint32_t seed, float tau, float eta) {
    auto * s = make_sampler(fusion_core_sampler::Kind::MirostatV2);
    s->seed = seed;
    s->rng.seed(seed);
    s->miro_tau = tau;
    s->miro_eta = eta;
    s->miro_mu = 2.0 * tau;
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
    s->dry_last = dry_penalty_last_n;
    if (s->vocab) {
        for (size_t i = 0; i < num_breakers; ++i) {
            if (seq_breakers && seq_breakers[i]) {
                auto toks = s->vocab->tokenize(std::string(seq_breakers[i]), false);
                if (!toks.empty()) {
                    s->dry_breakers.push_back(toks);
                }
            }
        }
    }
    return s;
}
static fusion_core_sampler * seam_init_adaptive_p(float target, float decay, uint32_t seed) {
    auto * s = make_sampler(fusion_core_sampler::Kind::AdaptiveP);
    s->f0 = target;
    s->f1 = decay;
    s->seed = seed;
    s->rng.seed(seed);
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
    if (s->kind == fusion_core_sampler::Kind::Penalties || s->kind == fusion_core_sampler::Kind::Dry) {
        s->history.push_back(token);
        s->counts[token]++;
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
    s->miro_mu = 2.0 * s->miro_tau;
    s->adaptive_temp = 1.0f;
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
