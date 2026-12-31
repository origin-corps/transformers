// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/sampling.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Same sampler-chain construction, sampling loop (grammar rejection
// resample, backend-sampled shortcut, rejection-sampling accept) and
// type-name/char mapping logic, with every core call routed through the
// fusion_core_sampler_ops table (see fusion_core_seam.h). Deviations,
// forced by the slice boundary and documented in fusion_sampler.h: the
// reasoning-budget sampler and the guidance sampler are dropped; candidate
// logits come from ops->get_candidates instead of the three sampled-*
// accessors; perf printing delegates to ops->perf_print.
// OPT-3 (optimization pass 3, see docs/fusion-common.md): set_logits copies
// the engine candidate array once (no per-token accessor virtuals), and the
// type-name alias map is built once (static) instead of per call.

#include "fusion/common/fusion_common.h"
#include "fusion/common/fusion_log.h"
#include "fusion/common/fusion_sampler.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
template <typename T> struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }
    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }
    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }
    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }
    void push_back(const T & value) {
        if (sz == capacity) {
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }
    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }
    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }
    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }
    void clear() {
        sz = 0;
        first = 0;
        pos = 0;
    }
    bool empty() const { return sz == 0; }
    size_t size() const { return sz; }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct fusion_sampler {
    fusion_params_sampling params;

    struct fusion_core_sampler * grmr = nullptr;
    struct fusion_core_sampler * chain = nullptr;

    const fusion_vocab * vocab = nullptr;
    const fusion_vocab_ops * vops = nullptr;
    const fusion_core_sampler_ops * ops = nullptr;

    ring_buffer<fusion_token> prev{ 0 };

    std::vector<fusion_token_data> cur;
    fusion_token_data_array cur_p{};

    std::mt19937 rng;

    fusion_sampler(fusion_params_sampling p,
                   const fusion_vocab * v,
                   const fusion_vocab_ops * vo,
                   const fusion_core_sampler_ops * o) :
        params(std::move(p)),
        vocab(v),
        vops(vo),
        ops(o) {
        prev = ring_buffer<fusion_token>((size_t) std::max(32, params.n_prev));
    }
    fusion_sampler() = default;

    void reset() {
        prev.clear();
        if (ops && ops->sampler_reset && chain) {
            ops->sampler_reset(chain);
        }
    }

    void set_logits(struct fusion_context * ctx, int idx) {
        FUSION_ASSERT(ops && ops->get_candidates);
        fusion_token_data_array * cand = ops->get_candidates(ctx, idx);
        FUSION_ASSERT(cand != nullptr);
        cur.assign(cand->data, cand->data + cand->size);
        cur_p = { cur.data(), cur.size(), -1, false };
    }

    fusion_time_meas tm() { return fusion_time_meas(t_total_us, params.no_perf); }

    mutable int64_t t_total_us = 0;
};

std::string fusion_params_sampling::print() const {
    char result[1024];
    snprintf(result, sizeof(result),
             "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
             "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
             "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = "
             "%.3f, top_n_sigma = %.3f, temp = %.3f\n"
             "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
             penalty_last_n, penalty_repeat, penalty_freq, penalty_present, dry_multiplier, dry_base,
             dry_allowed_length, dry_penalty_last_n, top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p,
             top_n_sigma, temp, mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);
    return std::string(result);
}

struct fusion_sampler * fusion_sampler_init(const struct fusion_model * model,
                                            const struct fusion_vocab * vocab,
                                            const fusion_vocab_ops * vops,
                                            struct fusion_params_sampling & params,
                                            const fusion_core_sampler_ops * ops) {
    (void) model;
    if (ops == nullptr) {
        throw std::runtime_error("fusion_sampler_init: core sampler ops table not provided (core slice seam)");
    }
    if (!std::isfinite(params.penalty_repeat) || params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f / params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    fusion_chain_params lparams{};
    lparams.no_perf = params.no_perf;

    fusion_core_sampler * grmr = nullptr;
    fusion_core_sampler * chain = ops->chain_init(&lparams);

    std::vector<fusion_core_sampler *> samplers;

    const std::string & grammar_str = fusion_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
        throw std::runtime_error("failed to parse grammar: guidance sampler is not supported in Fusion");
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<fusion_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case FUSION_GRAMMAR_TRIGGER_TYPE_WORD:
                    {
                        const auto & word = trigger.value;
                        trigger_patterns.push_back(regex_escape(word));
                        break;
                    }
                case FUSION_GRAMMAR_TRIGGER_TYPE_PATTERN:
                    {
                        trigger_patterns.push_back(trigger.value);
                        break;
                    }
                case FUSION_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                    {
                        const auto & pattern = trigger.value;
                        std::string anchored = "^$";
                        if (!pattern.empty()) {
                            anchored =
                                (pattern.front() != '^' ? "^" : "") + pattern + (pattern.back() != '$' ? "$" : "");
                        }
                        trigger_patterns.push_back(anchored);
                        break;
                    }
                case FUSION_GRAMMAR_TRIGGER_TYPE_TOKEN:
                    {
                        trigger_tokens.push_back(trigger.token);
                        break;
                    }
                default:
                    throw std::runtime_error("unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
            if (params.grammar_lazy) {
                grmr = ops->init_grammar_lazy(vocab, grammar_str.c_str(), "root", trigger_patterns_c.data(),
                                              trigger_patterns_c.size(), trigger_tokens.data(), trigger_tokens.size());
            } else {
                grmr = ops->init_grammar(vocab, grammar_str.c_str(), "root");
            }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt and feed them to
    // the grammar sampler (output-format / tool-call grammars only).
    if (grmr && !params.grammar_lazy && fusion_grammar_needs_prefill(params.grammar) &&
        !params.generation_prompt.empty() && vocab != nullptr && vops != nullptr) {
        auto tokens = fusion_tokenize(vocab, vops, params.generation_prompt, false, true);
        try {
            for (size_t i = 0; i < tokens.size(); i++) {
                std::string piece = fusion_token_to_piece(vocab, vops, tokens[i], 0, true);
                if (i == 0 && !piece.empty() && std::isspace((unsigned char) piece[0]) &&
                    !std::isspace((unsigned char) params.generation_prompt[0])) {
                    continue;
                }
                if (ops->sampler_accept) {
                    ops->sampler_accept(grmr, tokens[i]);
                }
            }
        } catch (const std::exception &) {
            FUSION_LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n",
                           __func__, fusion_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw;
        }
    }

    std::vector<fusion_core_sampler *> leaf;
    auto push = [&](fusion_core_sampler * s) {
        if (s) {
            leaf.push_back(s);
        }
    };
    (void) push;

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<fusion_logit_bias> merged = params.logit_bias;
        if (vocab != nullptr && vops != nullptr && vops->get_suppress_tokens) {
            int32_t n_suppress = 0;
            const fusion_token * suppress = vops->get_suppress_tokens(vocab, &n_suppress);
            for (int32_t i = 0; i < n_suppress; ++i) {
                merged.push_back({ suppress[i], -INFINITY });
            }
        }
        if (!merged.empty()) {
            samplers.push_back(ops->init_logit_bias(ops->vocab_n_tokens ? ops->vocab_n_tokens(vocab) : 0,
                                                    (int32_t) merged.size(), merged.data()));
        }
    }

    if (params.mirostat == 0) {
        bool use_adaptive_p = false;
        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case FUSION_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(ops->init_dry(vocab, params.dry_multiplier, params.dry_base,
                                                         params.dry_allowed_length, params.dry_penalty_last_n,
                                                         c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case FUSION_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(ops->init_top_k(params.top_k));
                    break;
                case FUSION_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(ops->init_top_p(params.top_p, (size_t) params.min_keep));
                    break;
                case FUSION_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(ops->init_top_n_sigma(params.top_n_sigma));
                    break;
                case FUSION_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(ops->init_min_p(params.min_p, (size_t) params.min_keep));
                    break;
                case FUSION_SAMPLER_TYPE_XTC:
                    samplers.push_back(ops->init_xtc(params.xtc_probability, params.xtc_threshold,
                                                     (size_t) params.min_keep, params.seed));
                    break;
                case FUSION_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(ops->init_typical(params.typ_p, (size_t) params.min_keep));
                    break;
                case FUSION_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(
                        ops->init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case FUSION_SAMPLER_TYPE_INFILL:
                    samplers.push_back(ops->init_infill(vocab));
                    break;
                case FUSION_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(ops->init_penalties(ops->vocab_n_tokens(vocab), params.penalty_last_n,
                                                           params.penalty_repeat, params.penalty_freq,
                                                           params.penalty_present));
                    break;
                case FUSION_SAMPLER_TYPE_ADAPTIVE_P:
                    use_adaptive_p = true;
                    break;
                default:
                    FUSION_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            samplers.push_back(ops->init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                                ((params.samplers.back() == FUSION_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f &&
                                  params.dynatemp_range == 0.0f) ||
                                 (params.samplers.back() == FUSION_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? ops->init_greedy() : ops->init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(ops->init_temp(params.temp));
        samplers.push_back(
            ops->init_mirostat(ops->vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(ops->init_temp(params.temp));
        samplers.push_back(ops->init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        FUSION_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        if (smpl) {
            ops->chain_add(chain, smpl);
        }
    }

    if (grmr && params.backend_sampling) {
        FUSION_LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);
        params.backend_sampling = false;
    }

    auto * result = new fusion_sampler(params, vocab, vops, ops);
    result->grmr = grmr;
    result->chain = chain;
    result->prev = ring_buffer<fusion_token>((size_t) std::max(32, params.n_prev));
    result->rng = std::mt19937(ops->sampler_get_seed(chain) ^ 0x9e3779b9u);
    return result;
}

void fusion_sampler_free(struct fusion_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }
    if (gsmpl->ops) {
        if (gsmpl->ops->sampler_free) {
            gsmpl->ops->sampler_free(gsmpl->grmr);
            gsmpl->ops->sampler_free(gsmpl->chain);
        }
    }
    delete gsmpl;
}

static bool fusion_grammar_should_apply(struct fusion_sampler * gsmpl) {
    return gsmpl != nullptr && gsmpl->grmr != nullptr;
}

void fusion_sampler_accept(struct fusion_sampler * gsmpl, fusion_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }
    const auto tm = gsmpl->tm();
    const auto accept_grammar = is_generated && fusion_grammar_should_apply(gsmpl);
    if (gsmpl->grmr && accept_grammar && gsmpl->ops->sampler_accept) {
        gsmpl->ops->sampler_accept(gsmpl->grmr, token);
    }
    if (gsmpl->ops->sampler_accept) {
        gsmpl->ops->sampler_accept(gsmpl->chain, token);
    }
    gsmpl->prev.push_back(token);
}

void fusion_sampler_reset(struct fusion_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }
    if (gsmpl->ops && gsmpl->ops->sampler_reset) {
        if (gsmpl->grmr) {
            gsmpl->ops->sampler_reset(gsmpl->grmr);
        }
    }
    gsmpl->reset();
}

struct fusion_sampler * fusion_sampler_clone(fusion_sampler * gsmpl) {
    auto * result = new fusion_sampler();
    result->params = gsmpl->params;
    result->vocab = gsmpl->vocab;
    result->vops = gsmpl->vops;
    result->ops = gsmpl->ops;
    if (gsmpl->ops->sampler_clone) {
        result->grmr = gsmpl->ops->sampler_clone(gsmpl->grmr);
        result->chain = gsmpl->ops->sampler_clone(gsmpl->chain);
    }
    result->prev = gsmpl->prev;
    result->cur = gsmpl->cur;
    result->cur_p = gsmpl->cur_p;
    result->cur_p.data = gsmpl->cur_p.data ? result->cur.data() : nullptr;
    result->rng = gsmpl->rng;
    return result;
}

void fusion_sampler_copy(const fusion_sampler * src, fusion_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }
    FUSION_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    if (src->ops && src->ops->sampler_copy) {
        src->ops->sampler_copy(dst->grmr, src->grmr);
        src->ops->sampler_copy(dst->chain, src->chain);
    }
    dst->params = src->params;
    dst->prev = src->prev;
    dst->cur = src->cur;
    dst->cur_p = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr;
    dst->rng = src->rng;
    dst->t_total_us = src->t_total_us;
}

void fusion_perf_print(const struct fusion_context * ctx, const struct fusion_sampler * gsmpl) {
    const double t_sampling_ms = gsmpl ? 1e-3 * gsmpl->t_total_us : 0;
    if (gsmpl) {
        FUSION_LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
    }
    if (ctx && gsmpl && gsmpl->ops && gsmpl->ops->perf_print) {
        gsmpl->ops->perf_print(ctx, gsmpl->chain);
    }
}

struct fusion_core_sampler * fusion_sampler_get(const struct fusion_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }
    return gsmpl->chain;
}

fusion_token
fusion_sampler_sample(struct fusion_sampler * gsmpl, struct fusion_context * ctx, int idx, bool grammar_first) {
    const auto * ops = gsmpl->ops;
    if (ops && ops->synchronize) {
        ops->synchronize(ctx);
    }
    const auto tm = gsmpl->tm();

    fusion_token id = FUSION_TOKEN_NULL;

    auto & grmr = gsmpl->grmr;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p;

    gsmpl->set_logits(ctx, idx);

    if (ops && ops->get_sampled_token) {
        id = ops->get_sampled_token(ctx, idx);
        if (id != FUSION_TOKEN_NULL) {
            FUSION_LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);
            FUSION_ASSERT(!gsmpl->grmr && "using grammar in combination with backend sampling is not supported");
            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }
            return id;
        }
    }

    if (grammar_first && fusion_grammar_should_apply(gsmpl) && ops->sampler_apply) {
        ops->sampler_apply(grmr, &cur_p);
    }

    if (ops->sampler_apply) {
        ops->sampler_apply(chain, &cur_p);
    }

    // Security audit 4 / A4-06: assert() compiles out under NDEBUG (Release),
    // so a -1 selected index reached data[-1]. Hard refusal instead.
    if (cur_p.selected < 0 || (size_t) cur_p.selected >= cur_p.size) {
        throw std::runtime_error("fusion_sampler_sample: no selected token (selected=" +
                                 std::to_string(cur_p.selected) + ") - check the sampling configuration");
    }
    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !fusion_grammar_should_apply(gsmpl)) {
        return id;
    }

    {
        fusion_token_data single_token_data = { id, 1.0f, 0.0f };
        fusion_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };
        if (ops->sampler_apply) {
            ops->sampler_apply(grmr, &single_token_data_array);
        }
        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    gsmpl->set_logits(ctx, idx);

    if (fusion_grammar_should_apply(gsmpl) && ops->sampler_apply) {
        ops->sampler_apply(grmr, &cur_p);
    }

    if (ops->sampler_apply) {
        ops->sampler_apply(chain, &cur_p);
    }

    if (cur_p.selected < 0 || (size_t) cur_p.selected >= cur_p.size) {
        throw std::runtime_error("fusion_sampler_sample: no selected token after the grammar pass (selected=" +
                                 std::to_string(cur_p.selected) + ")");
    }

    id = cur_p.data[cur_p.selected].id;
    return id;
}

std::vector<fusion_token> fusion_sampler_sample_and_accept_n(struct fusion_sampler * gsmpl,
                                                             struct fusion_context * ctx,
                                                             const std::vector<int> & idxs,
                                                             const fusion_tokens & draft,
                                                             bool grammar_first) {
    FUSION_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<fusion_token> result;
    result.reserve(idxs.size());

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const fusion_token id = fusion_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        fusion_sampler_accept(gsmpl, id, true);
        result.push_back(id);
        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        const bool eog =
            gsmpl->vops && gsmpl->vocab && gsmpl->vops->is_eog ? gsmpl->vops->is_eog(gsmpl->vocab, id) : false;
        if (draft[i] != id || (eog && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const fusion_token id = fusion_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        fusion_sampler_accept(gsmpl, id, true);
        result.push_back(id);
    }

    return result;
}

static float fusion_prob_of(const fusion_token_data * data, size_t n, fusion_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

std::vector<fusion_token>
fusion_sampler_sample_and_accept_n_rejection(struct fusion_sampler * gsmpl,
                                             struct fusion_context * ctx,
                                             const std::vector<int> & idxs,
                                             const fusion_tokens & draft,
                                             const std::vector<std::vector<fusion_token_data>> & draft_q,
                                             bool grammar_first) {
    FUSION_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    FUSION_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<fusion_token> result;
    result.reserve(idxs.size());

    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<fusion_token_data> residual;
    std::vector<fusion_token_data> cand;

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const fusion_token id_tgt = fusion_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = fusion_sampler_get_candidates(gsmpl, true);
        const auto & q = draft_q[i];

        const bool masked = !grammar_first && fusion_grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            fusion_token_data_array arr = { cand.data(), cand.size(), -1, false };
            if (gsmpl->ops->sampler_apply) {
                gsmpl->ops->sampler_apply(gsmpl->grmr, &arr);
            }
        }

        auto p_raw = [&](size_t k) { return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p; };

        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }
        const float p_norm = masked && p_sum > 0.0f ? 1.0f / p_sum : 1.0f;
        auto p_of = [&](size_t k) { return p_raw(k) * p_norm; };

        const float q_x = fusion_prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            fusion_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - fusion_prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        fusion_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        fusion_sampler_accept(gsmpl, id, true);
        result.push_back(id);
        break;
    }

    if (i == draft.size()) {
        const fusion_token id = fusion_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        fusion_sampler_accept(gsmpl, id, true);
        result.push_back(id);
    }

    return result;
}

std::vector<fusion_token> fusion_sampler_sample_and_accept_n(struct fusion_sampler * gsmpl,
                                                             struct fusion_context * ctx,
                                                             const fusion_tokens & draft,
                                                             bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = (int) i;
    }
    return fusion_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t fusion_sampler_get_seed(const struct fusion_sampler * gsmpl) {
    return gsmpl->ops->sampler_get_seed(gsmpl->chain);
}

fusion_token_data_array * fusion_sampler_get_candidates(struct fusion_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();
    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        const fusion_token id = res->data[res->selected].id;
        std::sort(res->data, res->data + res->size,
                  [](const fusion_token_data & a, const fusion_token_data & b) { return a.p > b.p; });
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }
        res->sorted = true;
    }

    return res;
}

fusion_token fusion_sampler_last(const struct fusion_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string fusion_sampler_print(const struct fusion_sampler * gsmpl) {
    std::string result = "logits ";
    const auto * ops = gsmpl->ops;
    if (ops && ops->chain_n && ops->chain_get && ops->sampler_name) {
        for (size_t i = 0; i < ops->chain_n(gsmpl->chain); i++) {
            const auto * smpl = ops->chain_get(gsmpl->chain, i);
            result += "-> ";
            result += std::string(ops->sampler_name(smpl)) + " ";
        }
    }
    return result;
}

std::string fusion_sampler_prev_str(fusion_sampler * gsmpl, fusion_context * ctx, int n) {
    (void) ctx;
    n = std::min(n, (int) gsmpl->prev.size());
    if (n <= 0) {
        return "";
    }
    std::string result;
    result.reserve(8 * n);
    for (int i = n - 1; i >= 0; i--) {
        const fusion_token id = gsmpl->prev.rat(i);
        FUSION_ASSERT(id != FUSION_TOKEN_NULL && "null token in the sampling history - should not happen");
        result += fusion_token_to_piece(gsmpl->vocab, gsmpl->vops, id);
    }
    return result;
}

char fusion_sampler_type_to_chr(enum fusion_sampler_type cnstr) {
    switch (cnstr) {
        case FUSION_SAMPLER_TYPE_DRY:
            return 'd';
        case FUSION_SAMPLER_TYPE_TOP_K:
            return 'k';
        case FUSION_SAMPLER_TYPE_TYPICAL_P:
            return 'y';
        case FUSION_SAMPLER_TYPE_TOP_P:
            return 'p';
        case FUSION_SAMPLER_TYPE_TOP_N_SIGMA:
            return 's';
        case FUSION_SAMPLER_TYPE_MIN_P:
            return 'm';
        case FUSION_SAMPLER_TYPE_TEMPERATURE:
            return 't';
        case FUSION_SAMPLER_TYPE_XTC:
            return 'x';
        case FUSION_SAMPLER_TYPE_INFILL:
            return 'i';
        case FUSION_SAMPLER_TYPE_PENALTIES:
            return 'e';
        case FUSION_SAMPLER_TYPE_ADAPTIVE_P:
            return 'a';
        default:
            return '?';
    }
}

std::string fusion_sampler_type_to_str(enum fusion_sampler_type cnstr) {
    switch (cnstr) {
        case FUSION_SAMPLER_TYPE_DRY:
            return "dry";
        case FUSION_SAMPLER_TYPE_TOP_K:
            return "top_k";
        case FUSION_SAMPLER_TYPE_TYPICAL_P:
            return "typ_p";
        case FUSION_SAMPLER_TYPE_TOP_P:
            return "top_p";
        case FUSION_SAMPLER_TYPE_TOP_N_SIGMA:
            return "top_n_sigma";
        case FUSION_SAMPLER_TYPE_MIN_P:
            return "min_p";
        case FUSION_SAMPLER_TYPE_TEMPERATURE:
            return "temperature";
        case FUSION_SAMPLER_TYPE_XTC:
            return "xtc";
        case FUSION_SAMPLER_TYPE_INFILL:
            return "infill";
        case FUSION_SAMPLER_TYPE_PENALTIES:
            return "penalties";
        case FUSION_SAMPLER_TYPE_ADAPTIVE_P:
            return "adaptive_p";
        default:
            return "";
    }
}

std::vector<enum fusion_sampler_type> fusion_sampler_types_from_names(const std::vector<std::string> & names) {
    static const auto sampler_name_map = [] {
        std::unordered_map<std::string, fusion_sampler_type> canonical_name_map{
            { "dry", FUSION_SAMPLER_TYPE_DRY },
            { "top_k", FUSION_SAMPLER_TYPE_TOP_K },
            { "top_p", FUSION_SAMPLER_TYPE_TOP_P },
            { "top_n_sigma", FUSION_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p", FUSION_SAMPLER_TYPE_TYPICAL_P },
            { "min_p", FUSION_SAMPLER_TYPE_MIN_P },
            { "temperature", FUSION_SAMPLER_TYPE_TEMPERATURE },
            { "xtc", FUSION_SAMPLER_TYPE_XTC },
            { "infill", FUSION_SAMPLER_TYPE_INFILL },
            { "penalties", FUSION_SAMPLER_TYPE_PENALTIES },
            { "adaptive_p", FUSION_SAMPLER_TYPE_ADAPTIVE_P }
        };
        std::unordered_map<std::string, fusion_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({ kebab_case, entry.second });
            }
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({ no_dash, entry.second });
            }
        }
        alias_name_map.insert({ "nucleus", FUSION_SAMPLER_TYPE_TOP_P });
        alias_name_map.insert({ "temp", FUSION_SAMPLER_TYPE_TEMPERATURE });
        alias_name_map.insert({ "typ", FUSION_SAMPLER_TYPE_TYPICAL_P });
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<enum fusion_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        FUSION_LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<enum fusion_sampler_type> fusion_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, fusion_sampler_type> sampler_name_map = {
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_DRY), FUSION_SAMPLER_TYPE_DRY },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_TOP_K), FUSION_SAMPLER_TYPE_TOP_K },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_TYPICAL_P), FUSION_SAMPLER_TYPE_TYPICAL_P },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_TOP_P), FUSION_SAMPLER_TYPE_TOP_P },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_TOP_N_SIGMA), FUSION_SAMPLER_TYPE_TOP_N_SIGMA },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_MIN_P), FUSION_SAMPLER_TYPE_MIN_P },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_TEMPERATURE), FUSION_SAMPLER_TYPE_TEMPERATURE },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_XTC), FUSION_SAMPLER_TYPE_XTC },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_INFILL), FUSION_SAMPLER_TYPE_INFILL },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_PENALTIES), FUSION_SAMPLER_TYPE_PENALTIES },
        { fusion_sampler_type_to_chr(FUSION_SAMPLER_TYPE_ADAPTIVE_P), FUSION_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<enum fusion_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            FUSION_LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void fusion_sampling_add_preserved_tokens(fusion_params_sampling & sampling,
                                          const fusion_vocab * vocab,
                                          const fusion_vocab_ops * ops,
                                          const std::vector<std::string> & tokens) {
    FUSION_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = fusion_tokenize(vocab, ops, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void fusion_init_sampler_from_model(fusion_params_sampling & sparams,
                                    const std::function<int32_t(const char *, char *, size_t)> & meta_val_str) {
    const uint64_t config = sparams.user_sampling_config;

    auto get_int32 = [&](const char * key, int32_t & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[64] = { 0 };
        if (meta_val_str(key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            const int32_t v = (int32_t) strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    auto get_float = [&](const char * key, float & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[128] = { 0 };
        if (meta_val_str(key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            const float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    // Sampling sequence
    if (!(config & FUSION_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = { 0 };
        if (meta_val_str("general.sampling.sequence", buf, sizeof(buf)) > 0) {
            std::vector<std::string> sampler_names;
            std::string cur;
            for (const char * p = buf;; ++p) {
                if (*p == ';' || *p == '\0') {
                    if (!cur.empty()) {
                        sampler_names.push_back(cur);
                        cur.clear();
                    }
                    if (*p == '\0') {
                        break;
                    }
                } else {
                    cur += *p;
                }
            }
            if (!sampler_names.empty()) {
                sparams.samplers = fusion_sampler_types_from_names(sampler_names);
            }
        }
    }

    get_int32("general.sampling.top_k", sparams.top_k, FUSION_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float("general.sampling.top_p", sparams.top_p, FUSION_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float("general.sampling.min_p", sparams.min_p, FUSION_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float("general.sampling.xtc_probability", sparams.xtc_probability,
              FUSION_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float("general.sampling.xtc_threshold", sparams.xtc_threshold, FUSION_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float("general.sampling.temp", sparams.temp, FUSION_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32("general.sampling.penalty_last_n", sparams.penalty_last_n, FUSION_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float("general.sampling.penalty_repeat", sparams.penalty_repeat, FUSION_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32("general.sampling.mirostat", sparams.mirostat, FUSION_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float("general.sampling.mirostat_tau", sparams.mirostat_tau, FUSION_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float("general.sampling.mirostat_eta", sparams.mirostat_eta, FUSION_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
}

void fusion_sampling_add_grammar_triggers(fusion_params_sampling & sampling,
                                          const fusion_vocab * vocab,
                                          const fusion_vocab_ops * ops,
                                          std::vector<fusion_grammar_trigger> triggers) {
    FUSION_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == FUSION_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = fusion_tokenize(vocab, ops, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(),
                              (fusion_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                fusion_grammar_trigger token_trigger;
                token_trigger.type = FUSION_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({ FUSION_GRAMMAR_TRIGGER_TYPE_WORD, word });
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
