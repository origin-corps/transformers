#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/sampling.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// The common sampler wraps a core sampler chain: grammar support, custom
// sampler logic from the parameters, accepted-token history and perf hooks.
// Deviations from the pinned signatures, all forced by the slice boundary:
//  - core sampler/context/model types are the fusion_core_seam.h types and
//    every core call goes through the fusion_core_sampler_ops table (the
//    concrete engine is the core/grammar slices);
//  - fusion_sampler_init takes that ops table explicitly;
//  - the guidance-sampler init and the reasoning-budget sampler are dropped
//    in this slice (reasoning-budget parameters stay plain data in
//    fusion_params_sampling).

#include "fusion/common/fusion_core_seam.h"
#include "fusion/common/fusion_params.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

struct fusion_sampler;

// note: can mutate params in some cases
struct fusion_sampler * fusion_sampler_init(
        const struct fusion_model * model,
        const struct fusion_vocab * vocab,
        const fusion_vocab_ops * vops,
        struct fusion_params_sampling & params,
        const fusion_core_sampler_ops * ops);

void fusion_sampler_free(struct fusion_sampler * gsmpl);

// if is_generated is true, the token is accepted by the sampling chain and the grammar sampler
void                    fusion_sampler_accept(struct fusion_sampler * gsmpl, fusion_token token, bool is_generated);
void                    fusion_sampler_reset (struct fusion_sampler * gsmpl);
struct fusion_sampler * fusion_sampler_clone (struct fusion_sampler * gsmpl);
void                    fusion_sampler_copy  (const struct fusion_sampler * src, struct fusion_sampler * dst);

// arguments can be nullptr to skip printing (uses the ops perf hook if set)
void fusion_perf_print(const struct fusion_context * ctx, const struct fusion_sampler * gsmpl);

// get the underlying core sampler chain
struct fusion_core_sampler * fusion_sampler_get(const struct fusion_sampler * gsmpl);

// extended sampling implementation:
// - get candidates from the context (via ops)
// - apply the configured sampler chain
// - check if the token fits the grammar (if any)
// - if not: resample by first applying the grammar constraints and then sampling again (slower path)
// if grammar_first is true, the grammar is applied before the samplers (slower)
fusion_token fusion_sampler_sample(struct fusion_sampler * gsmpl, struct fusion_context * ctx, int idx, bool grammar_first = false);

// generalized versions will cross-reference the sampled tokens with a batch of draft tokens
std::vector<fusion_token> fusion_sampler_sample_and_accept_n(struct fusion_sampler * gsmpl, struct fusion_context * ctx, const std::vector<int> & idxs, const fusion_tokens & draft, bool grammar_first = false);
std::vector<fusion_token> fusion_sampler_sample_and_accept_n_rejection(struct fusion_sampler * gsmpl, struct fusion_context * ctx, const std::vector<int> & idxs, const fusion_tokens & draft, const std::vector<std::vector<fusion_token_data>> & draft_q, bool grammar_first = false);
std::vector<fusion_token> fusion_sampler_sample_and_accept_n(struct fusion_sampler * gsmpl, struct fusion_context * ctx, const fusion_tokens & draft, bool grammar_first = false);

uint32_t fusion_sampler_get_seed(const struct fusion_sampler * gsmpl);

// helpers
fusion_token_data_array * fusion_sampler_get_candidates(struct fusion_sampler * gsmpl, bool do_sort);
fusion_token fusion_sampler_last(const struct fusion_sampler * gsmpl);
std::string fusion_sampler_print(const struct fusion_sampler * gsmpl);
std::string fusion_sampler_prev_str(fusion_sampler * gsmpl, fusion_context * ctx, int n);

char        fusion_sampler_type_to_chr(enum fusion_sampler_type cnstr);
std::string fusion_sampler_type_to_str(enum fusion_sampler_type cnstr);
std::vector<enum fusion_sampler_type> fusion_sampler_types_from_names(const std::vector<std::string> & names);
std::vector<enum fusion_sampler_type> fusion_sampler_types_from_chars(const std::string & chars);

// add the strings that are a single token in the vocab to the preserved tokens
void fusion_sampling_add_preserved_tokens(fusion_params_sampling & sampling, const fusion_vocab * vocab, const fusion_vocab_ops * ops, const std::vector<std::string> & tokens);

// Apply GGUF sampling-meta defaults (general.sampling.*) to sparams for
// fields the user did not set (user_sampling_config bits win), mirroring
// pinned common_init_sampler_from_model @4f96610(common/common.cpp).
// meta_val_str(key, buf, size) copies the meta value into buf and returns
// its length (> 0), or <= 0 when the key is absent.
void fusion_init_sampler_from_model(fusion_params_sampling & sparams,
                                    const std::function<int32_t(const char *, char *, size_t)> & meta_val_str);

// add grammar triggers, a trigger word that is a single token becomes a token trigger and must be a preserved token
void fusion_sampling_add_grammar_triggers(fusion_params_sampling & sampling, const fusion_vocab * vocab, const fusion_vocab_ops * ops, std::vector<fusion_grammar_trigger> triggers);

struct fusion_sampler_deleter {
    void operator()(fusion_sampler * p) { fusion_sampler_free(p); }
};
typedef std::unique_ptr<fusion_sampler, fusion_sampler_deleter> fusion_sampler_ptr;
