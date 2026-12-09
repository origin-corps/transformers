#pragma once

// FUSION-SERVER-SAMPLING: sampling surface consumed by the model server.
//
// Generation wiring (slice/server-generation): the stub chain is gone.
// fusion_common_sampler now wraps the real fusion-common sampler
// (struct fusion_sampler, src/common/fusion_sampling.cpp) built over the
// seam ops tables (src/common/fusion_core_seam_bindings.cpp). Sampling
// reads executor logits that the runtime pushed into the seam context
// with fusion_context_set_logits(); this header's params type is the
// server shim's fusion_common_params_sampling, converted field-by-field
// to fusion_params_sampling at sampler creation. The wrapper struct
// keeps the server-visible fields (params, prev history, last candidate
// snapshot) that the slot machine reads through the accessors below.

#include "model_shim_common.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

struct fusion_sampler; // fusion-common sampler (fusion_sampler.h)

struct fusion_common_sampler {
    fusion_common_params_sampling params;
    std::vector<fusion_model_token_data> candidates_storage;
    fusion_model_token_data_array candidates {nullptr, 0, -1, false};
    std::vector<fusion_model_token> prev;
    uint32_t seed = 0;
    fusion_sampler * real = nullptr; // owned fusion-common sampler
};

fusion_common_sampler * fusion_common_sampler_init(const fusion_model * model, fusion_common_params_sampling & params);
void fusion_common_sampler_free(fusion_common_sampler * gsmpl);
void fusion_common_sampler_accept(fusion_common_sampler * gsmpl, fusion_model_token token, bool is_generated);
void fusion_common_sampler_reset(fusion_common_sampler * gsmpl);
fusion_common_sampler * fusion_common_sampler_clone(fusion_common_sampler * gsmpl);
void fusion_common_sampler_copy(const fusion_common_sampler * src, fusion_common_sampler * dst);
void fusion_common_perf_print(const fusion_model_context * ctx, const fusion_common_sampler * gsmpl);
fusion_model_sampler * fusion_common_sampler_get(const fusion_common_sampler * gsmpl);
fusion_model_token fusion_common_sampler_sample(fusion_common_sampler * gsmpl, fusion_model_context * ctx, int idx, bool grammar_first = false);
std::vector<fusion_model_token> fusion_common_sampler_sample_and_accept_n(fusion_common_sampler * gsmpl, fusion_model_context * ctx, const std::vector<int> & idxs, const fusion_model_tokens & draft, bool grammar_first = false);
std::vector<fusion_model_token> fusion_common_sampler_sample_and_accept_n_rejection(fusion_common_sampler * gsmpl, fusion_model_context * ctx, const std::vector<int> & idxs, const fusion_model_tokens & draft, const std::vector<std::vector<fusion_model_token_data>> & draft_q, bool grammar_first = false);
std::vector<fusion_model_token> fusion_common_sampler_sample_and_accept_n(fusion_common_sampler * gsmpl, fusion_model_context * ctx, const fusion_model_tokens & draft, bool grammar_first = false);
uint32_t fusion_common_sampler_get_seed(const fusion_common_sampler * gsmpl);
bool fusion_common_sampler_reasoning_budget_force(fusion_common_sampler * gsmpl);
fusion_model_token_data_array * fusion_common_sampler_get_candidates(fusion_common_sampler * gsmpl, bool do_sort);
fusion_model_token fusion_common_sampler_last(const fusion_common_sampler * gsmpl);
std::string fusion_common_sampler_print(const fusion_common_sampler * gsmpl);
std::string fusion_common_sampler_prev_str(fusion_common_sampler * gsmpl, fusion_model_context * ctx, int n);
char fusion_common_sampler_type_to_chr(fusion_common_sampler_type cnstr);
std::string fusion_common_sampler_type_to_str(fusion_common_sampler_type cnstr);
std::vector<fusion_common_sampler_type> fusion_common_sampler_types_from_names(const std::vector<std::string> & names);
std::vector<fusion_common_sampler_type> fusion_common_sampler_types_from_chars(const std::string & chars);
// Apply GGUF sampling-meta defaults (general.sampling.*) to shim sampling
// params for fields the user did not set, mirroring pinned
// common_init_sampler_from_model. meta_val_str(key, buf, size) returns the
// value length (> 0) or <= 0 when absent.
void fusion_common_init_sampler_from_model(fusion_common_params_sampling & sampling,
                                           const std::function<int32_t(const char *, char *, size_t)> & meta_val_str);
void fusion_common_sampling_add_preserved_tokens(fusion_common_params_sampling & sampling, const fusion_model_vocab * vocab, const std::vector<std::string> & tokens);
void fusion_common_sampling_add_grammar_triggers(fusion_common_params_sampling & sampling, const fusion_model_vocab * vocab, std::vector<fusion_common_grammar_trigger> triggers);
fusion_model_sampler * fusion_model_sampler_init_llg(const fusion_model_vocab * vocab, const char * grammar_kind, const char * grammar_data);

struct fusion_common_sampler_deleter {
    void operator()(fusion_common_sampler * s) { fusion_common_sampler_free(s); }
};
using fusion_common_sampler_ptr = std::unique_ptr<fusion_common_sampler, fusion_common_sampler_deleter>;
