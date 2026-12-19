// FUSION-SERVER-SAMPLING: real sampler behind model_shim_sampling.h.
//
// Every entry point delegates to the fusion-common sampler
// (src/common/fusion_sampling.cpp) over the seam ops tables
// (src/common/fusion_core_seam_bindings.cpp). The server shim converts
// its fusion_common_params_sampling into fusion_params_sampling once at
// sampler creation (OPT-SRVGEN-3: the fusion-common sampler chain is
// built once per slot task and reused for every generated token).
// fusion_context_set_logits() is (re)issued from the runtime's per-position
// executor logits immediately before each sample, so sampled positions in
// a multi-token batch stay exact even though the seam context holds one
// candidate array at a time.

#include "model_shim_sampling.h"

#include "context/fusion_context.h"
#include "fusion/common/fusion_core_seam_bindings.h"
#include "fusion/common/fusion_sampler.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace {

fusion_params_sampling convert_sampling_params(const fusion_common_params_sampling & in) {
    fusion_params_sampling out;
    out.seed = in.seed;
    out.n_prev = in.n_prev;
    out.n_probs = in.n_probs;
    out.min_keep = in.min_keep;
    out.top_k = in.top_k;
    out.top_p = in.top_p;
    out.min_p = in.min_p;
    out.xtc_probability = in.xtc_probability;
    out.xtc_threshold = in.xtc_threshold;
    out.typ_p = in.typ_p;
    out.temp = in.temp;
    out.dynatemp_range = in.dynatemp_range;
    out.dynatemp_exponent = in.dynatemp_exponent;
    out.penalty_last_n = in.penalty_last_n;
    out.penalty_repeat = in.penalty_repeat;
    out.penalty_freq = in.penalty_freq;
    out.penalty_present = in.penalty_present;
    out.dry_multiplier = in.dry_multiplier;
    out.dry_base = in.dry_base;
    out.dry_allowed_length = in.dry_allowed_length;
    out.dry_penalty_last_n = in.dry_penalty_last_n;
    out.adaptive_target = in.adaptive_target;
    out.adaptive_decay = in.adaptive_decay;
    out.mirostat = in.mirostat;
    out.top_n_sigma = in.top_n_sigma;
    out.mirostat_tau = in.mirostat_tau;
    out.mirostat_eta = in.mirostat_eta;
    out.ignore_eos = in.ignore_eos;
    out.no_perf = in.no_perf;
    out.timing_per_token = in.timing_per_token;
    out.user_sampling_config = in.user_sampling_config;
    out.dry_sequence_breakers = in.dry_sequence_breakers;
    out.samplers.clear();
    for (auto t : in.samplers) {
        // Enum values are pinned identical between the shim and
        // fusion-common sampler-type enums (gap at 5 retained); NONE
        // entries carry no sampler and are dropped, anything else
        // outside the pinned set is a hard error, never a silent skip.
        switch (t) {
            case FUSION_COMMON_SAMPLER_TYPE_NONE:
                break;
            case FUSION_COMMON_SAMPLER_TYPE_DRY:
            case FUSION_COMMON_SAMPLER_TYPE_TOP_K:
            case FUSION_COMMON_SAMPLER_TYPE_TOP_P:
            case FUSION_COMMON_SAMPLER_TYPE_MIN_P:
            case FUSION_COMMON_SAMPLER_TYPE_TYPICAL_P:
            case FUSION_COMMON_SAMPLER_TYPE_TEMPERATURE:
            case FUSION_COMMON_SAMPLER_TYPE_XTC:
            case FUSION_COMMON_SAMPLER_TYPE_INFILL:
            case FUSION_COMMON_SAMPLER_TYPE_PENALTIES:
            case FUSION_COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
            case FUSION_COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                out.samplers.push_back(static_cast<fusion_sampler_type>(t));
                break;
            default:
                throw std::invalid_argument("fusion_common_sampler_init: unknown sampler type value " +
                                            std::to_string(static_cast<int>(t)));
        }
    }
    // fusion_grammar's (type, grammar) constructor asserts against the
    // NONE/empty pair; "no grammar" is the default-constructed value.
    const auto grammar_type = static_cast<fusion_grammar_type>(in.grammar.type);
    out.grammar = (grammar_type == FUSION_GRAMMAR_TYPE_NONE && in.grammar.grammar.empty()) ?
                      fusion_grammar() :
                      fusion_grammar(grammar_type, in.grammar.grammar);
    out.grammar_lazy = in.grammar_lazy;
    out.grammar_triggers.clear();
    for (const auto & trigger : in.grammar_triggers) {
        fusion_grammar_trigger t;
        t.type = static_cast<fusion_grammar_trigger_type>(trigger.type);
        t.value = trigger.value;
        t.token = trigger.token;
        out.grammar_triggers.push_back(std::move(t));
    }
    out.json_schema = in.json_schema;
    out.preserved_tokens.clear();
    for (auto token : in.preserved_tokens) {
        out.preserved_tokens.insert(token);
    }
    auto convert_bias = [](const std::vector<fusion_model_logit_bias> & src) {
        std::vector<fusion_logit_bias> dst;
        dst.reserve(src.size());
        for (const auto & b : src) {
            dst.push_back(fusion_logit_bias{ b.token, b.bias });
        }
        return dst;
    };
    out.logit_bias = convert_bias(in.logit_bias);
    out.logit_bias_eog = convert_bias(in.logit_bias_eog);
    out.generation_prompt = in.generation_prompt;
    out.reasoning_budget_tokens = in.reasoning_budget_tokens;
    out.reasoning_budget_start = in.reasoning_budget_start;
    out.reasoning_budget_end = in.reasoning_budget_end;
    out.reasoning_budget_forced = in.reasoning_budget_forced;
    out.reasoning_budget_message = in.reasoning_budget_message;
    out.reasoning_control = in.reasoning_control;
    out.backend_sampling = in.backend_sampling;
    return out;
}

void refresh_candidates(fusion_common_sampler * gsmpl) {
    gsmpl->candidates_storage.clear();
    gsmpl->candidates = { nullptr, 0, -1, false };
    if (gsmpl->real == nullptr) {
        return;
    }
    fusion_token_data_array * cur = fusion_sampler_get_candidates(gsmpl->real, false);
    if (cur == nullptr || cur->data == nullptr) {
        return;
    }
    gsmpl->candidates_storage.reserve(cur->size);
    for (size_t i = 0; i < cur->size; ++i) {
        gsmpl->candidates_storage.push_back(
            fusion_model_token_data{ cur->data[i].id, cur->data[i].logit, cur->data[i].p });
    }
    gsmpl->candidates = { gsmpl->candidates_storage.data(), gsmpl->candidates_storage.size(), cur->selected,
                          cur->sorted };
}

}  // namespace

fusion_common_sampler * fusion_common_sampler_init(const fusion_model * model, fusion_common_params_sampling & params) {
    auto * gsmpl = new fusion_common_sampler();
    gsmpl->params = params;
    gsmpl->seed = params.seed;
    fusion_params_sampling common_params = convert_sampling_params(params);
    const fusion_model_vocab * vocab = model != nullptr ? fusion_model_model_get_vocab(model) : nullptr;
    const fusion_vocab * seam_vocab = fusion_model_vocab_seam(vocab);
    // fusion_sampler_init throws on invalid sampling params / unparsable
    // grammar, matching the fusion-common contract; do not swallow it.
    gsmpl->real = fusion_sampler_init(const_cast<fusion_model *>(model), seam_vocab, fusion_core_seam_vocab_ops(),
                                      common_params, fusion_core_seam_sampler_ops());
    gsmpl->seed = fusion_sampler_get_seed(gsmpl->real);
    return gsmpl;
}

void fusion_common_sampler_free(fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr) {
        return;
    }
    fusion_sampler_free(gsmpl->real);
    delete gsmpl;
}

void fusion_common_sampler_accept(fusion_common_sampler * gsmpl, fusion_model_token token, bool is_generated) {
    if (gsmpl == nullptr) {
        return;
    }
    gsmpl->prev.push_back(token);
    if (gsmpl->real != nullptr) {
        fusion_sampler_accept(gsmpl->real, token, is_generated);
    }
}

void fusion_common_sampler_reset(fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr) {
        return;
    }
    gsmpl->prev.clear();
    gsmpl->candidates_storage.clear();
    gsmpl->candidates = { nullptr, 0, -1, false };
    if (gsmpl->real != nullptr) {
        fusion_sampler_reset(gsmpl->real);
    }
}

fusion_common_sampler * fusion_common_sampler_clone(fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr) {
        return nullptr;
    }
    auto * copy = new fusion_common_sampler();
    copy->params = gsmpl->params;
    copy->candidates_storage = gsmpl->candidates_storage;
    copy->prev = gsmpl->prev;
    copy->seed = gsmpl->seed;
    copy->candidates = { copy->candidates_storage.data(), copy->candidates_storage.size(), gsmpl->candidates.selected,
                         gsmpl->candidates.sorted };
    copy->real = gsmpl->real != nullptr ? fusion_sampler_clone(gsmpl->real) : nullptr;
    return copy;
}

void fusion_common_sampler_copy(const fusion_common_sampler * src, fusion_common_sampler * dst) {
    if (src == nullptr || dst == nullptr || src == dst) {
        return;
    }
    if (src->real != nullptr && dst->real != nullptr) {
        fusion_sampler_copy(src->real, dst->real);
    }
    dst->params = src->params;
    dst->prev = src->prev;
    dst->seed = src->seed;
    dst->candidates_storage = src->candidates_storage;
    dst->candidates = { dst->candidates_storage.data(), dst->candidates_storage.size(), src->candidates.selected,
                        src->candidates.sorted };
}

void fusion_common_perf_print(const fusion_model_context * ctx, const fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr || gsmpl->real == nullptr) {
        return;
    }
    fusion_perf_print(ctx != nullptr ? fusion_model_context_seam(const_cast<fusion_model_context *>(ctx)) : nullptr,
                      gsmpl->real);
}

fusion_model_sampler * fusion_common_sampler_get(const fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr || gsmpl->real == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<fusion_model_sampler *>(fusion_sampler_get(gsmpl->real));
}

fusion_model_token
fusion_common_sampler_sample(fusion_common_sampler * gsmpl, fusion_model_context * ctx, int idx, bool grammar_first) {
    if (gsmpl == nullptr || gsmpl->real == nullptr || ctx == nullptr) {
        std::fprintf(stderr,
                     "fusion_common_sampler_sample: missing sampler or context at idx %d "
                     "(cannot sample without executor logits)\n",
                     idx);
        return FUSION_MODEL_TOKEN_NULL;
    }
    fusion_context * seam_ctx = fusion_model_context_seam(ctx);
    const float * logits = fusion_model_get_logits_ith(ctx, idx);
    const uint32_t n_logits = fusion_model_get_sampled_logits_count_ith(ctx, idx);
    if (seam_ctx == nullptr || logits == nullptr || n_logits == 0) {
        std::fprintf(stderr,
                     "fusion_common_sampler_sample: no executor logits at idx %d "
                     "(decode produced no output for this position)\n",
                     idx);
        return FUSION_MODEL_TOKEN_NULL;
    }
    if (!fusion_context_set_logits(seam_ctx, logits, static_cast<int32_t>(n_logits))) {
        std::fprintf(stderr, "fusion_common_sampler_sample: fusion_context_set_logits rejected %u logits at idx %d\n",
                     n_logits, idx);
        return FUSION_MODEL_TOKEN_NULL;
    }
    const fusion_model_token token = fusion_sampler_sample(gsmpl->real, seam_ctx, 0, grammar_first);
    refresh_candidates(gsmpl);
    if (token != FUSION_MODEL_TOKEN_NULL) {
        fusion_model_context_record_sampled(ctx, idx, token);
    }
    return token;
}

std::vector<fusion_model_token> fusion_common_sampler_sample_and_accept_n(fusion_common_sampler * gsmpl,
                                                                          fusion_model_context * ctx,
                                                                          const std::vector<int> & idxs,
                                                                          const fusion_model_tokens &,
                                                                          bool grammar_first) {
    // Speculative verification is unreachable with the tiny runtime
    // (can_seq_rm == NO disables the spec context), but keep this entry
    // correct by sampling each position in turn through the real sampler.
    std::vector<fusion_model_token> out;
    out.reserve(idxs.size());
    for (int idx : idxs) {
        const fusion_model_token token = fusion_common_sampler_sample(gsmpl, ctx, idx, grammar_first);
        out.push_back(token);
        if (token != FUSION_MODEL_TOKEN_NULL) {
            fusion_common_sampler_accept(gsmpl, token, true);
        }
    }
    return out;
}

std::vector<fusion_model_token>
fusion_common_sampler_sample_and_accept_n_rejection(fusion_common_sampler * gsmpl,
                                                    fusion_model_context * ctx,
                                                    const std::vector<int> & idxs,
                                                    const fusion_model_tokens & draft,
                                                    const std::vector<std::vector<fusion_model_token_data>> &,
                                                    bool grammar_first) {
    // Rejection verification needs draft distributions from a draft
    // context, which the tiny runtime does not provide; fall back to the
    // plain per-position sample-and-accept loop (labeled limitation, the
    // speculative path itself is disabled for this runtime).
    std::fprintf(stderr,
                 "fusion_common_sampler_sample_and_accept_n_rejection: draft probabilities unavailable "
                 "in the tiny runtime; falling back to per-position sampling\n");
    return fusion_common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

std::vector<fusion_model_token> fusion_common_sampler_sample_and_accept_n(fusion_common_sampler * gsmpl,
                                                                          fusion_model_context * ctx,
                                                                          const fusion_model_tokens & draft,
                                                                          bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); i++) {
        idxs[i] = (int) i;
    }
    return fusion_common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t fusion_common_sampler_get_seed(const fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr) {
        return 0;
    }
    return gsmpl->real != nullptr ? fusion_sampler_get_seed(gsmpl->real) : gsmpl->seed;
}

bool fusion_common_sampler_reasoning_budget_force(fusion_common_sampler *) {
    // The fusion-common sampler slice dropped the reasoning-budget
    // sampler (documented in fusion_sampler.h); there is nothing to force.
    return false;
}

fusion_model_token_data_array * fusion_common_sampler_get_candidates(fusion_common_sampler * gsmpl, bool do_sort) {
    if (gsmpl == nullptr) {
        static fusion_model_token_data_array empty{ nullptr, 0, -1, false };
        return &empty;
    }
    if (gsmpl->real != nullptr) {
        fusion_token_data_array * cur = fusion_sampler_get_candidates(gsmpl->real, false);
        if (cur != nullptr && cur->data != nullptr) {
            gsmpl->candidates_storage.clear();
            gsmpl->candidates_storage.reserve(cur->size);
            for (size_t i = 0; i < cur->size; ++i) {
                gsmpl->candidates_storage.push_back(
                    fusion_model_token_data{ cur->data[i].id, cur->data[i].logit, cur->data[i].p });
            }
            gsmpl->candidates = { gsmpl->candidates_storage.data(), gsmpl->candidates_storage.size(), cur->selected,
                                  cur->sorted };
        }
    }
    if (do_sort) {
        if (gsmpl->candidates.selected >= 0 &&
            static_cast<size_t>(gsmpl->candidates.selected) < gsmpl->candidates_storage.size()) {
            const fusion_model_token sel =
                gsmpl->candidates_storage[static_cast<size_t>(gsmpl->candidates.selected)].id;
            std::sort(gsmpl->candidates_storage.begin(), gsmpl->candidates_storage.end(),
                      [](const fusion_model_token_data & a, const fusion_model_token_data & b) { return a.p > b.p; });
            for (size_t i = 0; i < gsmpl->candidates_storage.size(); ++i) {
                if (gsmpl->candidates_storage[i].id == sel) {
                    gsmpl->candidates.selected = static_cast<int64_t>(i);
                    break;
                }
            }
        } else {
            std::sort(gsmpl->candidates_storage.begin(), gsmpl->candidates_storage.end(),
                      [](const fusion_model_token_data & a, const fusion_model_token_data & b) { return a.p > b.p; });
        }
        gsmpl->candidates.sorted = true;
    }
    gsmpl->candidates.data = gsmpl->candidates_storage.data();
    gsmpl->candidates.size = gsmpl->candidates_storage.size();
    return &gsmpl->candidates;
}

fusion_model_token fusion_common_sampler_last(const fusion_common_sampler * gsmpl) {
    return gsmpl != nullptr && !gsmpl->prev.empty() ? gsmpl->prev.back() : FUSION_MODEL_TOKEN_NULL;
}

std::string fusion_common_sampler_print(const fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr) {
        return "";
    }
    return gsmpl->real != nullptr ? fusion_sampler_print(gsmpl->real) : gsmpl->params.print();
}

std::string fusion_common_sampler_prev_str(fusion_common_sampler * gsmpl, fusion_model_context * ctx, int n) {
    if (gsmpl == nullptr || gsmpl->real == nullptr) {
        return "";
    }
    return fusion_sampler_prev_str(gsmpl->real, ctx != nullptr ? fusion_model_context_seam(ctx) : nullptr, n);
}

char fusion_common_sampler_type_to_chr(fusion_common_sampler_type cnstr) {
    return fusion_sampler_type_to_chr(static_cast<fusion_sampler_type>(cnstr));
}

std::string fusion_common_sampler_type_to_str(fusion_common_sampler_type cnstr) {
    return fusion_sampler_type_to_str(static_cast<fusion_sampler_type>(cnstr));
}

std::vector<fusion_common_sampler_type> fusion_common_sampler_types_from_names(const std::vector<std::string> & names) {
    std::vector<fusion_common_sampler_type> out;
    for (auto t : fusion_sampler_types_from_names(names)) {
        out.push_back(static_cast<fusion_common_sampler_type>(t));
    }
    return out;
}

std::vector<fusion_common_sampler_type> fusion_common_sampler_types_from_chars(const std::string & chars) {
    std::vector<fusion_common_sampler_type> out;
    for (auto t : fusion_sampler_types_from_chars(chars)) {
        out.push_back(static_cast<fusion_common_sampler_type>(t));
    }
    return out;
}

void fusion_common_init_sampler_from_model(fusion_common_params_sampling & sampling,
                                           const std::function<int32_t(const char *, char *, size_t)> & meta_val_str) {
    fusion_params_sampling common_params = convert_sampling_params(sampling);
    const std::vector<fusion_sampler_type> samplers_before = common_params.samplers;
    fusion_init_sampler_from_model(common_params, meta_val_str);
    // Copy back only the fields meta ingestion may change. Sampler types
    // are pinned-identical across the two enums, so reverse-cast directly;
    // keep the original list when ingestion left it unchanged (the forward
    // conversion drops NONE entries, which must not be lost by accident).
    sampling.top_k = common_params.top_k;
    sampling.top_p = common_params.top_p;
    sampling.min_p = common_params.min_p;
    sampling.xtc_probability = common_params.xtc_probability;
    sampling.xtc_threshold = common_params.xtc_threshold;
    sampling.temp = common_params.temp;
    sampling.penalty_last_n = common_params.penalty_last_n;
    sampling.penalty_repeat = common_params.penalty_repeat;
    sampling.mirostat = common_params.mirostat;
    sampling.mirostat_tau = common_params.mirostat_tau;
    sampling.mirostat_eta = common_params.mirostat_eta;
    if (common_params.samplers != samplers_before) {
        sampling.samplers.clear();
        for (auto t : common_params.samplers) {
            sampling.samplers.push_back(static_cast<fusion_common_sampler_type>(t));
        }
    }
}

void fusion_common_sampling_add_preserved_tokens(fusion_common_params_sampling & sampling,
                                                 const fusion_model_vocab * vocab,
                                                 const std::vector<std::string> & tokens) {
    const fusion_vocab * seam_vocab = fusion_model_vocab_seam(vocab);
    if (seam_vocab == nullptr) {
        std::fprintf(stderr, "fusion_common_sampling_add_preserved_tokens: null vocab, preserved tokens not added\n");
        return;
    }
    fusion_params_sampling common_params = convert_sampling_params(sampling);
    fusion_sampling_add_preserved_tokens(common_params, seam_vocab, fusion_core_seam_vocab_ops(), tokens);
    sampling.preserved_tokens = common_params.preserved_tokens;
}

void fusion_common_sampling_add_grammar_triggers(fusion_common_params_sampling & sampling,
                                                 const fusion_model_vocab * vocab,
                                                 std::vector<fusion_common_grammar_trigger> triggers) {
    const fusion_vocab * seam_vocab = fusion_model_vocab_seam(vocab);
    if (seam_vocab == nullptr) {
        std::fprintf(stderr, "fusion_common_sampling_add_grammar_triggers: null vocab, triggers not added\n");
        return;
    }
    fusion_params_sampling common_params = convert_sampling_params(sampling);
    std::vector<fusion_grammar_trigger> common_triggers;
    common_triggers.reserve(triggers.size());
    for (auto & trigger : triggers) {
        fusion_grammar_trigger t;
        t.type = static_cast<fusion_grammar_trigger_type>(trigger.type);
        t.value = trigger.value;
        t.token = trigger.token;
        common_triggers.push_back(std::move(t));
    }
    fusion_sampling_add_grammar_triggers(common_params, seam_vocab, fusion_core_seam_vocab_ops(),
                                         std::move(common_triggers));
    sampling.grammar_triggers = triggers;
    sampling.preserved_tokens = common_params.preserved_tokens;
    // The fusion-common helper may have converted word triggers to token
    // triggers inside its own copy; mirror preserved tokens back (done
    // above) and keep the server-side trigger list as the caller passed
    // it until sampler creation re-converts it.
}

fusion_model_sampler *
fusion_model_sampler_init_llg(const fusion_model_vocab * vocab, const char * grammar_kind, const char * grammar_data) {
    if (grammar_data == nullptr || grammar_data[0] == '\0') {
        return nullptr;
    }
    if (grammar_kind != nullptr && std::string(grammar_kind) != "gbnf") {
        std::fprintf(stderr,
                     "fusion_model_sampler_init_llg: grammar kind '%s' is not supported in Fusion "
                     "(only GBNF via the seam grammar sampler)\n",
                     grammar_kind);
        return nullptr;
    }
    const fusion_vocab * seam_vocab = fusion_model_vocab_seam(vocab);
    fusion_core_sampler * grmr = fusion_core_seam_sampler_ops()->init_grammar(seam_vocab, grammar_data, "root");
    return reinterpret_cast<fusion_model_sampler *>(grmr);
}
