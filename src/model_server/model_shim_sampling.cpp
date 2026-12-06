// FUSION-SERVER-SHIM (L3 debt): stub sampler behind model_shim_sampling.h.

#include "model_shim_sampling.h"

#include <algorithm>

fusion_common_sampler * fusion_common_sampler_init(const fusion_model *, fusion_common_params_sampling & params) {
    auto * gsmpl = new fusion_common_sampler();
    gsmpl->params = params;
    gsmpl->seed = params.seed;
    return gsmpl;
}

void fusion_common_sampler_free(fusion_common_sampler * gsmpl) {
    delete gsmpl;
}

void fusion_common_sampler_accept(fusion_common_sampler * gsmpl, fusion_model_token token, bool) {
    if (gsmpl != nullptr) {
        gsmpl->prev.push_back(token);
    }
}

void fusion_common_sampler_reset(fusion_common_sampler * gsmpl) {
    if (gsmpl != nullptr) {
        gsmpl->prev.clear();
        gsmpl->candidates_storage.clear();
        gsmpl->candidates = {nullptr, 0, -1, false};
    }
}

fusion_common_sampler * fusion_common_sampler_clone(fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr) {
        return nullptr;
    }
    auto * copy = new fusion_common_sampler(*gsmpl);
    copy->candidates.data = copy->candidates_storage.data();
    return copy;
}

void fusion_common_sampler_copy(const fusion_common_sampler * src, fusion_common_sampler * dst) {
    if (src != nullptr && dst != nullptr) {
        *dst = *src;
        dst->candidates.data = dst->candidates_storage.data();
    }
}

void fusion_common_perf_print(const fusion_model_context *, const fusion_common_sampler *) {}

fusion_model_sampler * fusion_common_sampler_get(const fusion_common_sampler *) {
    return nullptr;
}

fusion_model_token fusion_common_sampler_sample(fusion_common_sampler * gsmpl, fusion_model_context *, int, bool) {
    if (gsmpl == nullptr || gsmpl->candidates_storage.empty()) {
        return FUSION_MODEL_TOKEN_NULL;
    }
    return gsmpl->candidates_storage[0].id;
}

std::vector<fusion_model_token> fusion_common_sampler_sample_and_accept_n(fusion_common_sampler * gsmpl, fusion_model_context * ctx, const std::vector<int> & idxs, const fusion_model_tokens &, bool grammar_first) {
    std::vector<fusion_model_token> out;
    for (int idx : idxs) {
        out.push_back(fusion_common_sampler_sample(gsmpl, ctx, idx, grammar_first));
    }
    if (out.empty()) {
        out.push_back(FUSION_MODEL_TOKEN_NULL);
    }
    return out;
}

std::vector<fusion_model_token> fusion_common_sampler_sample_and_accept_n_rejection(fusion_common_sampler * gsmpl, fusion_model_context * ctx, const std::vector<int> & idxs, const fusion_model_tokens & draft, const std::vector<std::vector<fusion_model_token_data>> &, bool grammar_first) {
    return fusion_common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

std::vector<fusion_model_token> fusion_common_sampler_sample_and_accept_n(fusion_common_sampler * gsmpl, fusion_model_context * ctx, const fusion_model_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); i++) {
        idxs[i] = (int) i;
    }
    return fusion_common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t fusion_common_sampler_get_seed(const fusion_common_sampler * gsmpl) {
    return gsmpl ? gsmpl->seed : 0;
}

bool fusion_common_sampler_reasoning_budget_force(fusion_common_sampler *) {
    return false;
}

fusion_model_token_data_array * fusion_common_sampler_get_candidates(fusion_common_sampler * gsmpl, bool do_sort) {
    if (gsmpl == nullptr) {
        static fusion_model_token_data_array empty {nullptr, 0, -1, false};
        return &empty;
    }
    gsmpl->candidates.data = gsmpl->candidates_storage.data();
    gsmpl->candidates.size = gsmpl->candidates_storage.size();
    if (do_sort) {
        std::sort(gsmpl->candidates_storage.begin(), gsmpl->candidates_storage.end(),
                  [](const fusion_model_token_data & a, const fusion_model_token_data & b) { return a.p > b.p; });
        gsmpl->candidates.sorted = true;
    }
    return &gsmpl->candidates;
}

fusion_model_token fusion_common_sampler_last(const fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr || gsmpl->prev.empty()) {
        return FUSION_MODEL_TOKEN_NULL;
    }
    return gsmpl->prev.back();
}

std::string fusion_common_sampler_print(const fusion_common_sampler * gsmpl) {
    if (gsmpl == nullptr) {
        return "";
    }
    return gsmpl->params.print();
}

std::string fusion_common_sampler_prev_str(fusion_common_sampler *, fusion_model_context *, int) {
    return "";
}

char fusion_common_sampler_type_to_chr(fusion_common_sampler_type cnstr) {
    switch (cnstr) {
        case FUSION_COMMON_SAMPLER_TYPE_TOP_K:        return 'k';
        case FUSION_COMMON_SAMPLER_TYPE_TOP_P:        return 'p';
        case FUSION_COMMON_SAMPLER_TYPE_MIN_P:        return 'm';
        case FUSION_COMMON_SAMPLER_TYPE_TEMPERATURE:  return 't';
        case FUSION_COMMON_SAMPLER_TYPE_TYPICAL_P:    return 'y';
        case FUSION_COMMON_SAMPLER_TYPE_XTC:          return 'x';
        case FUSION_COMMON_SAMPLER_TYPE_PENALTIES:    return 'f';
        case FUSION_COMMON_SAMPLER_TYPE_DRY:          return 'd';
        case FUSION_COMMON_SAMPLER_TYPE_TOP_N_SIGMA:  return 's';
        case FUSION_COMMON_SAMPLER_TYPE_ADAPTIVE_P:   return 'a';
        case FUSION_COMMON_SAMPLER_TYPE_INFILL:       return 'i';
        default:                                      return '?';
    }
}

std::string fusion_common_sampler_type_to_str(fusion_common_sampler_type cnstr) {
    switch (cnstr) {
        case FUSION_COMMON_SAMPLER_TYPE_NONE:        return "none";
        case FUSION_COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case FUSION_COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case FUSION_COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case FUSION_COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case FUSION_COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typical_p";
        case FUSION_COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case FUSION_COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case FUSION_COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case FUSION_COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case FUSION_COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        case FUSION_COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        default:                                     return "unknown";
    }
}

std::vector<fusion_common_sampler_type> fusion_common_sampler_types_from_names(const std::vector<std::string> & names) {
    std::vector<fusion_common_sampler_type> out;
    for (const auto & name : names) {
        fusion_common_sampler_type found = FUSION_COMMON_SAMPLER_TYPE_NONE;
        for (int v = 0; v <= (int) FUSION_COMMON_SAMPLER_TYPE_ADAPTIVE_P; v++) {
            auto t = (fusion_common_sampler_type) v;
            if (fusion_common_sampler_type_to_str(t) == name) {
                found = t;
                break;
            }
        }
        if (found != FUSION_COMMON_SAMPLER_TYPE_NONE) {
            out.push_back(found);
        }
    }
    return out;
}

std::vector<fusion_common_sampler_type> fusion_common_sampler_types_from_chars(const std::string & chars) {
    std::vector<fusion_common_sampler_type> out;
    for (char c : chars) {
        fusion_common_sampler_type found = FUSION_COMMON_SAMPLER_TYPE_NONE;
        for (int v = 0; v <= (int) FUSION_COMMON_SAMPLER_TYPE_ADAPTIVE_P; v++) {
            auto t = (fusion_common_sampler_type) v;
            if (fusion_common_sampler_type_to_chr(t) == c) {
                found = t;
                break;
            }
        }
        if (found != FUSION_COMMON_SAMPLER_TYPE_NONE) {
            out.push_back(found);
        }
    }
    return out;
}

void fusion_common_sampling_add_preserved_tokens(fusion_common_params_sampling &, const fusion_model_vocab *, const std::vector<std::string> &) {}

void fusion_common_sampling_add_grammar_triggers(fusion_common_params_sampling &, const fusion_model_vocab *, std::vector<fusion_common_grammar_trigger>) {}

fusion_model_sampler * fusion_model_sampler_init_llg(const fusion_model_vocab *, const char *, const char *) {
    return nullptr;
}
