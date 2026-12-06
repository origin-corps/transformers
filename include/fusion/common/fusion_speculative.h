#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/speculative.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Pure-logic helpers (type names, n_max, synth rates/probs, output limits,
// base-params derivation) are implemented in fusion_speculative.cpp with
// the pinned logic. The draft/target processing entry points
// (init/process/draft/accept/state and the init-result carrier) need engine
// contexts owned by the core slice; they are declared here with seam
// signatures for that slice to fill and are intentionally not implemented
// in this slice (see docs/fusion-common.md "unknowns").

#include "fusion/common/fusion_core_seam.h"
#include "fusion/common/fusion_params.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct fusion_speculative;
struct fusion_batch;

std::string fusion_speculative_type_name_str(const std::vector<enum fusion_speculative_type> & types);
const char * fusion_speculative_all_types_str();
std::vector<enum fusion_speculative_type> fusion_speculative_types_from_names(const std::vector<std::string> & names);
std::vector<enum fusion_speculative_type> fusion_speculative_types_from_gguf(const std::string & path);
enum fusion_speculative_type fusion_speculative_type_from_name(const std::string & name);
std::string fusion_speculative_type_to_str(enum fusion_speculative_type type);

int32_t fusion_speculative_n_max(const fusion_params_speculative * spec);
int32_t fusion_speculative_n_max(const fusion_speculative * spec);
std::vector<double> fusion_speculative_synth_rates_resolve(const fusion_params_speculative * spec, int32_t n_max);
const std::vector<double> & fusion_speculative_get_synth_probs(const fusion_speculative * spec);

fusion_params fusion_base_params_to_speculative(const fusion_params & params);

struct fusion_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

fusion_speculative_output_limits fusion_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

bool fusion_speculative_are_compatible(const struct fusion_model * model_tgt, const struct fusion_model * model_dft);

struct fusion_speculative * fusion_speculative_init(fusion_params_speculative & params, uint32_t n_seq);
void fusion_speculative_free(fusion_speculative * spec);

struct fusion_speculative_draft_params {
    bool    drafting = false;
    int32_t n_max    = -1; // override (-1 disabled)

    int32_t       pos0;
    fusion_token  id_last;

    const fusion_tokens * prompt;
    fusion_tokens *       result;

    std::vector<std::vector<fusion_token_data>> * result_q = nullptr;

    float    temp = 1.0f;
    uint32_t seed = FUSION_DEFAULT_SEED;
};

// DEFERRED-CORE entry points (engine-owned; see header note).
fusion_speculative_draft_params & fusion_speculative_get_draft_params(fusion_speculative * spec, fusion_seq_id seq_id);
void fusion_speculative_begin(fusion_speculative * spec, fusion_seq_id seq_id, const fusion_tokens & prompt);
bool fusion_speculative_process(fusion_speculative * spec, const fusion_batch & batch);
void fusion_speculative_draft(fusion_speculative * spec);
void fusion_speculative_accept(fusion_speculative * spec, fusion_seq_id, uint16_t n_accepted);
bool fusion_speculative_get_state(fusion_speculative * spec, fusion_seq_id seq_id, std::vector<uint8_t> & data);
void fusion_speculative_set_state(fusion_speculative * spec, fusion_seq_id seq_id, const std::vector<uint8_t> & data);
void fusion_speculative_print_stats(const fusion_speculative * spec);

struct fusion_speculative_deleter {
    void operator()(fusion_speculative * s) { fusion_speculative_free(s); }
};
typedef std::unique_ptr<fusion_speculative, fusion_speculative_deleter> fusion_speculative_ptr;

struct fusion_speculative_init_result {
    fusion_speculative_init_result(fusion_params & params, struct fusion_model * model_tgt, struct fusion_context * ctx_tgt);
    ~fusion_speculative_init_result();

    struct fusion_model *   model();
    struct fusion_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using fusion_speculative_init_result_ptr = std::unique_ptr<fusion_speculative_init_result>;

fusion_speculative_init_result_ptr fusion_speculative_init_from_params(fusion_params & params, struct fusion_model * model_tgt, struct fusion_context * ctx_tgt);
