#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s4(b)): new Fusion-authored seam header.
// It records, in Fusion types, only the core-engine surface that the
// translated common layer consumes (token/vocab/sampler/context). The
// concrete engine that fills these tables is owned by the core/vocab slices;
// this header intentionally contains no engine implementation and no
// upstream header include, so fusion-common builds before they land.
// Wire/value facts preserved from the pinned upstream headers @4f96610:
// FUSION_TOKEN_NULL == -1, FUSION_DEFAULT_SEED == 0xFFFFFFFF, token-attr
// bit positions, token_data/token_data_array layouts, sampler init argument
// order/counts as used by the translated sampling implementation.

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifndef FUSION_ASSERT
#  define FUSION_ASSERT(x) assert(x)
#endif

#include <cstdio>
#include <cstdlib>

// Print a formatted message to stderr and abort (used by translated files
// where the pinned core abort helper was called).
#define FUSION_ABORT(...) do { fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); std::abort(); } while (0)

using fusion_token  = int32_t;
using fusion_seq_id = int32_t;

constexpr fusion_token FUSION_TOKEN_NULL   = -1;
constexpr uint32_t     FUSION_DEFAULT_SEED = 0xFFFFFFFFu;

struct fusion_model;
struct fusion_context;
struct fusion_vocab;
struct fusion_core_sampler;
struct fusion_backend_dev;

using fusion_tokens = std::vector<fusion_token>;

// Token attribute bits (same positions as the pinned core header).
enum fusion_token_attr : int32_t {
    FUSION_TOKEN_ATTR_UNKNOWN      = 1 << 0,
    FUSION_TOKEN_ATTR_UNUSED       = 1 << 1,
    FUSION_TOKEN_ATTR_NORMAL       = 1 << 2,
    FUSION_TOKEN_ATTR_CONTROL      = 1 << 3,
    FUSION_TOKEN_ATTR_USER_DEFINED = 1 << 4,
    FUSION_TOKEN_ATTR_BYTE         = 1 << 5,
    FUSION_TOKEN_ATTR_NORMALIZED   = 1 << 6,
};

struct fusion_token_data {
    fusion_token id;
    float        logit;
    float        p; // probability, updated in-place
};

struct fusion_token_data_array {
    fusion_token_data * data;
    size_t              size;
    int64_t             selected;
    bool                sorted;
};

struct fusion_logit_bias {
    fusion_token token;
    float        bias;
};

struct fusion_chain_params {
    bool no_perf = false; // whether to measure performance timings
};

// ---- vocabulary operations (filled by the vocab slice) -------------------
// Signatures mirror the core tokenize/token_to_piece contracts the common
// layer uses: tokenize returns the token count, or a negative value whose
// magnitude is the number of slots required when the buffer is too small.
struct fusion_vocab_ops {
    int32_t (*n_tokens)(const fusion_vocab * vocab);
    fusion_token_attr (*get_attr)(const fusion_vocab * vocab, fusion_token id);
    const char * (*get_text)(const fusion_vocab * vocab, fusion_token id);
    bool (*is_eog)(const fusion_vocab * vocab, fusion_token id);
    int32_t (*tokenize)(const fusion_vocab * vocab, const char * text, size_t len,
                         fusion_token * out, int32_t out_capacity,
                         bool add_special, bool parse_special);
    int64_t (*token_to_piece)(const fusion_vocab * vocab, fusion_token id,
                               char * buf, int32_t len, int32_t lstrip, bool special);
    const fusion_token * (*get_suppress_tokens)(const fusion_vocab * vocab, int32_t * n_suppress);
    fusion_token (*bos_token)(const fusion_vocab * vocab);
    fusion_token (*eos_token)(const fusion_vocab * vocab);
};

// ---- sampler operations (filled by the core/grammar slices) --------------
// Every init_* mirrors the pinned core sampler-init contract (same argument
// order/counts as the translated sampling implementation passes). Ownership:
// chain/leaf samplers returned here are freed through sampler_free, applying
// and sampling go through the table so fusion-common never calls the engine
// directly. Grammar inits take the GBNF text produced by fusion-common's
// schema->grammar text generation and return samplers owned the same way;
// grammar *parsing/matching* stays with the grammar-engine slice.
//
// L8-0553 blocker (exact missing surface, assessed 2026-12-09): the
// pinned backend-transactional dist sampler (PR25532,
// llama_sampler_dist in llama-sampler.cpp @4f96610: backend_apply with
// ggml tensors, backend_set_input uniforms, rng_backend +
// n_backend_draws_generated/committed counters, inp_uniforms graph
// inputs) is NOT implementable in this seam as-is. Missing, in order:
// (1) a backend buffer-type handle in the ops table (today only the
// opaque fusion_backend_dev forward declaration exists); (2) graph
// tensor/context/cgraph handle types for logits/probs/uniforms
// (candidates here are CPU fusion_token_data_array only);
// (3) backend_init/backend_apply/backend_set_input/backend_reset/
// backend_accept ops; (4) transactional RNG state + generated-vs-
// committed draw counters and the accept-commits-one-draw protocol
// in the sampler struct. Landing it is a new seam API design slice,
// not a leaf fix; CPU leaves above are unaffected and verified.
struct fusion_core_sampler_ops {
    fusion_core_sampler * (*chain_init)(const fusion_chain_params * params);
    fusion_core_sampler * (*chain_default_params)(fusion_chain_params * out); // may be nullptr
    void (*chain_add)(fusion_core_sampler * chain, fusion_core_sampler * s);
    fusion_core_sampler * (*chain_get)(const fusion_core_sampler * chain, size_t index);
    size_t (*chain_n)(const fusion_core_sampler * chain);

    fusion_core_sampler * (*init_greedy)();
    fusion_core_sampler * (*init_dist)(uint32_t seed);
    fusion_core_sampler * (*init_temp)(float temp);
    fusion_core_sampler * (*init_temp_ext)(float temp, float delta, float exponent);
    fusion_core_sampler * (*init_top_k)(int32_t k);
    fusion_core_sampler * (*init_top_p)(float p, size_t min_keep);
    fusion_core_sampler * (*init_min_p)(float p, size_t min_keep);
    fusion_core_sampler * (*init_typical)(float p, size_t min_keep);
    fusion_core_sampler * (*init_xtc)(float probability, float threshold, size_t min_keep, uint32_t seed);
    fusion_core_sampler * (*init_top_n_sigma)(float n_sigma);
    fusion_core_sampler * (*init_mirostat)(int32_t n_vocab, uint32_t seed, float tau, float eta, int32_t m);
    fusion_core_sampler * (*init_mirostat_v2)(uint32_t seed, float tau, float eta);
    fusion_core_sampler * (*init_penalties)(int32_t n_vocab, int32_t penalty_last_n,
                                        float penalty_repeat, float penalty_freq, float penalty_present);
    fusion_core_sampler * (*init_dry)(const fusion_vocab * vocab, float dry_multiplier, float dry_base,
                                 int32_t dry_allowed_length, int32_t dry_penalty_last_n,
                                 const char ** seq_breakers, size_t num_breakers);
    fusion_core_sampler * (*init_adaptive_p)(float target, float decay, uint32_t seed);
    fusion_core_sampler * (*init_grammar)(const fusion_vocab * vocab, const char * grammar_str, const char * grammar_root);
    fusion_core_sampler * (*init_grammar_lazy)(const fusion_vocab * vocab, const char * grammar_str, const char * grammar_root,
                                          const char ** trigger_patterns, size_t num_trigger_patterns,
                                          const fusion_token * trigger_tokens, size_t num_trigger_tokens);
    fusion_core_sampler * (*init_infill)(const fusion_vocab * vocab);
    fusion_core_sampler * (*init_logit_bias)(int32_t n_vocab, int32_t n_logit_bias, const fusion_logit_bias * logit_bias);

    void (*sampler_free)(fusion_core_sampler * s);
    void (*sampler_apply)(fusion_core_sampler * s, fusion_token_data_array * candidates);
    void (*sampler_accept)(fusion_core_sampler * s, fusion_token token);
    void (*sampler_reset)(fusion_core_sampler * s);
    fusion_core_sampler * (*sampler_clone)(fusion_core_sampler * s);
    void (*sampler_copy)(fusion_core_sampler * dst, fusion_core_sampler * src);
    uint32_t (*sampler_get_seed)(const fusion_core_sampler * s);
    const char * (*sampler_name)(const fusion_core_sampler * s);

    // Context candidate access for the sampling loop. get_candidates returns
    // the engine-owned candidate array for a position (never freed here).
    fusion_token_data_array * (*get_candidates)(const fusion_context * ctx, int idx);
    int32_t (*vocab_n_tokens)(const fusion_vocab * vocab);
    fusion_token (*get_sampled_token)(const fusion_context * ctx, int idx); // may be nullptr: no backend sampler
    void (*synchronize)(fusion_context * ctx); // may be nullptr
    void (*perf_print)(const fusion_context * ctx, const fusion_core_sampler * chain);
    void (*perf_reset)(fusion_context * ctx);
    double (*time_ms)();
    int64_t (*time_us)();
};

// Default clock used when no ops table is installed (monotonic, steady_clock).
int64_t fusion_time_us_default();
double  fusion_time_ms_default();

// KV cache tensor type codes carried by fusion_params (values follow the
// vendored tensor-core type enum order used by the arg parser mapping).
enum fusion_kv_type : int32_t {
    FUSION_KV_TYPE_F32     = 0,
    FUSION_KV_TYPE_F16     = 1,
    FUSION_KV_TYPE_Q4_0    = 2,
    FUSION_KV_TYPE_Q4_1    = 3,
    FUSION_KV_TYPE_Q8_0    = 8,
    FUSION_KV_TYPE_Q8_1    = 9,
    FUSION_KV_TYPE_Q5_0    = 6,
    FUSION_KV_TYPE_Q5_1    = 7,
    FUSION_KV_TYPE_IQ4_NL  = 20,
    FUSION_KV_TYPE_BF16    = 30,
    FUSION_KV_TYPE_F8_E4M3 = 43,
    FUSION_KV_TYPE_COUNT   = 44,
};

// Device/scheduling enums carried by fusion_params (plain values; the core
// slice maps them onto its backend handles at load time).
enum fusion_sched_priority : int32_t {
    FUSION_SCHED_PRIO_NORMAL   = 0,
    FUSION_SCHED_PRIO_MEDIUM   = 1,
    FUSION_SCHED_PRIO_HIGH     = 2,
    FUSION_SCHED_PRIO_REALTIME = 3,
    FUSION_SCHED_PRIO_LOW      = 4,
};

enum fusion_numa_strategy : int32_t {
    FUSION_NUMA_DISABLED   = 0,
    FUSION_NUMA_DISTRIBUTE = 1,
    FUSION_NUMA_ISOLATE    = 2,
    FUSION_NUMA_NUMACTL    = 3,
};
