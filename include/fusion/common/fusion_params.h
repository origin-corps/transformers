#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s4(b)): adapted from pinned upstream
// common/common.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843. Only the params
// subset actually consumed by the translated common layer (arg parsing,
// download/preset/fit, sampling/speculative/chat parameter structs and the
// server/router fields the arg subset registers) is carried here, with
// Fusion naming and core-engine types replaced by fusion_core_seam.h types
// (fusion_token, fusion_kv_type, opaque device/context pointers). Tool-only
// groups with no consumer in this slice (finetune/imatrix/passkey/cvector/
// batched-bench/TTS field blocks) are intentionally not carried; see
// docs/fusion-common.md "unknowns" for the full field disposition.

#include "fusion_core_seam.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

constexpr int FUSION_MAX_N_THREADS = 256;

// RAII micro-timer accumulating elapsed microseconds into a referenced int64.
struct fusion_time_meas {
    fusion_time_meas(int64_t & t_acc, bool disable = false);
    ~fusion_time_meas();

    const int64_t t_start_us;
    int64_t &     t_acc;
    bool          disable = false;
};

struct fusion_adapter_lora_info {
    std::string path;
    float       scale = 1.0f;
    std::string task_name;
    std::string prompt_prefix;
    void *      ptr = nullptr; // core-owned adapter handle (core slice)
};

struct fusion_kv_override {
    std::string key;
    enum class type_t { BOOL, INT, FLOAT, STR } type = type_t::STR;
    bool        bool_value   = false;
    int64_t     int_value    = 0;
    double      float_value  = 0;
    std::string str_value;
};

struct fusion_tensor_buft_override {
    std::string tensor_name;
    std::string buft_name;
};

struct fusion_cpu_params {
    int                         n_threads = -1;
    bool                        cpumask[FUSION_MAX_N_THREADS] = {false};
    bool                        mask_valid                    = false;
    enum fusion_sched_priority  priority                      = FUSION_SCHED_PRIO_NORMAL;
    bool                        strict_cpu                    = false;
    uint32_t                    poll                          = 50;
};

int32_t fusion_cpu_get_num_physical_cores();
int32_t fusion_cpu_get_num_math();

enum fusion_example {
    FUSION_EXAMPLE_BATCHED,
    FUSION_EXAMPLE_DEBUG,
    FUSION_EXAMPLE_COMMON,
    FUSION_EXAMPLE_SPECULATIVE,
    FUSION_EXAMPLE_COMPLETION,
    FUSION_EXAMPLE_CLI,
    FUSION_EXAMPLE_EMBEDDING,
    FUSION_EXAMPLE_PERPLEXITY,
    FUSION_EXAMPLE_RETRIEVAL,
    FUSION_EXAMPLE_PASSKEY,
    FUSION_EXAMPLE_IMATRIX,
    FUSION_EXAMPLE_BENCH,
    FUSION_EXAMPLE_SERVER,
    FUSION_EXAMPLE_CVECTOR_GENERATOR,
    FUSION_EXAMPLE_EXPORT_LORA,
    FUSION_EXAMPLE_MTMD,
    FUSION_EXAMPLE_LOOKUP,
    FUSION_EXAMPLE_PARALLEL,
    FUSION_EXAMPLE_TTS,
    FUSION_EXAMPLE_DIFFUSION,
    FUSION_EXAMPLE_FINETUNE,
    FUSION_EXAMPLE_FIT_PARAMS,
    FUSION_EXAMPLE_RESULTS,
    FUSION_EXAMPLE_EXPORT_GRAPH_OPS,
    FUSION_EXAMPLE_DOWNLOAD,
    FUSION_EXAMPLE_TOKENIZE,

    FUSION_EXAMPLE_COUNT,
};

enum fusion_sampler_type {
    FUSION_SAMPLER_TYPE_NONE        = 0,
    FUSION_SAMPLER_TYPE_DRY         = 1,
    FUSION_SAMPLER_TYPE_TOP_K       = 2,
    FUSION_SAMPLER_TYPE_TOP_P       = 3,
    FUSION_SAMPLER_TYPE_MIN_P       = 4,
    // value 5 was a retired sampler type upstream; keep the gap so the
    // remaining numeric values match the pinned enum exactly.
    FUSION_SAMPLER_TYPE_TYPICAL_P   = 6,
    FUSION_SAMPLER_TYPE_TEMPERATURE = 7,
    FUSION_SAMPLER_TYPE_XTC         = 8,
    FUSION_SAMPLER_TYPE_INFILL      = 9,
    FUSION_SAMPLER_TYPE_PENALTIES   = 10,
    FUSION_SAMPLER_TYPE_TOP_N_SIGMA = 11,
    FUSION_SAMPLER_TYPE_ADAPTIVE_P  = 12,
    // NOTE: the pinned upstream guidance sampler type is deliberately not
    // carried: guidance-sampler support is dropped in Fusion this slice.
};

enum fusion_conversation_mode {
    FUSION_CONVERSATION_MODE_DISABLED = 0,
    FUSION_CONVERSATION_MODE_ENABLED  = 1,
    FUSION_CONVERSATION_MODE_AUTO     = 2,
};

enum fusion_split_mode : int32_t {
    FUSION_SPLIT_MODE_NONE  = 0,
    FUSION_SPLIT_MODE_LAYER = 1,
    FUSION_SPLIT_MODE_ROW   = 2,
    FUSION_SPLIT_MODE_TENSOR = 3,
};

enum fusion_load_mode : int32_t {
    FUSION_LOAD_MODE_AUTO     = 0,
    FUSION_LOAD_MODE_SEQUENTIAL = 1,
    FUSION_LOAD_MODE_MMAP_COMPAT = 2,
};

enum fusion_lazy_mode : int32_t {
    FUSION_LAZY_MODE_AUTO = 0,
    FUSION_LAZY_MODE_ON   = 1,
    FUSION_LAZY_MODE_OFF  = 2,
};

enum fusion_rope_scaling_type : int32_t {
    FUSION_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
    FUSION_ROPE_SCALING_TYPE_NONE        = 0,
    FUSION_ROPE_SCALING_TYPE_LINEAR      = 1,
    FUSION_ROPE_SCALING_TYPE_YARN        = 2,
};

enum fusion_pooling_type : int32_t {
    FUSION_POOLING_TYPE_UNSPECIFIED = -1,
    FUSION_POOLING_TYPE_NONE        = 0,
    FUSION_POOLING_TYPE_MEAN        = 1,
    FUSION_POOLING_TYPE_CLS         = 2,
    FUSION_POOLING_TYPE_LAST        = 3,
    FUSION_POOLING_TYPE_RANK        = 4,
};

enum fusion_attention_type : int32_t {
    FUSION_ATTENTION_TYPE_UNSPECIFIED = -1,
    FUSION_ATTENTION_TYPE_CAUSAL      = 0,
    FUSION_ATTENTION_TYPE_NONCAUSAL   = 1,
};

enum fusion_flash_attn_type : int32_t {
    FUSION_FLASH_ATTN_TYPE_AUTO     = -1,
    FUSION_FLASH_ATTN_TYPE_DISABLED = 0,
    FUSION_FLASH_ATTN_TYPE_ENABLED  = 1,
};

enum fusion_grammar_trigger_type {
    FUSION_GRAMMAR_TRIGGER_TYPE_TOKEN,
    FUSION_GRAMMAR_TRIGGER_TYPE_WORD,
    FUSION_GRAMMAR_TRIGGER_TYPE_PATTERN,
    FUSION_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL,
};

struct fusion_grammar_trigger {
    fusion_grammar_trigger_type type;
    std::string                 value;
    fusion_token                token = FUSION_TOKEN_NULL;
};

enum fusion_params_sampling_config : uint64_t {
    FUSION_PARAMS_SAMPLING_CONFIG_SAMPLERS        = 1ull << 0,
    FUSION_PARAMS_SAMPLING_CONFIG_TOP_K           = 1ull << 1,
    FUSION_PARAMS_SAMPLING_CONFIG_TOP_P           = 1ull << 2,
    FUSION_PARAMS_SAMPLING_CONFIG_MIN_P           = 1ull << 3,
    FUSION_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY = 1ull << 4,
    FUSION_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD   = 1ull << 5,
    FUSION_PARAMS_SAMPLING_CONFIG_TEMP            = 1ull << 6,
    FUSION_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N  = 1ull << 7,
    FUSION_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT  = 1ull << 8,
    FUSION_PARAMS_SAMPLING_CONFIG_MIROSTAT        = 1ull << 9,
    FUSION_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU    = 1ull << 10,
    FUSION_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA    = 1ull << 11,
};

enum fusion_speculative_type {
    FUSION_SPECULATIVE_TYPE_NONE,           // no speculative decoding
    FUSION_SPECULATIVE_TYPE_DRAFT_SIMPLE,   // standalone draft model speculative decoding
    FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3,   // Eagle3 speculative decoding
    FUSION_SPECULATIVE_TYPE_DRAFT_MTP,      // Multi-token prediction
    FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH,   // DFlash speculative decoding
    FUSION_SPECULATIVE_TYPE_DRAFT_DSPARK,   // DSpark speculative decoding (DFlash + Markov head)
    FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH2,  // DFlash2 speculative decoding (DFlash + selector)
    FUSION_SPECULATIVE_TYPE_DRAFT_LILICORR, // LiliCorr speculative decoding (DFlash + scorer)
    FUSION_SPECULATIVE_TYPE_NGRAM_SIMPLE,   // simple self-speculative decoding based on n-grams
    FUSION_SPECULATIVE_TYPE_NGRAM_MAP_K,    // self-speculative decoding with n-gram keys only
    FUSION_SPECULATIVE_TYPE_NGRAM_MAP_K4V,  // self-speculative decoding with n-gram keys and 4 m-gram values
    FUSION_SPECULATIVE_TYPE_NGRAM_MOD,
    FUSION_SPECULATIVE_TYPE_NGRAM_CACHE,    // self-speculative decoding with 3-level n-gram cache
    FUSION_SPECULATIVE_TYPE_COUNT           // number of types, unknown type
};

enum fusion_grammar_type {
    FUSION_GRAMMAR_TYPE_NONE,           // no grammar set
    FUSION_GRAMMAR_TYPE_USER,           // user-provided GBNF (--grammar / "grammar" API field)
    FUSION_GRAMMAR_TYPE_OUTPUT_FORMAT,  // auto-generated from JSON schema (--json-schema / "json_schema" API field)
    FUSION_GRAMMAR_TYPE_TOOL_CALLS,     // auto-generated by chat template parser for function calling
};

// Grammar variant struct with type and grammar string
struct fusion_grammar {
    fusion_grammar_type type = FUSION_GRAMMAR_TYPE_NONE;
    std::string         grammar;

    fusion_grammar() = default;

    fusion_grammar(fusion_grammar_type t, std::string g) : type(t), grammar(std::move(g)) {
        FUSION_ASSERT(type != FUSION_GRAMMAR_TYPE_NONE || !grammar.empty());
    }

    bool empty() const { return type == FUSION_GRAMMAR_TYPE_NONE || grammar.empty(); }
};

// Returns the raw grammar string, or empty string if no grammar is set.
inline const std::string & fusion_grammar_value(const fusion_grammar & g) {
    return g.grammar;
}

// Returns true when the generation_prompt should be prefilled into the grammar sampler.
inline bool fusion_grammar_needs_prefill(const fusion_grammar & g) {
    return g.type == FUSION_GRAMMAR_TYPE_OUTPUT_FORMAT
        || g.type == FUSION_GRAMMAR_TYPE_TOOL_CALLS;
}

// sampling parameters
struct fusion_params_sampling {
    uint32_t seed = FUSION_DEFAULT_SEED;

    int32_t n_prev             = 64;
    int32_t n_probs            = 0;
    int32_t min_keep           = 0;
    int32_t top_k              = 40;
    float   top_p              = 0.95f;
    float   min_p              = 0.05f;
    float   xtc_probability    = 0.00f;
    float   xtc_threshold      = 0.10f;
    float   typ_p              = 1.00f;
    float   temp               = 0.80f;
    float   dynatemp_range     = 0.00f;
    float   dynatemp_exponent  = 1.00f;
    int32_t penalty_last_n     = 64;
    float   penalty_repeat     = 1.00f;
    float   penalty_freq       = 0.00f;
    float   penalty_present    = 0.00f;
    float   dry_multiplier     = 0.0f;
    float   dry_base           = 1.75f;
    int32_t dry_allowed_length = 2;
    int32_t dry_penalty_last_n = 64;
    float   adaptive_target    = -1.0f;
    float   adaptive_decay     = 0.90f;
    int32_t mirostat           = 0;
    float   top_n_sigma        = -1.00f;
    float   mirostat_tau       = 5.00f;
    float   mirostat_eta       = 0.10f;
    bool    ignore_eos         = false;
    bool    no_perf            = false;
    bool    timing_per_token   = false;

    uint64_t user_sampling_config = 0;

    std::vector<std::string> dry_sequence_breakers = {"\n", ":", "\"", "*"};

    std::vector<enum fusion_sampler_type> samplers = {
        FUSION_SAMPLER_TYPE_PENALTIES,
        FUSION_SAMPLER_TYPE_DRY,
        FUSION_SAMPLER_TYPE_TOP_N_SIGMA,
        FUSION_SAMPLER_TYPE_TOP_K,
        FUSION_SAMPLER_TYPE_TYPICAL_P,
        FUSION_SAMPLER_TYPE_TOP_P,
        FUSION_SAMPLER_TYPE_MIN_P,
        FUSION_SAMPLER_TYPE_XTC,
        FUSION_SAMPLER_TYPE_TEMPERATURE,
    };

    fusion_grammar                      grammar;
    bool                                grammar_lazy = false;
    std::vector<fusion_grammar_trigger> grammar_triggers;
    std::string                         json_schema;
    std::set<fusion_token>              preserved_tokens;

    std::vector<fusion_logit_bias> logit_bias;
    std::vector<fusion_logit_bias> logit_bias_eog;

    std::string generation_prompt;

    // reasoning budget sampler parameters (data only; the budget sampler
    // itself is owned by the reasoning-budget module, out of this slice)
    int32_t                    reasoning_budget_tokens  = -1;
    std::vector<fusion_token>  reasoning_budget_start;
    std::vector<fusion_tokens> reasoning_budget_end;
    std::vector<fusion_token>  reasoning_budget_forced;
    std::string                reasoning_budget_message;
    bool                       reasoning_control = false;

    bool backend_sampling = false;

    std::string print() const;
};

struct fusion_params_model {
    std::string path        = "";
    std::string url         = "";
    std::string hf_repo     = "";
    std::string hf_file     = "";
    std::string docker_repo = "";

    std::vector<std::string> shards;

    std::vector<std::string> get_paths() const {
        std::vector<std::string> paths = { path };
        for (const auto & shard : shards) {
            if (std::find(paths.begin(), paths.end(), shard) == paths.end()) {
                paths.push_back(shard);
            }
        }
        return paths;
    }

    std::string get_name() const {
        if (!hf_repo.empty()) {
            return hf_repo;
        }
        if (!docker_repo.empty()) {
            return docker_repo;
        }
        return path;
    }

    bool empty() const {
        return get_name().empty();
    }
};

// draft-model-based speculative decoding parameters
struct fusion_params_speculative_draft {
    int32_t n_max = 3;
    int32_t n_min = 0;

    float p_split = 0.1f;
    float p_min   = 0.0f;

    bool backend_sampling = true;
    bool probabilistic    = false;

    fusion_params_model mparams;

    // Core-owned contexts, filled by the core slice at load time.
    struct fusion_context * ctx_tgt = nullptr;
    struct fusion_context * ctx_dft = nullptr;

    int32_t n_gpu_layers = -1;
    int32_t n_ubatch     = 0;

    fusion_kv_type cache_type_k = FUSION_KV_TYPE_F16;
    fusion_kv_type cache_type_v = FUSION_KV_TYPE_F16;

    fusion_cpu_params cpuparams;
    fusion_cpu_params cpuparams_batch;

    std::vector<struct fusion_backend_dev *> devices;

    std::vector<fusion_tensor_buft_override> tensor_buft_overrides;
};

struct fusion_params_speculative_ngram_mod {
    int32_t n_match = 24;
    int32_t n_max   = 64;
    int32_t n_min   = 48;
};

struct fusion_params_speculative_ngram_map {
    uint16_t size_n   = 12;
    uint16_t size_m   = 48;
    uint16_t min_hits = 1;
};

struct fusion_params_speculative_ngram_cache {
    std::string lookup_cache_static;
    std::string lookup_cache_dynamic;
};

struct fusion_params_speculative {
    std::vector<enum fusion_speculative_type> types = { FUSION_SPECULATIVE_TYPE_NONE };

    double               synth_len = -1.0;
    std::vector<double>  synth_rates;

    fusion_params_speculative_draft        draft;
    fusion_params_speculative_ngram_mod    ngram_mod;
    fusion_params_speculative_ngram_map    ngram_simple;
    fusion_params_speculative_ngram_map    ngram_map_k;
    fusion_params_speculative_ngram_map    ngram_map_k4v;
    fusion_params_speculative_ngram_cache  ngram_cache;

    bool has_dft() const {
        return !draft.mparams.empty();
    }

    bool has_synth() const {
        return synth_len != -1.0 || !synth_rates.empty();
    }

    uint32_t need_n_rs_seq() const {
        bool needs_rs_seq = std::any_of(types.begin(), types.end(), [&](auto t) {
            return t == FUSION_SPECULATIVE_TYPE_DRAFT_MTP     ||
                   t == FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3  ||
                   t == FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == FUSION_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == FUSION_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });

        return needs_rs_seq ? draft.n_max : 0u;
    }
};

struct fusion_params_diffusion {
    int32_t steps           = 128;
    bool    visual_mode     = false;
    float   eps             = 0;
    int32_t block_length    = 0;
    int32_t algorithm       = 4;
    float   alg_temp        = 0.0f;
    float   cfg_scale       = 0;
    bool    add_gumbel_noise = false;
};

// reasoning API response format (not to be confused as chat template's reasoning format)
// only used by server
enum fusion_reasoning_format {
    FUSION_REASONING_FORMAT_NONE,
    FUSION_REASONING_FORMAT_AUTO,
    FUSION_REASONING_FORMAT_DEEPSEEK_LEGACY,
    FUSION_REASONING_FORMAT_DEEPSEEK,
};

// Core params subset actually consumed by the common layer + server/tools
// arg subset. Field order/defaults track the pinned upstream struct for the
// fields carried; device/context-adjacent fields use seam pointer types.
struct fusion_params {
    int32_t n_predict             = -1;
    int32_t n_ctx                 = 0;
    int32_t n_batch               = 2048;
    int32_t n_ubatch              = 512;
    int32_t n_keep                = 0;
    int32_t n_chunks              = -1;
    int32_t n_parallel            = 1;
    int32_t n_sequences           = 1;
    int32_t n_outputs_max         = 0;
    int32_t n_outputs_max_per_seq = 1;
    int32_t grp_attn_n            = 1;
    int32_t grp_attn_w            = 512;
    int32_t n_print               = -1;
    float   rope_freq_base        = 0.0f;
    float   rope_freq_scale       = 0.0f;
    float   yarn_ext_factor       = -1.0f;
    float   yarn_attn_factor      = -1.0f;
    float   yarn_beta_fast        = -1.0f;
    float   yarn_beta_slow        = -1.0f;
    int32_t yarn_orig_ctx         = 0;

    std::vector<struct fusion_backend_dev *> devices;

    int32_t n_gpu_layers       = -1;
    int32_t main_gpu           = 0;
    float   tensor_split[128]  = {0};
    bool    fit_params         = true;
    bool    fit_params_print   = false;
    int32_t fit_params_min_ctx = 4096;
    // Margin per device in bytes for fitting. The pinned default is sized by
    // the core device count; until the core slice lands we use a single
    // 1 GiB entry and let the fit code resize by device count.
    std::vector<size_t> fit_params_target = std::vector<size_t>(1, 1024 * 1024 * 1024);

    enum fusion_split_mode         split_mode         = FUSION_SPLIT_MODE_LAYER;
    enum fusion_load_mode          load_mode          = FUSION_LOAD_MODE_AUTO;
    enum fusion_lazy_mode          lazy_mode          = FUSION_LAZY_MODE_AUTO;
    enum fusion_rope_scaling_type  rope_scaling_type  = FUSION_ROPE_SCALING_TYPE_UNSPECIFIED;
    enum fusion_pooling_type       pooling_type       = FUSION_POOLING_TYPE_UNSPECIFIED;
    enum fusion_attention_type     attention_type     = FUSION_ATTENTION_TYPE_UNSPECIFIED;
    enum fusion_flash_attn_type    flash_attn_type    = FUSION_FLASH_ATTN_TYPE_AUTO;

    fusion_cpu_params cpuparams;
    fusion_cpu_params cpuparams_batch;

    void * cb_eval           = nullptr;
    void * cb_eval_user_data = nullptr;

    fusion_numa_strategy numa = FUSION_NUMA_DISABLED;

    fusion_params_sampling    sampling;
    fusion_params_speculative speculative;
    fusion_params_diffusion   diffusion;
    fusion_params_model       model;

    std::set<std::string> model_alias;
    std::set<std::string> model_tags;
    std::string           hf_token     = "";
    std::string           prompt       = "";
    std::string           system_prompt = "";
    std::string           prompt_file  = "";
    std::string           path_prompt_cache = "";
    std::string           input_prefix = "";
    std::string           input_suffix = "";
    std::string           logits_file  = "";
    std::string           path_prompts_log_dir = "";
    std::string           logits_output_dir = "data";
    bool                  save_logits       = false;
    std::vector<std::string> tensor_filter;

    std::vector<std::string>            in_files;
    std::vector<std::string>            antiprompt;
    std::vector<fusion_kv_override>             kv_overrides;
    std::vector<fusion_tensor_buft_override>    tensor_buft_overrides;

    bool                                 lora_init_without_apply = false;
    std::vector<fusion_adapter_lora_info> lora_adapters;

    int32_t verbosity                  = 3;
    int32_t control_vector_layer_start = -1;
    int32_t control_vector_layer_end   = -1;
    bool    offline                    = false;

    bool usage             = false;
    bool completion        = false;
    bool use_color         = false;
    bool special           = false;
    bool interactive       = false;
    bool interactive_first = false;
    bool prompt_cache_all  = false;
    bool prompt_cache_ro   = false;

    bool escape            = true;
    bool multiline_input   = false;
    bool simple_io         = false;
    bool cont_batching     = true;
    bool no_perf           = false;
    bool show_timings      = true;
    bool ctx_shift         = false;
    bool swa_full          = false;
    bool kv_unified        = false;

    bool input_prefix_bos  = false;
    bool verbose_prompt    = false;
    bool display_prompt    = true;
    bool no_kv_offload     = false;
    bool warmup            = true;
    bool check_tensors     = false;
    bool no_op_offload     = false;
    bool no_extra_bufts    = false;
    bool no_host           = false;
    bool load_mtp          = false;

    bool single_turn = false;

    fusion_kv_type cache_type_k = FUSION_KV_TYPE_F16;
    fusion_kv_type cache_type_v = FUSION_KV_TYPE_F16;

    size_t moe_cache_size      = 0;
    float  moe_cache_cpu_share = 0.0f;

    fusion_conversation_mode conversation_mode = FUSION_CONVERSATION_MODE_AUTO;

    fusion_params_model mmproj;
    bool mmproj_use_gpu = true;
    struct fusion_backend_dev * mmproj_device = nullptr;
    bool no_mmproj = false;
    std::vector<std::string> image;
    int image_min_tokens = -1;
    int image_max_tokens = -1;
    int mtmd_batch_max_tokens = 1024;

    float       video_fps                    = 4.0f;
    int64_t     video_timestamp_interval_ms  = 5000;
    std::string video_ffmpeg_bin_dir         = "";

    bool        embedding      = false;
    int32_t     embd_normalize = 2;
    std::string embd_out       = "";
    std::string embd_sep       = "\n";
    std::string cls_sep        = "\t";

    // server params
    int32_t port                = 9931;
    bool    reuse_port          = false;
    int32_t timeout_read        = 3600;
    int32_t timeout_write       = 3600;
    int32_t sse_ping_interval   = 30;
    int32_t n_threads_http      = -1;
    int32_t n_cache_reuse       = 0;
    bool    cache_prompt        = true;
    bool    cache_idle_slots    = true;
    int32_t n_ctx_checkpoints   = 32;
    int32_t kv_unified_per_slot = 0;
    int32_t checkpoint_min_step = 8192;
    int32_t cache_ram_mib       = 8192;
    bool    cache_ram_explicit  = false;

    bool        server_connect      = false;
    std::string server_connect_code = "";

    std::string              public_path   = "";
    std::string              api_prefix    = "";
    std::string              chat_template = "";
    std::vector<std::string> hostnames     = {"127.0.0.1"};
    bool                     use_jinja     = true;

    std::string cors_origins = "*";
    std::string cors_methods = "GET, POST, DELETE, OPTIONS";
    std::string cors_headers = "*";
    bool        cors_credentials = true;
    bool        cors_origins_explicit = false;

    bool   enable_chat_template = true;
    bool   force_pure_content_parser = false;
    fusion_reasoning_format reasoning_format = FUSION_REASONING_FORMAT_DEEPSEEK;
    int    enable_reasoning = -1;
    bool   prefill_assistant = true;
    int    sleep_idle_seconds = -1;

    std::vector<std::string> api_keys;

    std::string ssl_file_key  = "";
    std::string ssl_file_cert = "";

    std::map<std::string, std::string> default_template_kwargs;
    bool preserve_reasoning_specified = false;

    std::string server_base;

    bool        ui = true;
    bool        ui_agent = false;
    bool        ui_mcp_proxy = false;
    bool        ui_mcp_proxy_allow_private_urls = false;
    std::string ui_config_json;

    bool endpoint_slots   = true;
    bool endpoint_props   = false;
    bool endpoint_metrics = false;

    std::vector<std::string> server_tools;
    std::string              server_tools_runtime;
    bool                     server_tools_allow_unauth = false;

    std::string mcp_servers_config;
    std::string mcp_servers_json;

    // router server configs
    std::string models_dir    = "";
    std::string models_preset = "";
    int         models_max    = 4;
    int         models_memory_margin = 0;
    bool        models_autoload = true;
    std::string models_preset_hf = "";

    bool log_json = false;

    std::string slot_save_path;
    std::string media_path;
    bool        media_allow_private_urls = false;

    float slot_prompt_similarity = 0.1f;

    std::vector<std::string> context_files;
    int32_t chunk_size = 64;
    std::string chunk_separator = "\n";

    bool spm_infill = false;

    bool tokenize_ids        = false;
    bool tokenize_stdin      = false;
    bool tokenize_no_bos     = false;
    bool tokenize_show_count = false;

    std::string out_file;
    // model-load progress callback: (progress 0..1, user_data) -> continue?
    bool (*load_progress_callback)(float, void *) = nullptr;
    void * load_progress_callback_user_data = nullptr;
    bool no_alloc = false;

    bool is_gen_docs = false;
};
