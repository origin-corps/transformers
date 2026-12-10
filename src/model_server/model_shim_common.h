#pragma once

// FUSION-SERVER-SHIM (L3 debt): the fusion_common surface consumed by the
// model server, part 1 of 2 (params, string utils, vocab/batch/init helpers;
// see model_shim_sampling.h, model_shim_chat.h, model_shim_arg.h,
// model_shim_misc.h, model_shim_mtmd.h for the rest). Field names and
// defaults mirror the pinned upstream common header at 4f96610, with these
// Fusion-internal renames (wire/CLI strings unaffected): ui_mcp_proxy* ->
// fusion_mcp_proxy*, server_connect* -> fusion_server_connect*,
// server_tools* -> fusion_server_tools*, load_progress_callback ->
// fusion_server_load_progress_callback, mtmd_batch_max_tokens ->
// fusion_mtmd_batch_max_tokens. params.ui defaults to false (UI severance).
// The common slice (L5) replaces this header at integration.

#include "model_shim_json.h"
#include "model_shim_log.h"
#include "model_shim_runtime.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <new>

#if defined(__APPLE__)
#    include <sys/mman.h>
#endif
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

struct fusion_common_sampler;
struct fusion_common_log;

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#    define _WIN32_WINNT 0x0A00
#endif

#ifdef _WIN32
#    define DIRECTORY_SEPARATOR '\\'
#else
#    define DIRECTORY_SEPARATOR '/'
#endif

// ---------------------------------------------------------------------------
// small shared types
// ---------------------------------------------------------------------------

enum fusion_model_example {
    FUSION_MODEL_EXAMPLE_BATCHED,
    FUSION_MODEL_EXAMPLE_DEBUG,
    FUSION_MODEL_EXAMPLE_COMMON,
    FUSION_MODEL_EXAMPLE_SPECULATIVE,
    FUSION_MODEL_EXAMPLE_COMPLETION,
    FUSION_MODEL_EXAMPLE_CLI,
    FUSION_MODEL_EXAMPLE_EMBEDDING,
    FUSION_MODEL_EXAMPLE_PERPLEXITY,
    FUSION_MODEL_EXAMPLE_RETRIEVAL,
    FUSION_MODEL_EXAMPLE_PASSKEY,
    FUSION_MODEL_EXAMPLE_IMATRIX,
    FUSION_MODEL_EXAMPLE_BENCH,
    FUSION_MODEL_EXAMPLE_SERVER,
    FUSION_MODEL_EXAMPLE_CVECTOR_GENERATOR,
    FUSION_MODEL_EXAMPLE_EXPORT_LORA,
    FUSION_MODEL_EXAMPLE_MTMD,
    FUSION_MODEL_EXAMPLE_LOOKUP,
    FUSION_MODEL_EXAMPLE_PARALLEL,
    FUSION_MODEL_EXAMPLE_TTS,
    FUSION_MODEL_EXAMPLE_DIFFUSION,
    FUSION_MODEL_EXAMPLE_FINETUNE,
    FUSION_MODEL_EXAMPLE_FIT_PARAMS,
    FUSION_MODEL_EXAMPLE_RESULTS,
    FUSION_MODEL_EXAMPLE_EXPORT_GRAPH_OPS,
    FUSION_MODEL_EXAMPLE_DOWNLOAD,
    FUSION_MODEL_EXAMPLE_TOKENIZE,
    FUSION_MODEL_EXAMPLE_COUNT,
};

enum fusion_common_sampler_type {
    FUSION_COMMON_SAMPLER_TYPE_NONE = 0,
    FUSION_COMMON_SAMPLER_TYPE_DRY = 1,
    FUSION_COMMON_SAMPLER_TYPE_TOP_K = 2,
    FUSION_COMMON_SAMPLER_TYPE_TOP_P = 3,
    FUSION_COMMON_SAMPLER_TYPE_MIN_P = 4,
    FUSION_COMMON_SAMPLER_TYPE_TYPICAL_P = 6,
    FUSION_COMMON_SAMPLER_TYPE_TEMPERATURE = 7,
    FUSION_COMMON_SAMPLER_TYPE_XTC = 8,
    FUSION_COMMON_SAMPLER_TYPE_INFILL = 9,
    FUSION_COMMON_SAMPLER_TYPE_PENALTIES = 10,
    FUSION_COMMON_SAMPLER_TYPE_TOP_N_SIGMA = 11,
    FUSION_COMMON_SAMPLER_TYPE_ADAPTIVE_P = 12,
};

enum fusion_common_dimre_method {
    FUSION_COMMON_DIMRE_METHOD_PCA,
    FUSION_COMMON_DIMRE_METHOD_MEAN,
};

enum fusion_common_conversation_mode {
    FUSION_COMMON_CONVERSATION_MODE_DISABLED = 0,
    FUSION_COMMON_CONVERSATION_MODE_ENABLED = 1,
    FUSION_COMMON_CONVERSATION_MODE_AUTO = 2,
};

enum fusion_common_grammar_trigger_type {
    FUSION_COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN,
    FUSION_COMMON_GRAMMAR_TRIGGER_TYPE_WORD,
    FUSION_COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN,
    FUSION_COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL,
};

struct fusion_common_grammar_trigger {
    fusion_common_grammar_trigger_type type = FUSION_COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
    std::string value;
    fusion_model_token token = FUSION_MODEL_TOKEN_NULL;
};

enum fusion_common_params_sampling_config : uint64_t {
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS = 1 << 0,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_TOP_K = 1 << 1,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_TOP_P = 1 << 2,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_MIN_P = 1 << 3,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY = 1 << 4,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD = 1 << 5,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_TEMP = 1 << 6,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N = 1 << 7,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT = 1 << 8,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT = 1 << 9,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU = 1 << 10,
    FUSION_COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA = 1 << 11,
};

enum fusion_common_speculative_type {
    FUSION_COMMON_SPECULATIVE_TYPE_NONE,
    FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,
    FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,
    FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
    FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
    FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,
    FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,
    FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR,
    FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
    FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
    FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
    FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,
    FUSION_COMMON_SPECULATIVE_TYPE_COUNT,
};

enum fusion_common_grammar_type {
    FUSION_COMMON_GRAMMAR_TYPE_NONE,
    FUSION_COMMON_GRAMMAR_TYPE_USER,
    FUSION_COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT,
    FUSION_COMMON_GRAMMAR_TYPE_TOOL_CALLS,
};

struct fusion_common_grammar {
    fusion_common_grammar_type type = FUSION_COMMON_GRAMMAR_TYPE_NONE;
    std::string grammar;
    fusion_common_grammar() = default;
    fusion_common_grammar(fusion_common_grammar_type t, std::string g) : type(t), grammar(std::move(g)) {}
    bool empty() const { return type == FUSION_COMMON_GRAMMAR_TYPE_NONE || grammar.empty(); }
};

inline const std::string & fusion_common_grammar_value(const fusion_common_grammar & g) {
    return g.grammar;
}

inline bool fusion_common_grammar_needs_prefill(const fusion_common_grammar & g) {
    return g.type == FUSION_COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT ||
           g.type == FUSION_COMMON_GRAMMAR_TYPE_TOOL_CALLS;
}

enum fusion_common_reasoning_format {
    FUSION_COMMON_REASONING_FORMAT_NONE,
    FUSION_COMMON_REASONING_FORMAT_AUTO,
    FUSION_COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY,
    FUSION_COMMON_REASONING_FORMAT_DEEPSEEK,
};

struct fusion_common_adapter_lora_deleter {
    void operator()(fusion_model_adapter_lora * val);
};
using fusion_model_adapter_lora_ptr = std::unique_ptr<fusion_model_adapter_lora, fusion_common_adapter_lora_deleter>;

struct fusion_common_adapter_lora_info {
    std::string path;
    float scale = 1.0f;
    std::string task_name;
    std::string prompt_prefix;
    fusion_model_adapter_lora * ptr = nullptr;
};

struct fusion_common_control_vector_load_info {
    float strength = 1.0f;
    std::string fname;
};

struct fusion_common_cpu_params {
    int n_threads = -1;
    bool cpumask[FUSION_TENSOR_MAX_N_THREADS] = {false};
    bool mask_valid = false;
    fusion_tensor_sched_priority priority = FUSION_TENSOR_SCHED_PRIO_NORMAL;
    bool strict_cpu = false;
    uint32_t poll = 50;
};

struct fusion_common_lr_opt {
    float lr0 = 1e-5;
    float lr_min = -1;
    float decay_epochs = -1;
    float scale_epoch = 0;
    float wd = 0;
    unsigned epochs = 2;
    unsigned epoch = 0;
    float get_lr(float e) const;
    float get_lr() const { return get_lr(epoch); }
    void init();
};

enum fusion_tensor_opt_optimizer_type {
    FUSION_TENSOR_OPT_OPTIMIZER_TYPE_SGD = 0,
    FUSION_TENSOR_OPT_OPTIMIZER_TYPE_ADAMW = 1,
};

// ---------------------------------------------------------------------------
// params structs (fields/defaults mirror the pinned upstream definitions)
// ---------------------------------------------------------------------------

struct fusion_common_params_sampling {
    uint32_t seed = FUSION_MODEL_DEFAULT_SEED;
    int32_t n_prev = 64;
    int32_t n_probs = 0;
    int32_t min_keep = 0;
    int32_t top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float xtc_probability = 0.00f;
    float xtc_threshold = 0.10f;
    float typ_p = 1.00f;
    float temp = 0.80f;
    float dynatemp_range = 0.00f;
    float dynatemp_exponent = 1.00f;
    int32_t penalty_last_n = 64;
    float penalty_repeat = 1.00f;
    float penalty_freq = 0.00f;
    float penalty_present = 0.00f;
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int32_t dry_allowed_length = 2;
    int32_t dry_penalty_last_n = 64;
    float adaptive_target = -1.0f;
    float adaptive_decay = 0.90f;
    int32_t mirostat = 0;
    float top_n_sigma = -1.00f;
    float mirostat_tau = 5.00f;
    float mirostat_eta = 0.10f;
    bool ignore_eos = false;
    bool no_perf = false;
    bool timing_per_token = false;
    uint64_t user_sampling_config = 0;
    std::vector<std::string> dry_sequence_breakers = {"\n", ":", "\"", "*"};
    std::vector<fusion_common_sampler_type> samplers = {
        FUSION_COMMON_SAMPLER_TYPE_PENALTIES,
        FUSION_COMMON_SAMPLER_TYPE_DRY,
        FUSION_COMMON_SAMPLER_TYPE_TOP_N_SIGMA,
        FUSION_COMMON_SAMPLER_TYPE_TOP_K,
        FUSION_COMMON_SAMPLER_TYPE_TYPICAL_P,
        FUSION_COMMON_SAMPLER_TYPE_TOP_P,
        FUSION_COMMON_SAMPLER_TYPE_MIN_P,
        FUSION_COMMON_SAMPLER_TYPE_XTC,
        FUSION_COMMON_SAMPLER_TYPE_TEMPERATURE,
    };
    fusion_common_grammar grammar;
    bool grammar_lazy = false;
    std::vector<fusion_common_grammar_trigger> grammar_triggers;
    std::string json_schema;
    std::set<fusion_model_token> preserved_tokens;
    std::vector<fusion_model_logit_bias> logit_bias;
    std::vector<fusion_model_logit_bias> logit_bias_eog;
    std::string generation_prompt;
    int32_t reasoning_budget_tokens = -1;
    std::vector<fusion_model_token> reasoning_budget_start;
    std::vector<fusion_model_tokens> reasoning_budget_end;
    std::vector<fusion_model_token> reasoning_budget_forced;
    std::string reasoning_budget_message;
    bool reasoning_control = false;
    bool backend_sampling = false;
    std::string print() const;
};

struct fusion_common_params_model {
    std::string path;
    std::string url;
    std::string hf_repo;
    std::string hf_file;
    std::string docker_repo;
    std::vector<std::string> shards;
    std::vector<std::string> get_paths() const {
        std::vector<std::string> paths = {path};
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
    bool empty() const { return get_name().empty(); }
};

struct fusion_common_params_speculative_draft {
    int32_t n_max = 3;
    int32_t n_min = 0;
    float p_split = 0.1f;
    float p_min = 0.0f;
    bool backend_sampling = true;
    bool probabilistic = false;
    fusion_common_params_model mparams;
    fusion_model_context * ctx_tgt = nullptr;
    fusion_model_context * ctx_dft = nullptr;
    int32_t n_gpu_layers = -1;
    int32_t n_ubatch = 0;
    fusion_tensor_type cache_type_k = FUSION_TENSOR_TYPE_F16;
    fusion_tensor_type cache_type_v = FUSION_TENSOR_TYPE_F16;
    fusion_common_cpu_params cpuparams;
    fusion_common_cpu_params cpuparams_batch;
    std::vector<fusion_tensor_backend_dev_t> devices;
    std::vector<fusion_model_model_tensor_buft_override> tensor_buft_overrides;
};

struct fusion_common_params_speculative_ngram_mod {
    int32_t n_match = 24;
    int32_t n_max = 64;
    int32_t n_min = 48;
};

struct fusion_common_params_speculative_ngram_map {
    uint16_t size_n = 12;
    uint16_t size_m = 48;
    uint16_t min_hits = 1;
};

struct fusion_common_params_speculative_ngram_cache {
    std::string lookup_cache_static;
    std::string lookup_cache_dynamic;
};

struct fusion_common_params_speculative {
    std::vector<fusion_common_speculative_type> types = {FUSION_COMMON_SPECULATIVE_TYPE_NONE};
    double synth_len = -1.0;
    std::vector<double> synth_rates;
    fusion_common_params_speculative_draft draft;
    fusion_common_params_speculative_ngram_mod ngram_mod;
    fusion_common_params_speculative_ngram_map ngram_simple;
    fusion_common_params_speculative_ngram_map ngram_map_k;
    fusion_common_params_speculative_ngram_map ngram_map_k4v;
    fusion_common_params_speculative_ngram_cache ngram_cache;
    bool has_dft() const { return !draft.mparams.empty(); }
    bool has_synth() const { return synth_len != -1.0 || !synth_rates.empty(); }
    uint32_t need_n_rs_seq() const {
        bool needs_rs_seq = std::any_of(types.begin(), types.end(), [](fusion_common_speculative_type t) {
            return t == FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
                   t == FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 ||
                   t == FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                   t == FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                   t == FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
        return needs_rs_seq ? (uint32_t) draft.n_max : 0u;
    }
};

struct fusion_common_params_diffusion {
    int32_t steps = 128;
    bool visual_mode = false;
    float eps = 0;
    int32_t block_length = 0;
    int32_t algorithm = 4;
    float alg_temp = 0.0f;
    float cfg_scale = 0;
    bool add_gumbel_noise = false;
};

struct fusion_common_params {
    int32_t n_predict = -1;
    int32_t n_ctx = 0;
    int32_t n_batch = 2048;
    int32_t n_ubatch = 512;
    int32_t n_keep = 0;
    int32_t n_chunks = -1;
    int32_t n_parallel = 1;
    int32_t n_sequences = 1;
    int32_t n_outputs_max = 0;
    int32_t n_outputs_max_per_seq = 1;
    int32_t grp_attn_n = 1;
    int32_t grp_attn_w = 512;
    int32_t n_print = -1;
    float rope_freq_base = 0.0f;
    float rope_freq_scale = 0.0f;
    float yarn_ext_factor = -1.0f;
    float yarn_attn_factor = -1.0f;
    float yarn_beta_fast = -1.0f;
    float yarn_beta_slow = -1.0f;
    int32_t yarn_orig_ctx = 0;

    std::vector<fusion_tensor_backend_dev_t> devices;
    int32_t n_gpu_layers = -1;
    int32_t main_gpu = 0;
    float tensor_split[128] = {0};
    bool fit_params = true;
    bool fit_params_print = false;
    int32_t fit_params_min_ctx = 4096;
    std::vector<size_t> fit_params_target = std::vector<size_t>(fusion_model_max_devices(), 1024 * 1024 * 1024);

    fusion_model_split_mode split_mode = FUSION_MODEL_SPLIT_MODE_LAYER;
    fusion_model_load_mode load_mode = FUSION_MODEL_LOAD_MODE_AUTO;
    fusion_model_lazy_mode lazy_mode = FUSION_MODEL_LAZY_MODE_AUTO;

    fusion_common_cpu_params cpuparams;
    fusion_common_cpu_params cpuparams_batch;

    fusion_tensor_backend_sched_eval_callback cb_eval = nullptr;
    void * cb_eval_user_data = nullptr;

    fusion_tensor_numa_strategy numa = FUSION_TENSOR_NUMA_STRATEGY_DISABLED;

    fusion_model_rope_scaling_type rope_scaling_type = FUSION_MODEL_ROPE_SCALING_TYPE_UNSPECIFIED;
    fusion_model_pooling_type pooling_type = FUSION_MODEL_POOLING_TYPE_UNSPECIFIED;
    fusion_model_attention_type attention_type = FUSION_MODEL_ATTENTION_TYPE_UNSPECIFIED;
    fusion_model_flash_attn_type flash_attn_type = FUSION_MODEL_FLASH_ATTN_TYPE_AUTO;

    fusion_common_params_sampling sampling;
    fusion_common_params_speculative speculative;
    fusion_common_params_diffusion diffusion;

    fusion_common_params_model model;

    std::set<std::string> model_alias;
    std::set<std::string> model_tags;
    std::string hf_token;
    std::string prompt;
    std::string system_prompt;
    std::string prompt_file;
    std::string path_prompt_cache;
    std::string input_prefix;
    std::string input_suffix;
    std::string logits_file;
    std::string path_prompts_log_dir;

    std::string logits_output_dir = "data";
    bool save_logits = false;
    std::vector<std::string> tensor_filter;

    std::vector<std::string> in_files;
    std::vector<std::string> antiprompt;
    std::vector<fusion_model_model_kv_override> kv_overrides;
    std::vector<fusion_model_model_tensor_buft_override> tensor_buft_overrides;

    bool lora_init_without_apply = false;
    std::vector<fusion_common_adapter_lora_info> lora_adapters;
    std::vector<fusion_common_control_vector_load_info> control_vectors;

    int32_t verbosity = 3;
    int32_t control_vector_layer_start = -1;
    int32_t control_vector_layer_end = -1;
    bool offline = false;

    int32_t ppl_stride = 0;
    int32_t ppl_output_type = 0;
    bool hellaswag = false;
    size_t hellaswag_tasks = 400;
    bool winogrande = false;
    size_t winogrande_tasks = 0;
    bool multiple_choice = false;
    size_t multiple_choice_tasks = 0;
    bool kl_divergence = false;
    bool check = false;
    bool usage = false;
    bool completion = false;
    bool use_color = false;
    bool special = false;
    bool interactive = false;
    bool interactive_first = false;
    bool prompt_cache_all = false;
    bool prompt_cache_ro = false;
    bool escape = true;
    bool multiline_input = false;
    bool simple_io = false;
    bool cont_batching = true;
    bool no_perf = false;
    bool show_timings = true;
    bool ctx_shift = false;
    bool swa_full = false;
    bool kv_unified = false;
    bool input_prefix_bos = false;
    bool verbose_prompt = false;
    bool display_prompt = true;
    bool no_kv_offload = false;
    bool warmup = true;
    bool check_tensors = false;
    bool no_op_offload = false;
    bool no_extra_bufts = false;
    bool no_host = false;
    bool load_mtp = false;
    bool single_turn = false;

    fusion_tensor_type cache_type_k = FUSION_TENSOR_TYPE_F16;
    fusion_tensor_type cache_type_v = FUSION_TENSOR_TYPE_F16;

    size_t moe_cache_size = 0;
    float moe_cache_cpu_share = 0.0f;

    fusion_common_conversation_mode conversation_mode = FUSION_COMMON_CONVERSATION_MODE_AUTO;

    fusion_common_params_model mmproj;
    bool mmproj_use_gpu = true;
    fusion_tensor_backend_dev_t mmproj_device = nullptr;
    bool no_mmproj = false;
    std::vector<std::string> image;
    int image_min_tokens = -1;
    int image_max_tokens = -1;
    int fusion_mtmd_batch_max_tokens = 1024;

    float video_fps = 4.0f;
    int64_t video_timestamp_interval_ms = 5000;
    std::string video_ffmpeg_bin_dir;

    fusion_common_lr_opt lr;
    fusion_tensor_opt_optimizer_type optimizer = FUSION_TENSOR_OPT_OPTIMIZER_TYPE_ADAMW;
    float val_split = 0.05f;

    bool embedding = false;
    int32_t embd_normalize = 2;
    std::string embd_out;
    std::string embd_sep = "\n";
    std::string cls_sep = "\t";

    // server params
    int32_t port = 9931;
    bool reuse_port = false;
    int32_t timeout_read = 3600;
    int32_t timeout_write = timeout_read;
    int32_t sse_ping_interval = 30;
    int32_t n_threads_http = -1;
    int32_t n_cache_reuse = 0;
    bool cache_prompt = true;
    bool cache_idle_slots = true;
    int32_t n_ctx_checkpoints = 32;
    int32_t kv_unified_per_slot = 0;
    int32_t checkpoint_min_step = 8192;
    int32_t cache_ram_mib = 8192;
    bool cache_ram_explicit = false;

    bool fusion_server_connect = false;
    std::string fusion_server_connect_code;

    std::string public_path;
    std::string api_prefix;
    std::string chat_template;
    std::vector<std::string> hostnames = {"127.0.0.1"};
    bool use_jinja = true;

    std::string cors_origins = "*";
    std::string cors_methods = "GET, POST, DELETE, OPTIONS";
    std::string cors_headers = "*";
    bool cors_credentials = true;
    bool cors_origins_explicit = false;

    bool enable_chat_template = true;
    bool force_pure_content_parser = false;
    fusion_common_reasoning_format reasoning_format = FUSION_COMMON_REASONING_FORMAT_DEEPSEEK;
    int enable_reasoning = -1;
    bool prefill_assistant = true;
    int sleep_idle_seconds = -1;

    std::vector<std::string> api_keys;

    std::string ssl_file_key;
    std::string ssl_file_cert;

    std::map<std::string, std::string> default_template_kwargs;
    bool preserve_reasoning_specified = false;

    std::string server_base;

    // UI configs. UI-SEVERANCE: ui defaults to false in the Fusion build.
    bool ui = false;
    bool ui_agent = false;
    bool fusion_mcp_proxy = false;
    bool fusion_mcp_proxy_allow_private_urls = false;
    std::string ui_config_json;

    bool endpoint_slots = true;
    bool endpoint_props = false;
    bool endpoint_metrics = false;

    std::vector<std::string> fusion_server_tools;
    std::string fusion_server_tools_runtime;
    bool fusion_server_tools_allow_unauth = false;

    std::string mcp_servers_config;
    std::string mcp_servers_json;

    std::string models_dir;
    std::string models_preset;
    int models_max = 4;
    int models_memory_margin = 0;
    bool models_autoload = true;
    std::string models_preset_hf;

    bool log_json = false;

    std::string slot_save_path;
    std::string media_path;
    bool media_allow_private_urls = false;

    float slot_prompt_similarity = 0.1f;

    bool is_pp_shared = false;
    bool is_tg_separate = false;
    std::vector<int32_t> n_pp;
    std::vector<int32_t> n_tg;
    std::vector<int32_t> n_pl;

    std::vector<std::string> context_files;
    int32_t chunk_size = 64;
    std::string chunk_separator = "\n";

    int32_t n_junk = 250;
    int32_t i_pos = -1;

    int32_t n_out_freq = 10;
    int32_t n_save_freq = 0;
    int32_t i_chunk = 0;
    int8_t imat_dat = 0;
    bool process_output = false;
    bool compute_ppl = true;
    bool show_statistics = false;
    bool activation_statistics = false;
    bool parse_special = false;

    int n_pca_batch = 100;
    int n_pca_iterations = 1000;
    fusion_common_dimre_method cvector_dimre_method = FUSION_COMMON_DIMRE_METHOD_PCA;
    std::string cvector_positive_file = "tools/cvector-generator/positive.txt";
    std::string cvector_negative_file = "tools/cvector-generator/negative.txt";

    bool spm_infill = false;

    bool batched_bench_output_jsonl = false;

    bool tokenize_ids = false;
    bool tokenize_stdin = false;
    bool tokenize_no_bos = false;
    bool tokenize_show_count = false;

    std::string out_file;
    fusion_model_progress_callback fusion_server_load_progress_callback = nullptr;
    void * load_progress_callback_user_data = nullptr;
    bool no_alloc = false;

    std::string tts_lang;
    std::string tts_voice;
    std::string tts_speaker_file;
    std::string tts_speaker_text;

    bool is_gen_docs = false;
};

// ---------------------------------------------------------------------------
// init / info (stubs in model_shim_common.cpp)
// ---------------------------------------------------------------------------

void fusion_common_init();
void fusion_common_params_print_info(const fusion_common_params & params, bool print_devices = true);
std::string fusion_common_params_get_system_info(const fusion_common_params & params);
std::string fusion_common_get_env(const std::string & name, const std::string & def = "");
void fusion_common_set_env(const std::string & name, const std::string & value);
bool glob_match(const std::string & pattern, const std::string & str);
bool fs_validate_filename(const std::string & filename, bool allow_subdirs = false);
bool fs_is_directory(const std::string & path);
void fs_write_atomic(const std::filesystem::path & path, const std::string & data);
std::string wstring_to_utf8(const std::wstring & str);
bool fusion_common_is_tty(FILE * file);
bool fusion_common_tty_can_use_colors();
bool fusion_common_tty_enable_ansi();

// Finds the longest suffix of str that is a prefix of stop; returns its
// start index, or npos when str does not end with a partial stop.
inline size_t fusion_common_string_find_partial_stop(std::string_view str, std::string_view stop) {
    if (!str.empty() && !stop.empty()) {
        const size_t max_len = std::min(str.size(), stop.size());
        for (size_t len = max_len; len > 0; --len) {
            if (str.size() >= len && str.substr(str.size() - len) == stop.substr(0, len)) {
                return str.size() - len;
            }
        }
    }
    return std::string_view::npos;
}

// ---------------------------------------------------------------------------
// string utils (used across the server; C++20 std facilities where possible)
// ---------------------------------------------------------------------------

std::string fusion_common_string_format(const char * fmt, ...);
std::string fusion_common_string_strip(const std::string & str);
std::string fusion_common_string_get_sortable_timestamp();
std::string fusion_common_string_lcs(std::string_view a, std::string_view b);
std::string fusion_common_string_join(const std::vector<std::string> & values, const std::string & separator);
std::vector<std::string> fusion_common_string_split(const std::string & str, const std::string & delimiter);
std::string fusion_common_string_repeat(const std::string & str, size_t n);
void fusion_common_string_replace_all(std::string & s, const std::string & search, const std::string & replace);
std::string fusion_common_regex_escape(const std::string & s);

// OPT-L3-1 (C++20): starts_with/ends_with on std::string_view instead of
// hand-rolled compares.
inline bool fusion_common_string_starts_with(std::string_view str, std::string_view prefix) {
    return str.starts_with(prefix);
}
inline bool fusion_common_string_starts_with(std::string_view str, char prefix) {
    return !str.empty() && str.front() == prefix;
}
inline bool fusion_common_string_ends_with(std::string_view str, std::string_view suffix) {
    return str.ends_with(suffix);
}
inline bool fusion_common_string_remove_suffix(std::string & str, std::string_view suffix) {
    if (fusion_common_string_ends_with(str, suffix)) {
        str.erase(str.size() - suffix.size());
        return true;
    }
    return false;
}

template <class T>
static std::vector<T> fusion_common_string_split(const std::string & str, char delim) {
    static_assert(!std::is_same<T, std::string>::value, "use the std::string overload");
    std::vector<T> values;
    std::istringstream str_stream(str);
    std::string token;
    while (std::getline(str_stream, token, delim)) {
        T value;
        std::istringstream token_stream(token);
        if (!(token_stream >> value)) {
            throw std::invalid_argument("invalid value: \"" + token + "\"");
        }
        values.push_back(value);
    }
    return values;
}

template <>
inline std::vector<std::string> fusion_common_string_split<std::string>(const std::string & str, char delim) {
    std::vector<std::string> parts;
    size_t begin_pos = 0;
    size_t delim_pos = str.find(delim);
    while (delim_pos != std::string::npos) {
        std::string part = str.substr(begin_pos, delim_pos - begin_pos);
        parts.emplace_back(part);
        begin_pos = delim_pos + 1;
        delim_pos = str.find(delim, begin_pos);
    }
    parts.emplace_back(str.substr(begin_pos));
    return parts;
}

// Bare-name aliases kept for the translated server call sites that used the
// unprefixed upstream spellings in a few places (string_split<T> etc. are
// renamed by the translation script; these cover any stragglers).
template <class T>
static std::vector<T> string_split(const std::string & str, char delim) {
    return fusion_common_string_split<T>(str, delim);
}

// ---------------------------------------------------------------------------
// vocab utils (stubs: no runtime in this slice)
// ---------------------------------------------------------------------------

std::vector<fusion_model_token> fusion_common_tokenize(const fusion_model_context * ctx, const std::string & text, bool add_special, bool parse_special = false);
std::vector<fusion_model_token> fusion_common_tokenize(const fusion_model_vocab * vocab, const std::string & text, bool add_special, bool parse_special = false);
std::string fusion_common_token_to_piece(const fusion_model_context * ctx, fusion_model_token token, bool special = true);
std::string fusion_common_token_to_piece(const fusion_model_vocab * vocab, fusion_model_token token, bool special = true);
std::string fusion_common_detokenize(const fusion_model_context * ctx, const std::vector<fusion_model_token> & tokens, bool special = true);
std::string fusion_common_detokenize(const fusion_model_vocab * vocab, const std::vector<fusion_model_token> & tokens, bool special = true);

void fusion_common_embd_normalize(const float * inp, float * out, int n, int embd_norm);
float fusion_common_embd_similarity_cos(const float * embd1, const float * embd2, int n);

// ---------------------------------------------------------------------------
// decision models / gguf info (stubs)
// ---------------------------------------------------------------------------

enum fusion_common_decision_type {
    FUSION_COMMON_DECISION_TYPE_NONE,
    FUSION_COMMON_DECISION_TYPE_OPENJEV,
    FUSION_COMMON_DECISION_TYPE_LEV,
    FUSION_COMMON_DECISION_TYPE_KEV,
    FUSION_COMMON_DECISION_TYPE_NIMBLE,
    FUSION_COMMON_DECISION_TYPE_LAYA,
    FUSION_COMMON_DECISION_TYPE_CLEF,
    FUSION_COMMON_DECISION_TYPE_PPLX_DECIDER,
    FUSION_COMMON_DECISION_TYPE_VLLM_DECISION2,
    FUSION_COMMON_DECISION_TYPE_VLLM_D3,
    FUSION_COMMON_DECISION_TYPE_LFM2_D1,
    FUSION_COMMON_DECISION_TYPE_LFM2_D1_OMNI,
    FUSION_COMMON_DECISION_TYPE_GRANITE_SWITCH,
    FUSION_COMMON_DECISION_TYPE_H2O_LIGHTNING,
    FUSION_COMMON_DECISION_TYPE_MINICPM_OCR_JEV,
    FUSION_COMMON_DECISION_TYPE_LFM3_D1,
    FUSION_COMMON_DECISION_TYPE_LFM3_D1_OMNI,
    FUSION_COMMON_DECISION_TYPE_CLEF_OMNI,
    FUSION_COMMON_DECISION_TYPE_UNKNOWN,
};

#define FUSION_COMMON_DECISION_LFM3_D1_SET_SIZE 16

fusion_common_decision_type fusion_common_get_decision_type(const fusion_model * model);

struct fusion_common_gguf_info {
    fusion_common_decision_type decision_type = FUSION_COMMON_DECISION_TYPE_UNKNOWN;
    uint32_t n_ctx_train = 0;
    bool has_chat_tmpl = false;
    bool has_vision = false; // clip.has_vision_encoder in file metadata; false when absent
    bool has_audio = false;  // clip.has_audio_encoder in file metadata; false when absent
    std::string architecture_wire; // general.architecture (GGUF/.quant metadata; empty otherwise)
};

fusion_common_gguf_info fusion_common_get_gguf_info(const std::string & fname);

// ---------------------------------------------------------------------------
// context memory helpers (stubs)
// ---------------------------------------------------------------------------

enum fusion_common_context_seq_rm_type {
    FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_NO = 0,
    FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_PART = 1,
    FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_FULL = 2,
    FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_RS = 3,
};

fusion_common_context_seq_rm_type fusion_common_context_can_seq_rm(fusion_model_context * ctx);

struct fusion_common_memory {
    fusion_model_context * ctx_tgt = nullptr;
    fusion_model_context * ctx_dft = nullptr;
    void init(fusion_model_context * ctx_tgt_, fusion_model_context * ctx_dft_ = nullptr);
    void seq_rm(fusion_model_seq_id seq_id, fusion_model_pos p0, fusion_model_pos p1) const;
    void seq_add(fusion_model_seq_id seq_id, fusion_model_pos p0, fusion_model_pos p1, fusion_model_pos delta) const;
    void seq_cp(fusion_model_seq_id seq_id_src, fusion_model_seq_id seq_id_dst, fusion_model_pos p0, fusion_model_pos p1) const;
};

// ---------------------------------------------------------------------------
// batch helper (mirrors the pinned upstream common_batch shape; the entries
// list is maintained honestly, the rendered ext batch is a stub object)
// ---------------------------------------------------------------------------

struct fusion_common_batch {
    struct token {
        fusion_model_token id = FUSION_MODEL_TOKEN_NULL;
        std::array<fusion_model_pos, FUSION_TENSOR_MROPE_SECTIONS> pos = {};
        fusion_model_seq_id seq_id = -1;
        bool output = false;
        fusion_model_embd embd;
        fusion_model_embd state;
        std::vector<fusion_model_seq_id> seq_ids_extra;
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t embd_row = -1;
        int32_t state_row = -1;
    };

    std::vector<token> tokens;
    fusion_model_batch_ext_ptr batch;
    fusion_model_context * ctx = nullptr; // owning context for get()/process
    int32_t n_pos = 1;

    fusion_common_batch() = default;
    fusion_common_batch(fusion_model_context * ctx);

    fusion_model_batch_ext * get();
    fusion_model_batch_ext * get_sub_batch(int32_t off, int32_t n);

    bool has_token() const { return !tokens.empty() && tokens[0].id != FUSION_MODEL_TOKEN_NULL; }
    bool has_embd() const { return !tokens.empty() && tokens[0].embd.data != nullptr; }

    void clear();
    int32_t add(fusion_model_token id, fusion_model_pos pos, fusion_model_seq_id seq_id, bool output);
    int32_t add(fusion_model_token id, fusion_model_pos pos, const std::vector<fusion_model_seq_id> & seq_ids, bool output);
    bool add_seq(int32_t idx, fusion_model_seq_id seq_id);
    bool set_output(int32_t idx, bool value);
    bool set_embd(int32_t idx, fusion_model_embd embd);
    bool set_embd_state(int32_t idx, fusion_model_embd state);
    bool set_embd_state_row(int32_t idx, int32_t row);
    int32_t add_embd(fusion_model_embd embd, const fusion_model_pos * pos, fusion_model_seq_id seq_id, bool output);
    int32_t add_embd_row(int32_t row, const fusion_model_pos * pos, fusion_model_seq_id seq_id, bool output);
    int32_t size() const { return (int32_t) tokens.size(); }
};

fusion_common_batch fusion_common_batch_get_one(fusion_model_context * ctx, const fusion_model_token * tokens, int32_t n_tokens);
fusion_common_batch fusion_common_batch_get_one(fusion_model_context * ctx, const fusion_model_tokens & tokens);

// ---------------------------------------------------------------------------
// init result (stub: always a null model/context)
// ---------------------------------------------------------------------------

struct fusion_common_init_result {
    fusion_common_init_result(fusion_common_params & params, bool model_only = false);
    ~fusion_common_init_result();
    fusion_common_init_result(const fusion_common_init_result &) = delete;
    fusion_common_init_result & operator=(const fusion_common_init_result &) = delete;

    fusion_model * model();
    fusion_model_context * context();
    // Adopt a loaded model/context pair (owned by this result; destroyed
    // with it). Either pointer may be null.
    void adopt(fusion_model * model, fusion_model_context * ctx);
    fusion_common_sampler * sampler(fusion_model_seq_id seq_id);
    void reset_samplers();
    std::vector<fusion_model_adapter_lora_ptr> & lora();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using fusion_common_init_result_ptr = std::unique_ptr<fusion_common_init_result>;
fusion_common_init_result_ptr fusion_common_init_from_params(fusion_common_params & params, bool model_only = false);
void fusion_common_set_adapter_lora(fusion_model_context * ctx, std::vector<fusion_common_adapter_lora_info> & lora);

// ---------------------------------------------------------------------------
// prompt checkpoints (state capture is stubbed; bookkeeping is real)
// ---------------------------------------------------------------------------

#if defined(__APPLE__)
// libmalloc can keep freed pages in the process footprint, munmap returns them at once
template <typename T>
struct fusion_no_init_allocator : std::allocator<T> {
    using std::allocator<T>::allocator;

    template <typename U>
    fusion_no_init_allocator(const fusion_no_init_allocator<U> &) {}

    template <typename U> void construct(U * p) { ::new ((void *) p) U; }

    T * allocate(size_t n) {
        void * p = mmap(nullptr, n * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            throw std::bad_alloc();
        }
        return (T *) p;
    }

    void deallocate(T * p, size_t n) {
        munmap(p, n * sizeof(T));
    }
};

using fusion_common_state_data = std::vector<uint8_t, fusion_no_init_allocator<uint8_t>>;
#else
using fusion_common_state_data = std::vector<uint8_t>;
#endif

struct fusion_common_prompt_checkpoint {
    int64_t n_tokens = 0;
    int id_task = -1;
    fusion_model_pos pos_min = 0;
    fusion_model_pos pos_max = 0;
    fusion_common_state_data data_tgt;
    fusion_common_state_data data_dft;
    std::vector<uint8_t> data_spec;

    size_t size() const;
    bool empty() const;
    void clear();
    void update_pos(int64_t n_tokens_, fusion_model_pos pos_min_, fusion_model_pos pos_max_);
    void update_tgt(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_state_seq_flags flags);
    void update_dft(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_state_seq_flags flags);
    bool load_tgt(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_state_seq_flags flags) const;
    bool load_dft(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_state_seq_flags flags) const;
    void clear_tgt();
    void clear_dft();
};
