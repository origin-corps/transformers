// FUSION-SERVER-SHIM (L3 debt): registry-driven CLI parser + preset INI
// handling behind model_shim_arg.h. The registry covers the model server's
// own options; the common slice (L5) owns the full upstream option table.

#include "model_shim_arg.h"
#include "model_shim_chat.h"
#include "model_shim_sampling.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace fusion_common_arg_utils {

bool is_truthy(const std::string & value) {
    std::string v;
    v.reserve(value.size());
    for (char c : value) {
        v += (char) std::tolower((unsigned char) c);
    }
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

bool is_falsey(const std::string & value) {
    std::string v;
    v.reserve(value.size());
    for (char c : value) {
        v += (char) std::tolower((unsigned char) c);
    }
    return v == "0" || v == "false" || v == "no" || v == "off";
}

bool is_autoy(const std::string & value) {
    return value == "auto";
}

} // namespace fusion_common_arg_utils

void fusion_common_arg::apply(fusion_common_params & params, const std::string & value) const {
    switch (kind) {
        case kind_t::FLAG:
            if (handler_void) {
                handler_void(params);
            }
            break;
        case kind_t::BOOL:
            apply_bool(params, fusion_common_arg_utils::is_truthy(value));
            break;
        case kind_t::VALUE:
            if (handler_int) {
                handler_int(params, std::stoi(value));
            } else if (handler_string) {
                handler_string(params, value);
            }
            break;
        case kind_t::TWO_VALUES: {
            auto pos = value.find(' ');
            std::string first = pos == std::string::npos ? value : value.substr(0, pos);
            std::string second = pos == std::string::npos ? "" : value.substr(pos + 1);
            if (handler_str_str) {
                handler_str_str(params, first, second);
            }
            break;
        }
    }
}

void fusion_common_arg::apply_bool(fusion_common_params & params, bool value) const {
    if (handler_bool) {
        handler_bool(params, value);
    } else if (handler_void && value) {
        handler_void(params);
    } else if (handler_string) {
        handler_string(params, value ? "true" : "false");
    }
}

fusion_tensor_type fusion_common_parse_kv_cache_type(const std::string & value) {
    static const std::map<std::string, fusion_tensor_type> types = {
        {"f32", FUSION_TENSOR_TYPE_F32}, {"f16", FUSION_TENSOR_TYPE_F16},
        {"bf16", FUSION_TENSOR_TYPE_BF16}, {"q4_0", FUSION_TENSOR_TYPE_Q4_0},
        {"q4_1", FUSION_TENSOR_TYPE_Q4_1}, {"q5_0", FUSION_TENSOR_TYPE_Q5_0},
        {"q5_1", FUSION_TENSOR_TYPE_Q5_1}, {"q8_0", FUSION_TENSOR_TYPE_Q8_0},
        {"q8_1", FUSION_TENSOR_TYPE_Q8_1}, {"q2_k", FUSION_TENSOR_TYPE_Q2_K},
        {"q3_k", FUSION_TENSOR_TYPE_Q3_K}, {"q4_k", FUSION_TENSOR_TYPE_Q4_K},
        {"q5_k", FUSION_TENSOR_TYPE_Q5_K}, {"q6_k", FUSION_TENSOR_TYPE_Q6_K},
        {"iq2_xxs", FUSION_TENSOR_TYPE_IQ2_XXS}, {"iq2_xs", FUSION_TENSOR_TYPE_IQ2_XS},
        {"iq3_xxs", FUSION_TENSOR_TYPE_IQ3_XXS}, {"iq1_s", FUSION_TENSOR_TYPE_IQ1_S},
        {"iq4_nl", FUSION_TENSOR_TYPE_IQ4_NL}, {"iq3_s", FUSION_TENSOR_TYPE_IQ3_S},
        {"iq2_s", FUSION_TENSOR_TYPE_IQ2_S}, {"iq4_xs", FUSION_TENSOR_TYPE_IQ4_XS},
        {"i8", FUSION_TENSOR_TYPE_I8}, {"i16", FUSION_TENSOR_TYPE_I16},
        {"i32", FUSION_TENSOR_TYPE_I32}, {"i64", FUSION_TENSOR_TYPE_I64},
    };
    auto it = types.find(value);
    if (it == types.end()) {
        throw std::runtime_error("unknown cache type: " + value);
    }
    return it->second;
}

namespace {

using arg_kind = fusion_common_arg::kind_t;

void add_value(std::vector<fusion_common_arg> & out, const std::string & env, std::vector<std::string> args,
               std::function<void(fusion_common_params &, const std::string &)> handler) {
    fusion_common_arg arg;
    arg.env = env;
    arg.args = std::move(args);
    arg.kind = arg_kind::VALUE;
    arg.handler_string = std::move(handler);
    out.push_back(std::move(arg));
}

void add_int(std::vector<fusion_common_arg> & out, const std::string & env, std::vector<std::string> args,
             std::function<void(fusion_common_params &, int)> handler) {
    fusion_common_arg arg;
    arg.env = env;
    arg.args = std::move(args);
    arg.kind = arg_kind::VALUE;
    arg.handler_int = std::move(handler);
    out.push_back(std::move(arg));
}

void add_bool(std::vector<fusion_common_arg> & out, const std::string & env, std::vector<std::string> args,
              std::vector<std::string> args_neg,
              std::function<void(fusion_common_params &, bool)> handler) {
    fusion_common_arg arg;
    arg.env = env;
    arg.args = std::move(args);
    arg.args_neg = std::move(args_neg);
    arg.kind = arg_kind::BOOL;
    arg.handler_bool = std::move(handler);
    out.push_back(std::move(arg));
}

template <typename F>
void add_bool1(std::vector<fusion_common_arg> & out, const std::string & env, const std::string & flag, const std::string & neg, F handler) {
    add_bool(out, env, {flag}, {neg}, [handler](fusion_common_params & p, bool v) { handler(p, v); });
}

std::vector<std::string> split_csv(const std::string & value) {
    std::vector<std::string> out;
    for (auto & part : fusion_common_string_split<std::string>(value, ',')) {
        auto trimmed = fusion_common_string_strip(part);
        if (!trimmed.empty()) {
            out.push_back(trimmed);
        }
    }
    return out;
}

std::vector<fusion_common_arg> build_registry() {
    std::vector<fusion_common_arg> o;

    // model sources
    add_value(o, "LLAMA_ARG_MODEL", {"-m", "--model"}, [](fusion_common_params & p, const std::string & v) { p.model.path = v; });
    add_value(o, "LLAMA_ARG_MODEL_URL", {"-mu", "--model-url"}, [](fusion_common_params & p, const std::string & v) { p.model.url = v; });
    add_value(o, "LLAMA_ARG_DOCKER_REPO", {"--docker-repo"}, [](fusion_common_params & p, const std::string & v) { p.model.docker_repo = v; });
    add_value(o, "LLAMA_ARG_HF_REPO", {"-hf", "-hfr", "--hf-repo"}, [](fusion_common_params & p, const std::string & v) { p.model.hf_repo = v; });
    add_value(o, "LLAMA_ARG_HF_FILE", {"-hff", "--hf-file"}, [](fusion_common_params & p, const std::string & v) { p.model.hf_file = v; });
    add_value(o, "LLAMA_ARG_SHARD", {"--ple", "--shard"}, [](fusion_common_params & p, const std::string & v) {
        for (auto & part : split_csv(v)) {
            p.model.shards.push_back(part);
        }
    });
    add_value(o, "LLAMA_ARG_MMPROJ", {"-mm", "--mmproj"}, [](fusion_common_params & p, const std::string & v) { p.mmproj.path = v; });
    add_value(o, "LLAMA_ARG_MMPROJ_URL", {"-mmu", "--mmproj-url"}, [](fusion_common_params & p, const std::string & v) { p.mmproj.url = v; });
    add_bool(o, "LLAMA_ARG_MMPROJ_AUTO", {"--mmproj-auto"}, {"--no-mmproj", "--no-mmproj-auto"},
             [](fusion_common_params & p, bool v) { p.no_mmproj = !v; });
    add_bool(o, "LLAMA_ARG_MMPROJ_OFFLOAD", {"--mmproj-offload"}, {"--no-mmproj-offload"},
             [](fusion_common_params & p, bool v) { p.mmproj_use_gpu = v; });

    // server / router
    add_value(o, "LLAMA_ARG_HOST", {"--host"}, [](fusion_common_params & p, const std::string & v) { p.hostnames = split_csv(v); });
    add_int(o, "LLAMA_ARG_PORT", {"--port"}, [](fusion_common_params & p, int v) { p.port = v; });
    add_bool1(o, "LLAMA_ARG_REUSE_PORT", "--reuse-port", "--no-reuse-port", [](fusion_common_params & p, bool v) { p.reuse_port = v; });
    add_value(o, "LLAMA_ARG_API_KEY", {"--api-key"}, [](fusion_common_params & p, const std::string & v) { p.api_keys.push_back(v); });
    add_value(o, "LLAMA_ARG_API_KEY_FILE", {"--api-key-file"}, [](fusion_common_params & p, const std::string & v) {
        std::ifstream in(v);
        std::string line;
        while (std::getline(in, line)) {
            line = fusion_common_string_strip(line);
            if (!line.empty()) {
                p.api_keys.push_back(line);
            }
        }
    });
    add_value(o, "LLAMA_ARG_SSL_KEY_FILE", {"--ssl-key-file"}, [](fusion_common_params & p, const std::string & v) { p.ssl_file_key = v; });
    add_value(o, "LLAMA_ARG_SSL_CERT_FILE", {"--ssl-cert-file"}, [](fusion_common_params & p, const std::string & v) { p.ssl_file_cert = v; });
    add_value(o, "LLAMA_ARG_MODELS_DIR", {"--models-dir"}, [](fusion_common_params & p, const std::string & v) { p.models_dir = v; });
    add_value(o, "LLAMA_ARG_MODELS_PRESET", {"--models-preset"}, [](fusion_common_params & p, const std::string & v) { p.models_preset = v; });
    add_int(o, "LLAMA_ARG_MODELS_MAX", {"--models-max"}, [](fusion_common_params & p, int v) { p.models_max = v; });
    add_int(o, "LLAMA_ARG_MODELS_MEMORY_MARGIN", {"--models-memory-margin"}, [](fusion_common_params & p, int v) { p.models_memory_margin = v; });
    add_bool(o, "LLAMA_ARG_MODELS_AUTOLOAD", {"--models-autoload"}, {"--no-models-autoload"},
             [](fusion_common_params & p, bool v) { p.models_autoload = v; });
    add_bool1(o, "LLAMA_ARG_CONNECT", "--connect", "--no-connect", [](fusion_common_params & p, bool v) { p.fusion_server_connect = v; });
    add_value(o, "LLAMA_ARG_CONNECT_CODE", {"--connect-code"}, [](fusion_common_params & p, const std::string & v) { p.fusion_server_connect_code = v; });
    add_value(o, "LLAMA_ARG_ALIAS", {"-a", "--alias"}, [](fusion_common_params & p, const std::string & v) {
        for (auto & a : split_csv(v)) {
            p.model_alias.insert(a);
        }
    });
    add_value(o, "LLAMA_ARG_TAGS", {"--tags"}, [](fusion_common_params & p, const std::string & v) {
        for (auto & a : split_csv(v)) {
            p.model_tags.insert(a);
        }
    });
    add_value(o, "LLAMA_ARG_STATIC_PATH", {"--path"}, [](fusion_common_params & p, const std::string & v) { p.public_path = v; });
    add_value(o, "LLAMA_ARG_API_PREFIX", {"--api-prefix"}, [](fusion_common_params & p, const std::string & v) { p.api_prefix = v; });
    add_value(o, "LLAMA_ARG_SLOT_SAVE_PATH", {"--slot-save-path"}, [](fusion_common_params & p, const std::string & v) { p.slot_save_path = v; });
    add_value(o, "LLAMA_ARG_MEDIA_PATH", {"--media-path"}, [](fusion_common_params & p, const std::string & v) { p.media_path = v; });
    add_bool1(o, "LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS", "--media-allow-private-urls", "--no-media-allow-private-urls",
              [](fusion_common_params & p, bool v) { p.media_allow_private_urls = v; });
    add_int(o, "LLAMA_ARG_SLEEP_IDLE_SECONDS", {"--sleep-idle-seconds"}, [](fusion_common_params & p, int v) { p.sleep_idle_seconds = v; });
    add_int(o, "LLAMA_ARG_TIMEOUT_READ", {"--timeout-read"}, [](fusion_common_params & p, int v) { p.timeout_read = v; });
    add_int(o, "LLAMA_ARG_TIMEOUT_WRITE", {"--timeout-write"}, [](fusion_common_params & p, int v) { p.timeout_write = v; });
    add_int(o, "LLAMA_ARG_THREADS_HTTP", {"--threads-http"}, [](fusion_common_params & p, int v) { p.n_threads_http = v; });
    add_bool(o, "LLAMA_ARG_SLOTS", {"--slots"}, {"--no-slots"}, [](fusion_common_params & p, bool v) { p.endpoint_slots = v; });
    add_bool(o, "LLAMA_ARG_METRICS", {"--metrics"}, {"--no-metrics"}, [](fusion_common_params & p, bool v) { p.endpoint_metrics = v; });

    // CORS / UI / tools / MCP
    add_value(o, "LLAMA_ARG_CORS_ORIGINS", {"--cors-origins"}, [](fusion_common_params & p, const std::string & v) {
        p.cors_origins = v;
        p.cors_origins_explicit = true;
    });
    add_value(o, "LLAMA_ARG_CORS_METHODS", {"--cors-methods"}, [](fusion_common_params & p, const std::string & v) { p.cors_methods = v; });
    add_value(o, "LLAMA_ARG_CORS_HEADERS", {"--cors-headers"}, [](fusion_common_params & p, const std::string & v) { p.cors_headers = v; });
    add_bool(o, "LLAMA_ARG_CORS_CREDENTIALS", {"--cors-credentials"}, {"--no-cors-credentials"},
             [](fusion_common_params & p, bool v) { p.cors_credentials = v; });
    add_bool(o, "LLAMA_ARG_UI", {"--ui", "--webui"}, {"--no-ui", "--no-webui"}, [](fusion_common_params & p, bool v) { p.ui = v; });
    add_bool(o, "LLAMA_ARG_UI_MCP_PROXY", {"--ui-mcp-proxy", "--webui-mcp-proxy"}, {"--no-ui-mcp-proxy", "--no-webui-mcp-proxy"},
             [](fusion_common_params & p, bool v) { p.fusion_mcp_proxy = v; });
    add_bool1(o, "LLAMA_ARG_UI_MCP_PROXY_ALLOW_PRIVATE_URLS", "--ui-mcp-proxy-allow-private-urls", "--no-ui-mcp-proxy-allow-private-urls",
              [](fusion_common_params & p, bool v) { p.fusion_mcp_proxy_allow_private_urls = v; });
    add_value(o, "LLAMA_ARG_TOOLS", {"--tools"}, [](fusion_common_params & p, const std::string & v) { p.fusion_server_tools = split_csv(v); });
    add_value(o, "LLAMA_ARG_TOOLS_RUNTIME", {"--tools-runtime"}, [](fusion_common_params & p, const std::string & v) { p.fusion_server_tools_runtime = v; });
    add_bool1(o, "LLAMA_ARG_ALLOW_UNAUTHENTICATED_TOOLS", "--allow-unauthenticated-tools", "--no-allow-unauthenticated-tools",
              [](fusion_common_params & p, bool v) { p.fusion_server_tools_allow_unauth = v; });
    add_value(o, "LLAMA_ARG_MCP_SERVERS_CONFIG", {"--mcp-servers-config"}, [](fusion_common_params & p, const std::string & v) { p.mcp_servers_config = v; });
    add_value(o, "LLAMA_ARG_MCP_SERVERS_JSON", {"--mcp-servers-json"}, [](fusion_common_params & p, const std::string & v) { p.mcp_servers_json = v; });

    // logging
    add_value(o, "LLAMA_ARG_LOG_COLORS", {"--log-colors"}, [](fusion_common_params &, const std::string & v) {
        auto log = fusion_common_log_main();
        if (v == "on") {
            fusion_common_log_set_colors(log, FUSION_LOG_COLORS_ENABLED);
        } else if (v == "off") {
            fusion_common_log_set_colors(log, FUSION_LOG_COLORS_DISABLED);
        } else {
            fusion_common_log_set_colors(log, FUSION_LOG_COLORS_AUTO);
        }
    });
    add_value(o, "LLAMA_ARG_LOG_FILE", {"--log-file"}, [](fusion_common_params &, const std::string & v) {
        fusion_common_log_set_file(fusion_common_log_main(), v.c_str());
    });
    add_int(o, "LLAMA_ARG_LOG_VERBOSITY", {"-lv", "--verbosity", "--log-verbosity"}, [](fusion_common_params & p, int v) {
        p.verbosity = v;
        fusion_common_log_set_verbosity_thold(v);
    });
    add_bool(o, "LLAMA_ARG_LOG_PREFIX", {"--log-prefix"}, {"--no-log-prefix"}, [](fusion_common_params &, bool v) {
        fusion_common_log_set_prefix(fusion_common_log_main(), v);
    });
    add_bool(o, "LLAMA_ARG_LOG_TIMESTAMPS", {"--log-timestamps"}, {"--no-log-timestamps"}, [](fusion_common_params &, bool v) {
        fusion_common_log_set_timestamps(fusion_common_log_main(), v);
    });
    add_bool(o, "LLAMA_ARG_LOG_JSONL", {"--log-jsonl"}, {"--no-log-jsonl"}, [](fusion_common_params & p, bool v) {
        p.log_json = v;
        fusion_common_log_set_jsonl(v);
    });

    // generation / context basics
    add_int(o, "LLAMA_ARG_THREADS", {"-t", "--threads"}, [](fusion_common_params & p, int v) { p.cpuparams.n_threads = v; });
    add_int(o, "LLAMA_ARG_THREADS_BATCH", {"-tb", "--threads-batch"}, [](fusion_common_params & p, int v) { p.cpuparams_batch.n_threads = v; });
    add_int(o, "LLAMA_ARG_CTX_SIZE", {"-c", "--ctx-size"}, [](fusion_common_params & p, int v) { p.n_ctx = v; });
    add_int(o, "LLAMA_ARG_N_PREDICT", {"-n", "--predict", "--n-predict"}, [](fusion_common_params & p, int v) { p.n_predict = v; });
    add_int(o, "LLAMA_ARG_BATCH", {"-b", "--batch-size"}, [](fusion_common_params & p, int v) { p.n_batch = v; });
    add_int(o, "LLAMA_ARG_UBATCH", {"-ub", "--ubatch-size"}, [](fusion_common_params & p, int v) { p.n_ubatch = v; });
    add_int(o, "LLAMA_ARG_PARALLEL", {"-np", "--parallel"}, [](fusion_common_params & p, int v) { p.n_parallel = v; });
    add_int(o, "LLAMA_ARG_N_CACHE_REUSE", {"--cache-reuse"}, [](fusion_common_params & p, int v) { p.n_cache_reuse = v; });
    add_int(o, "LLAMA_ARG_CTX_CHECKPOINTS", {"-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"}, [](fusion_common_params & p, int v) { p.n_ctx_checkpoints = v; });
    add_int(o, "LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT", {"-cms", "--checkpoint-min-step"}, [](fusion_common_params & p, int v) { p.checkpoint_min_step = v; });
    add_int(o, "LLAMA_ARG_KV_UNIFIED_PER_SLOT", {"--kv-unified-per-slot"}, [](fusion_common_params & p, int v) { p.kv_unified_per_slot = v; });
    add_int(o, "LLAMA_ARG_CACHE_RAM", {"--cache-ram"}, [](fusion_common_params & p, int v) {
        p.cache_ram_mib = v;
        p.cache_ram_explicit = true;
    });
    add_bool(o, "LLAMA_ARG_CONT_BATCHING", {"-cb", "--cont-batching"}, {"-nocb", "--no-cont-batching"},
             [](fusion_common_params & p, bool v) { p.cont_batching = v; });
    add_bool(o, "LLAMA_ARG_KV_UNIFIED", {"-kvu", "--kv-unified"}, {"-no-kvu", "--no-kv-unified"},
             [](fusion_common_params & p, bool v) { p.kv_unified = v; });
    add_bool(o, "LLAMA_ARG_KV_OFFLOAD", {"-kvo", "--kv-offload"}, {"-nkvo", "--no-kv-offload"},
             [](fusion_common_params & p, bool v) { p.no_kv_offload = !v; });
    add_bool(o, "LLAMA_ARG_CACHE_PROMPT", {"--cache-prompt"}, {"--no-cache-prompt"}, [](fusion_common_params & p, bool v) { p.cache_prompt = v; });
    add_bool(o, "LLAMA_ARG_CACHE_IDLE_SLOTS", {"--cache-idle-slots"}, {"--no-cache-idle-slots"},
             [](fusion_common_params & p, bool v) { p.cache_idle_slots = v; });
    add_bool1(o, "LLAMA_ARG_SWA_FULL", "--swa-full", "--no-swa-full", [](fusion_common_params & p, bool v) { p.swa_full = v; });
    add_bool(o, "LLAMA_ARG_CONTEXT_SHIFT", {"--context-shift"}, {"--no-context-shift"}, [](fusion_common_params & p, bool v) { p.ctx_shift = v; });
    add_bool1(o, "LLAMA_ARG_EMBEDDING", "--embedding", "--no-embedding", [](fusion_common_params & p, bool v) { p.embedding = v; });
    add_bool1(o, "LLAMA_ARG_OFFLINE", "--offline", "--no-offline", [](fusion_common_params & p, bool v) { p.offline = v; });
    add_bool1(o, "LLAMA_ARG_WARMUP", "--warmup", "--no-warmup", [](fusion_common_params & p, bool v) { p.warmup = v; });
    add_value(o, "LLAMA_ARG_CACHE_TYPE_K", {"-ctk", "--cache-type-k"}, [](fusion_common_params & p, const std::string & v) { p.cache_type_k = fusion_common_parse_kv_cache_type(v); });
    add_value(o, "LLAMA_ARG_CACHE_TYPE_V", {"-ctv", "--cache-type-v"}, [](fusion_common_params & p, const std::string & v) { p.cache_type_v = fusion_common_parse_kv_cache_type(v); });
    add_value(o, "LLAMA_ARG_POOLING", {"--pooling"}, [](fusion_common_params & p, const std::string & v) {
        if (v == "none") {
            p.pooling_type = FUSION_MODEL_POOLING_TYPE_NONE;
        } else if (v == "mean") {
            p.pooling_type = FUSION_MODEL_POOLING_TYPE_MEAN;
        } else if (v == "cls") {
            p.pooling_type = FUSION_MODEL_POOLING_TYPE_CLS;
        } else if (v == "last") {
            p.pooling_type = FUSION_MODEL_POOLING_TYPE_LAST;
        } else if (v == "rank") {
            p.pooling_type = FUSION_MODEL_POOLING_TYPE_RANK;
        }
    });
    add_value(o, "LLAMA_ARG_ROPE_FREQ_BASE", {"--rope-freq-base"}, [](fusion_common_params & p, const std::string & v) { p.rope_freq_base = std::stof(v); });
    add_value(o, "LLAMA_ARG_ROPE_FREQ_SCALE", {"--rope-freq-scale"}, [](fusion_common_params & p, const std::string & v) { p.rope_freq_scale = std::stof(v); });
    add_value(o, "LLAMA_ARG_ROPE_SCALING_TYPE", {"--rope-scaling"}, [](fusion_common_params & p, const std::string & v) {
        if (v == "none") {
            p.rope_scaling_type = FUSION_MODEL_ROPE_SCALING_TYPE_NONE;
        } else if (v == "linear") {
            p.rope_scaling_type = FUSION_MODEL_ROPE_SCALING_TYPE_LINEAR;
        } else if (v == "yarn") {
            p.rope_scaling_type = FUSION_MODEL_ROPE_SCALING_TYPE_YARN;
        } else if (v == "longrope") {
            p.rope_scaling_type = FUSION_MODEL_ROPE_SCALING_TYPE_LONGROPE;
        }
    });

    // fit / flash-attn: optional-value flags
    {
        fusion_common_arg arg;
        arg.env = "LLAMA_ARG_FLASH_ATTN";
        arg.args = {"-fa", "--flash-attn"};
        arg.kind = arg_kind::VALUE;
        arg.value_optional = true;
        arg.value_default = "auto";
        arg.handler_string = [](fusion_common_params & p, const std::string & v) {
            if (v == "on") {
                p.flash_attn_type = FUSION_MODEL_FLASH_ATTN_TYPE_ENABLED;
            } else if (v == "off") {
                p.flash_attn_type = FUSION_MODEL_FLASH_ATTN_TYPE_DISABLED;
            } else {
                p.flash_attn_type = FUSION_MODEL_FLASH_ATTN_TYPE_AUTO;
            }
        };
        o.push_back(std::move(arg));
    }
    {
        fusion_common_arg arg;
        arg.env = "LLAMA_ARG_FIT";
        arg.args = {"-fit", "--fit"};
        arg.kind = arg_kind::VALUE;
        arg.value_optional = true;
        arg.value_default = "on";
        arg.handler_string = [](fusion_common_params & p, const std::string & v) {
            p.fit_params = v != "off";
        };
        o.push_back(std::move(arg));
    }

    // sampling basics
    add_int(o, "LLAMA_ARG_SEED", {"-s", "--seed"}, [](fusion_common_params & p, int v) { p.sampling.seed = (uint32_t) v; });
    add_value(o, "LLAMA_ARG_TEMPERATURE", {"--temp", "--temperature"}, [](fusion_common_params & p, const std::string & v) { p.sampling.temp = std::stof(v); });
    add_int(o, "LLAMA_ARG_TOP_K", {"--top-k"}, [](fusion_common_params & p, int v) { p.sampling.top_k = v; });
    add_value(o, "LLAMA_ARG_TOP_P", {"--top-p"}, [](fusion_common_params & p, const std::string & v) { p.sampling.top_p = std::stof(v); });
    add_value(o, "LLAMA_ARG_MIN_P", {"--min-p"}, [](fusion_common_params & p, const std::string & v) { p.sampling.min_p = std::stof(v); });
    add_value(o, "LLAMA_ARG_SAMPLERS", {"--samplers"}, [](fusion_common_params & p, const std::string & v) {
        p.sampling.samplers = fusion_common_sampler_types_from_names(split_csv(v));
    });

    // chat templates / reasoning
    add_value(o, "LLAMA_ARG_CHAT_TEMPLATE", {"--chat-template"}, [](fusion_common_params & p, const std::string & v) { p.chat_template = v; });
    add_bool(o, "LLAMA_ARG_JINJA", {"--jinja"}, {"--no-jinja"}, [](fusion_common_params & p, bool v) { p.use_jinja = v; });
    add_value(o, "LLAMA_ARG_REASONING_FORMAT", {"--reasoning-format"}, [](fusion_common_params & p, const std::string & v) {
        p.reasoning_format = fusion_common_reasoning_format_from_name(v);
    });

    // speculative
    add_value(o, "LLAMA_ARG_SPEC_TYPE", {"--spec-type"}, [](fusion_common_params & p, const std::string & v) {
        p.speculative.types = fusion_common_speculative_types_from_names(split_csv(v));
    });
    add_value(o, "LLAMA_ARG_SPEC_DRAFT_HF_REPO", {"--spec-draft-hf-repo"}, [](fusion_common_params & p, const std::string & v) {
        p.speculative.draft.mparams.hf_repo = v;
    });
    add_value(o, "LLAMA_ARG_SPEC_DRAFT_MODEL", {"--spec-draft-model"}, [](fusion_common_params & p, const std::string & v) {
        p.speculative.draft.mparams.path = v;
    });

    // multimodal
    add_int(o, "LLAMA_ARG_IMAGE_MIN_TOKENS", {"--image-min-tokens"}, [](fusion_common_params & p, int v) { p.image_min_tokens = v; });
    add_int(o, "LLAMA_ARG_IMAGE_MAX_TOKENS", {"--image-max-tokens"}, [](fusion_common_params & p, int v) { p.image_max_tokens = v; });
    add_int(o, "LLAMA_ARG_MTMD_BATCH_MAX_TOKENS", {"--mtmd-batch-max-tokens"}, [](fusion_common_params & p, int v) { p.fusion_mtmd_batch_max_tokens = v; });
    add_value(o, "LLAMA_ARG_VIDEO_FPS", {"--video-fps"}, [](fusion_common_params & p, const std::string & v) { p.video_fps = std::stof(v); });
    add_int(o, "LLAMA_ARG_VIDEO_TIMESTAMP_INTERVAL", {"--video-timestamp-interval"}, [](fusion_common_params & p, int v) { p.video_timestamp_interval_ms = v; });
    add_value(o, "LLAMA_ARG_VIDEO_FFMPEG_DIR", {"--video-ffmpeg-dir"}, [](fusion_common_params & p, const std::string & v) { p.video_ffmpeg_bin_dir = v; });

    fusion_common_params_add_preset_options(o);
    return o;
}

struct flag_hit {
    const fusion_common_arg * arg = nullptr;
    bool negated = false;
};

flag_hit find_flag(const std::vector<fusion_common_arg> & options, const std::string & flag) {
    for (const auto & arg : options) {
        for (const auto & a : arg.args) {
            if (a == flag) {
                return {&arg, false};
            }
        }
        for (const auto & a : arg.args_neg) {
            if (a == flag) {
                return {&arg, true};
            }
        }
    }
    return {};
}

void print_usage_default(const std::vector<fusion_common_arg> & options) {
    std::printf("Usage: fusion-model-server [options]\n\nOptions:\n");
    for (const auto & arg : options) {
        if (arg.is_preset_only) {
            continue;
        }
        std::printf("  ");
        for (size_t i = 0; i < arg.args.size(); i++) {
            std::printf("%s%s", i == 0 ? "" : ", ", arg.args[i].c_str());
        }
        for (const auto & neg : arg.args_neg) {
            std::printf(", %s", neg.c_str());
        }
        if (arg.kind == fusion_common_arg::kind_t::VALUE) {
            std::printf(" VALUE");
        }
        if (!arg.env.empty()) {
            std::printf("  (env: %s)", arg.env.c_str());
        }
        std::printf("\n");
    }
}

bool parse_into(int argc, char ** argv, fusion_common_params & params, const std::vector<fusion_common_arg> & options,
                std::map<fusion_common_arg, std::string> * out_map, std::set<std::string> * applied_envs) {
    auto apply_value = [&](const fusion_common_arg & arg, const std::string & value) {
        if (out_map != nullptr) {
            (*out_map)[arg] = value;
            return;
        }
        arg.apply(params, value);
        if (applied_envs != nullptr && !arg.env.empty()) {
            applied_envs->insert(arg.env);
        }
    };
    auto apply_bool = [&](const fusion_common_arg & arg, bool value) {
        if (out_map != nullptr) {
            (*out_map)[arg] = value ? "true" : "false";
            return;
        }
        arg.apply_bool(params, value);
        if (applied_envs != nullptr && !arg.env.empty()) {
            applied_envs->insert(arg.env);
        }
    };

    for (int i = 1; i < argc; i++) {
        std::string token = argv[i];
        std::string inline_value;
        bool has_inline = false;
        auto eq = token.find('=');
        std::string flag = token;
        if (eq != std::string::npos && token.size() > 1 && token[0] == '-') {
            flag = token.substr(0, eq);
            inline_value = token.substr(eq + 1);
            has_inline = true;
        }
        auto hit = find_flag(options, flag);
        if (hit.arg == nullptr) {
            std::fprintf(stderr, "error: unknown argument: %s\n", token.c_str());
            return false;
        }
        const fusion_common_arg & arg = *hit.arg;
        try {
            switch (arg.kind) {
                case fusion_common_arg::kind_t::FLAG:
                    apply_value(arg, "true");
                    break;
                case fusion_common_arg::kind_t::BOOL:
                    if (has_inline) {
                        apply_bool(arg, fusion_common_arg_utils::is_truthy(inline_value));
                    } else {
                        apply_bool(arg, !hit.negated);
                    }
                    break;
                case fusion_common_arg::kind_t::VALUE: {
                    std::string value;
                    if (has_inline) {
                        value = inline_value;
                    } else if (i + 1 < argc && argv[i + 1][0] != '-' ) {
                        value = argv[++i];
                    } else if (i + 1 < argc && std::string(argv[i + 1]).size() > 0 && argv[i + 1][0] != '-') {
                        value = argv[++i];
                    } else if (arg.value_optional) {
                        value = arg.value_default;
                    } else {
                        std::fprintf(stderr, "error: missing value for argument: %s\n", flag.c_str());
                        return false;
                    }
                    apply_value(arg, value);
                    break;
                }
                case fusion_common_arg::kind_t::TWO_VALUES: {
                    if (i + 2 >= argc) {
                        std::fprintf(stderr, "error: missing values for argument: %s\n", flag.c_str());
                        return false;
                    }
                    apply_value(arg, std::string(argv[i + 1]) + " " + argv[i + 2]);
                    i += 2;
                    break;
                }
            }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "error: invalid value for argument %s: %s\n", flag.c_str(), e.what());
            return false;
        }
    }
    return true;
}

} // namespace

void fusion_common_params_add_preset_options(std::vector<fusion_common_arg> & args) {
    auto add_only = [&](const char * env) {
        fusion_common_arg arg;
        arg.env = env;
        arg.kind = fusion_common_arg::kind_t::VALUE;
        arg.is_preset_only = true;
        args.push_back(std::move(arg));
    };
    add_only(FUSION_COMMON_ARG_PRESET_LOAD_ON_STARTUP);
    add_only(FUSION_COMMON_ARG_PRESET_STOP_TIMEOUT);
    add_only(FUSION_COMMON_ARG_PRESET_DEDUP_CACHE_MODELS);
}

fusion_common_params_context fusion_common_params_parser_init(fusion_common_params & params, fusion_model_example ex, void (*print_usage)(int, char **)) {
    fusion_common_params_context ctx(params);
    ctx.ex = ex;
    ctx.print_usage = print_usage;
    ctx.options = build_registry();
    return ctx;
}

bool fusion_common_params_parse(int argc, char ** argv, fusion_common_params & params, fusion_model_example ex, void (*print_usage)(int, char **)) {
    for (int i = 1; i < argc; i++) {
        std::string token = argv[i];
        if (token == "-h" || token == "--help") {
            if (print_usage != nullptr) {
                print_usage(argc, argv);
            } else {
                auto ctx = fusion_common_params_parser_init(params, ex);
                print_usage_default(ctx.options);
            }
            std::exit(0);
        }
    }
    auto ctx = fusion_common_params_parser_init(params, ex);
    std::set<std::string> applied_envs;
    if (!parse_into(argc, argv, params, ctx.options, nullptr, &applied_envs)) {
        return false;
    }
    // environment fallback for options not set on the command line
    for (const auto & arg : ctx.options) {
        if (arg.env.empty() || arg.is_preset_only || applied_envs.count(arg.env) > 0) {
            continue;
        }
        const char * value = std::getenv(arg.env.c_str());
        if (value == nullptr) {
            continue;
        }
        try {
            arg.apply(params, value);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "error: invalid value in environment variable %s: %s\n", arg.env.c_str(), e.what());
            return false;
        }
    }
    return true;
}

void fusion_common_print_available_devices() {
    FUSION_LOG_INF("%s", "fusion_common shim: no accelerators are enumerated in this slice\n");
}

bool fusion_common_params_to_map(int argc, char ** argv, fusion_model_example ex, std::map<fusion_common_arg, std::string> & out_map) {
    fusion_common_params dummy;
    auto ctx = fusion_common_params_parser_init(dummy, ex);
    return parse_into(argc, argv, dummy, ctx.options, &out_map, nullptr);
}

// ---------------------------------------------------------------------------
// models handler (stub)
// ---------------------------------------------------------------------------

fusion_common_models_handler fusion_common_models_handler_init(const fusion_common_params & params, fusion_model_example) {
    fusion_common_models_handler handler;
    handler.opts.offline = params.offline;
    handler.opts.bearer_token = params.hf_token;
    handler.plan = fusion_common_download_get_hf_plan(params.model, handler.opts);
    return handler;
}

bool fusion_common_models_handler_is_preset_repo(const fusion_common_models_handler & handler) {
    return !handler.plan.preset.local_path.empty() || !handler.plan.preset.url.empty();
}

std::string fusion_common_get_default_local_path(const std::string & url) {
    std::string name = url;
    auto slash = name.rfind('/');
    if (slash != std::string::npos) {
        name = name.substr(slash + 1);
    }
    auto query = name.find('?');
    if (query != std::string::npos) {
        name = name.substr(0, query);
    }
    return hf_cache::get_cache_path() + "/" + name;
}

void fusion_common_models_handler_apply(fusion_common_models_handler &, fusion_common_params & params, fusion_common_download_callback *) {
    if (!params.model.path.empty()) {
        return;
    }
    if (!params.model.hf_repo.empty() || !params.model.url.empty() || !params.model.docker_repo.empty()) {
        throw std::runtime_error("fusion_common shim: downloading/resolving models is not implemented in this slice");
    }
}

// ---------------------------------------------------------------------------
// presets
// ---------------------------------------------------------------------------

namespace {

const fusion_common_arg * find_by_env(const fusion_common_preset_context & ctx, const std::string & env) {
    auto it = ctx.key_to_opt.find(env);
    return it == ctx.key_to_opt.end() ? nullptr : &it->second;
}

std::string strip_quotes(std::string value) {
    value = fusion_common_string_strip(value);
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
        value = value.substr(1, value.size() - 2);
    }
    return value;
}

} // namespace

fusion_common_preset_context::fusion_common_preset_context(fusion_model_example ex) : ctx_params(default_params) {
    ctx_params.ex = ex;
    ctx_params.options = build_registry();
    for (const auto & arg : ctx_params.options) {
        if (!arg.env.empty()) {
            key_to_opt[arg.env] = arg;
        }
    }
}

std::vector<std::string> fusion_common_preset::to_args(const std::string & bin_path) const {
    std::vector<std::string> out;
    if (!bin_path.empty()) {
        out.push_back(bin_path);
    }
    for (const auto & [arg, value] : options) {
        if (arg.args.empty()) {
            continue;
        }
        switch (arg.kind) {
            case fusion_common_arg::kind_t::FLAG:
                out.push_back(arg.args[0]);
                break;
            case fusion_common_arg::kind_t::BOOL:
                if (fusion_common_arg_utils::is_truthy(value)) {
                    out.push_back(arg.args[0]);
                } else if (!arg.args_neg.empty()) {
                    out.push_back(arg.args_neg[0]);
                }
                break;
            case fusion_common_arg::kind_t::VALUE:
            case fusion_common_arg::kind_t::TWO_VALUES:
                out.push_back(arg.args[0]);
                out.push_back(value);
                break;
        }
    }
    return out;
}

std::string fusion_common_preset::to_ini() const {
    std::string out = "[" + name + "]\n";
    for (const auto & [arg, value] : options) {
        if (arg.env.empty()) {
            continue;
        }
        out += arg.env + " = " + value + "\n";
    }
    return out;
}

void fusion_common_preset::set_option(const fusion_common_preset_context & ctx, const std::string & env, const std::string & value) {
    const auto * arg = find_by_env(ctx, env);
    if (arg == nullptr) {
        throw std::runtime_error("fusion_common_preset: unknown option key: " + env);
    }
    options[*arg] = value;
}

void fusion_common_preset::unset_option(const std::string & env) {
    for (auto it = options.begin(); it != options.end();) {
        if (it->first.env == env) {
            it = options.erase(it);
        } else {
            ++it;
        }
    }
}

bool fusion_common_preset::get_option(const std::string & env, std::string & value) const {
    for (const auto & [arg, v] : options) {
        if (arg.env == env) {
            value = v;
            return true;
        }
    }
    return false;
}

void fusion_common_preset::merge(const fusion_common_preset & other) {
    for (const auto & [arg, value] : other.options) {
        options[arg] = value;
    }
}

void fusion_common_preset::apply_to_params(fusion_common_params & params, const std::set<std::string> & handled_keys) const {
    for (const auto & [arg, value] : options) {
        if (handled_keys.count(arg.env) > 0) {
            continue;
        }
        if (arg.handler_bool || arg.handler_string || arg.handler_int || arg.handler_void || arg.handler_str_str) {
            try {
                arg.apply(params, value);
            } catch (const std::exception & e) {
                FUSION_LOG_WRN("preset option %s failed to apply: %s\n", arg.env.c_str(), e.what());
            }
        }
    }
}

fusion_common_presets fusion_common_preset_context::load_from_ini(const std::filesystem::path & path, fusion_common_preset & global) const {
    fusion_common_presets presets;
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("fusion_common_preset: cannot open preset file: " + path.string());
    }
    std::string current_name = "global";
    auto preset_for = [&](const std::string & name) -> fusion_common_preset & {
        if (name == "global") {
            return global;
        }
        auto & preset = presets[name];
        preset.name = name;
        return preset;
    };
    std::string line;
    while (std::getline(in, line)) {
        line = fusion_common_string_strip(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') {
            continue;
        }
        if (line.front() == '[' && line.back() == ']') {
            current_name = fusion_common_string_strip(line.substr(1, line.size() - 2));
            if (current_name.empty()) {
                current_name = "global";
            }
            (void) preset_for(current_name);
            continue;
        }
        auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string key = fusion_common_string_strip(line.substr(0, eq));
        std::string value = strip_quotes(line.substr(eq + 1));
        const fusion_common_arg * arg = find_by_env(*this, key);
        if (arg == nullptr) {
            auto hit = find_flag(ctx_params.options, key);
            if (hit.arg == nullptr) {
                hit = find_flag(ctx_params.options, "--" + key);
            }
            arg = hit.arg;
        }
        if (arg == nullptr) {
            if (ignore_unknown_keys) {
                continue;
            }
            throw std::runtime_error("fusion_common_preset: unknown preset option: " + key);
        }
        preset_for(current_name).options[*arg] = value;
    }
    return presets;
}

fusion_common_presets fusion_common_preset_context::load_from_cache() const {
    return {};
}

fusion_common_presets fusion_common_preset_context::load_from_models_dir(const std::string & models_dir) const {
    fusion_common_presets presets;
    std::error_code ec;
    if (!std::filesystem::is_directory(models_dir, ec)) {
        return presets;
    }
    std::vector<std::filesystem::path> entries;
    for (const auto & entry : std::filesystem::directory_iterator(models_dir, ec)) {
        entries.push_back(entry.path());
    }
    std::sort(entries.begin(), entries.end());
    for (const auto & path : entries) {
        std::string ext = path.extension().string();
        if (ext == ".gguf" || ext == ".quant") {
            fusion_common_preset preset;
            preset.name = path.stem().string();
            if (const auto * arg = find_by_env(*this, "LLAMA_ARG_MODEL")) {
                preset.options[*arg] = path.string();
            }
            presets[preset.name] = std::move(preset);
        } else if (ext == ".ini") {
            fusion_common_preset global;
            auto from_ini = load_from_ini(path, global);
            for (auto & [name, preset] : from_ini) {
                preset.merge(global);
                presets[name] = std::move(preset);
            }
        }
    }
    return presets;
}

fusion_common_preset fusion_common_preset_context::load_from_args(int argc, char ** argv) const {
    fusion_common_preset preset;
    std::map<fusion_common_arg, std::string> map;
    fusion_common_params dummy;
    auto ctx = fusion_common_params_parser_init(dummy, ctx_params.ex);
    (void) ctx;
    // lenient variant of parse_into: unknown tokens are skipped
    for (int i = 1; i < argc; i++) {
        std::string token = argv[i];
        std::string inline_value;
        bool has_inline = false;
        auto eq = token.find('=');
        std::string flag = token;
        if (eq != std::string::npos && token.size() > 1 && token[0] == '-') {
            flag = token.substr(0, eq);
            inline_value = token.substr(eq + 1);
            has_inline = true;
        }
        auto hit = find_flag(ctx_params.options, flag);
        if (hit.arg == nullptr) {
            if (ignore_unknown_keys) {
                continue;
            }
            throw std::runtime_error("fusion_common_preset: unknown argument: " + token);
        }
        const fusion_common_arg & arg = *hit.arg;
        switch (arg.kind) {
            case fusion_common_arg::kind_t::FLAG:
                map[arg] = "true";
                break;
            case fusion_common_arg::kind_t::BOOL:
                map[arg] = has_inline ? (fusion_common_arg_utils::is_truthy(inline_value) ? "true" : "false")
                                      : (hit.negated ? "false" : "true");
                break;
            case fusion_common_arg::kind_t::VALUE:
                if (has_inline) {
                    map[arg] = inline_value;
                } else if (i + 1 < argc) {
                    map[arg] = argv[++i];
                } else if (arg.value_optional) {
                    map[arg] = arg.value_default;
                }
                break;
            case fusion_common_arg::kind_t::TWO_VALUES:
                if (i + 2 < argc) {
                    map[arg] = std::string(argv[i + 1]) + " " + argv[i + 2];
                    i += 2;
                }
                break;
        }
    }
    preset.options = map;
    return preset;
}

fusion_common_presets fusion_common_preset_context::cascade(const fusion_common_presets & base, const fusion_common_presets & added) const {
    auto out = base;
    for (const auto & [name, preset] : added) {
        auto it = out.find(name);
        if (it == out.end()) {
            out[name] = preset;
        } else {
            it->second.merge(preset);
        }
    }
    return out;
}

fusion_common_presets fusion_common_preset_context::cascade(const fusion_common_preset & base, const fusion_common_presets & presets) const {
    fusion_common_presets out;
    for (const auto & [name, preset] : presets) {
        auto merged = base;
        merged.name = preset.name;
        merged.merge(preset);
        out[name] = std::move(merged);
    }
    return out;
}
