#pragma once

// FUSION-SERVER-SHIM (L3 debt): CLI/preset surface consumed by the model
// server. This provides a working registry-driven parser and preset INI
// handling for the server's own options (env keys keep their pinned
// upstream spellings, e.g. "LLAMA_ARG_HOST", because preset files and the
// environment are formats). Options outside the registry are rejected like
// the upstream parser. The common slice (L5) owns the full option table
// and replaces this header.

#include "model_shim_misc.h"

#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#define FUSION_COMMON_ARG_PRESET_LOAD_ON_STARTUP "__PRESET_LOAD_ON_STARTUP"
#define FUSION_COMMON_ARG_PRESET_STOP_TIMEOUT "__PRESET_STOP_TIMEOUT"
#define FUSION_COMMON_ARG_PRESET_DEDUP_CACHE_MODELS "__PRESET_DEDUP_CACHE_MODELS"

fusion_tensor_type fusion_common_parse_kv_cache_type(const std::string & value);

struct fusion_common_arg {
    std::string env; // env/preset key, e.g. "LLAMA_ARG_HOST" (format string, unchanged)
    std::vector<std::string> args;
    std::vector<std::string> args_neg;
    enum class kind_t { FLAG, VALUE, BOOL, TWO_VALUES } kind = kind_t::FLAG;
    bool is_sampling = false;
    bool is_spec = false;
    bool is_preset_only = false;
    bool value_optional = false; // VALUE kind: a missing value uses value_default
    std::string value_default;
    std::function<void(fusion_common_params &, bool)> handler_bool;
    std::function<void(fusion_common_params &, const std::string &)> handler_string;
    std::function<void(fusion_common_params &, int)> handler_int;
    std::function<void(fusion_common_params &)> handler_void;
    std::function<void(fusion_common_params &, const std::string &, const std::string &)> handler_str_str;

    fusion_common_arg() = default;

    bool operator<(const fusion_common_arg & other) const {
        if (env != other.env) {
            return env < other.env;
        }
        return args < other.args;
    }
    bool operator==(const fusion_common_arg & other) const {
        return env == other.env;
    }

    void apply(fusion_common_params & params, const std::string & value) const;
    void apply_bool(fusion_common_params & params, bool value) const;
};

namespace fusion_common_arg_utils {
bool is_truthy(const std::string & value);
bool is_falsey(const std::string & value);
bool is_autoy(const std::string & value);
} // namespace fusion_common_arg_utils

struct fusion_common_params_context {
    fusion_model_example ex = FUSION_MODEL_EXAMPLE_COMMON;
    fusion_common_params & params;
    std::vector<fusion_common_arg> options;
    void (*print_usage)(int, char **) = nullptr;
    fusion_common_params_context(fusion_common_params & params_) : params(params_) {}
};

bool fusion_common_params_parse(int argc, char ** argv, fusion_common_params & params, fusion_model_example ex, void (*print_usage)(int, char **) = nullptr);
void fusion_common_print_available_devices();
bool fusion_common_params_to_map(int argc, char ** argv, fusion_model_example ex, std::map<fusion_common_arg, std::string> & out_map);
void fusion_common_params_add_preset_options(std::vector<fusion_common_arg> & args);
fusion_common_params_context fusion_common_params_parser_init(fusion_common_params & params, fusion_model_example ex, void (*print_usage)(int, char **) = nullptr);

// models handler (download/resolve stub)
struct fusion_common_models_handler {
    fusion_common_download_hf_plan plan;
    fusion_common_download_hf_plan plan_spec;
    fusion_common_download_opts opts;
};

fusion_common_models_handler fusion_common_models_handler_init(const fusion_common_params & params, fusion_model_example curr_ex);
bool fusion_common_models_handler_is_preset_repo(const fusion_common_models_handler & handler);
std::string fusion_common_get_default_local_path(const std::string & url);
void fusion_common_models_handler_apply(fusion_common_models_handler & handler, fusion_common_params & params, fusion_common_download_callback * callback = nullptr);

// presets
constexpr const char * FUSION_COMMON_PRESET_DEFAULT_NAME = "default";

struct fusion_common_preset_context;

struct fusion_common_preset {
    std::string name;
    std::map<fusion_common_arg, std::string> options;

    std::vector<std::string> to_args(const std::string & bin_path = "") const;
    std::string to_ini() const;
    void set_option(const fusion_common_preset_context & ctx, const std::string & env, const std::string & value);
    void unset_option(const std::string & env);
    bool get_option(const std::string & env, std::string & value) const;
    void merge(const fusion_common_preset & other);
    void apply_to_params(fusion_common_params & params, const std::set<std::string> & handled_keys = std::set<std::string>()) const;
};

using fusion_common_presets = std::map<std::string, fusion_common_preset>;

struct fusion_common_preset_context {
    fusion_common_params default_params;
    fusion_common_params_context ctx_params;
    std::map<std::string, fusion_common_arg> key_to_opt;

    bool filter_allowed_keys = false;
    std::set<std::string> allowed_keys;
    bool ignore_unknown_keys = false;

    fusion_common_preset_context(fusion_model_example ex);

    fusion_common_presets load_from_ini(const std::filesystem::path & path, fusion_common_preset & global) const;
    fusion_common_presets load_from_cache() const;
    fusion_common_presets load_from_models_dir(const std::string & models_dir) const;
    fusion_common_preset load_from_args(int argc, char ** argv) const;
    fusion_common_presets cascade(const fusion_common_presets & base, const fusion_common_presets & added) const;
    fusion_common_presets cascade(const fusion_common_preset & base, const fusion_common_presets & presets) const;
};
