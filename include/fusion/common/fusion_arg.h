#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/arg.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843. Same registry
// structure and handler shapes, with handlers taking the Fusion params
// subset (fusion_params) and Fusion example enum. The env-var names used
// for preset keys keep their pinned literal spellings (preset/env wire
// compatibility, listed in docs/fusion-common.md).

#include "fusion/common/fusion_download.h"
#include "fusion/common/fusion_params.h"

#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

// pseudo-env variable to identify preset-only arguments
#define FUSION_ARG_PRESET_LOAD_ON_STARTUP    "__PRESET_LOAD_ON_STARTUP"
#define FUSION_ARG_PRESET_STOP_TIMEOUT       "__PRESET_STOP_TIMEOUT"
#define FUSION_ARG_PRESET_DEDUP_CACHE_MODELS "__PRESET_DEDUP_CACHE_MODELS"

fusion_kv_type fusion_parse_kv_cache_type(const std::string & value);

struct fusion_arg {
    std::set<enum fusion_example> examples = {FUSION_EXAMPLE_COMMON};
    std::set<enum fusion_example> excludes = {};
    std::vector<const char *> args;
    std::vector<const char *> args_neg;  // for negated args like --no-xxx
    const char * value_hint   = nullptr; // help text or example for arg value
    const char * value_hint_2 = nullptr; // for second arg value
    const char * env          = nullptr;
    std::string help;
    bool is_sampling    = false;
    bool is_spec        = false;
    bool is_preset_only = false;
    void (*handler_void)   (fusion_params & params)                                        = nullptr;
    void (*handler_string) (fusion_params & params, const std::string &)                   = nullptr;
    void (*handler_str_str)(fusion_params & params, const std::string &, const std::string &) = nullptr;
    void (*handler_int)    (fusion_params & params, int)                                   = nullptr;
    void (*handler_bool)   (fusion_params & params, bool)                                  = nullptr;

    fusion_arg() = default;

    fusion_arg(
        const std::initializer_list<const char *> & args,
        const char * value_hint,
        const std::string & help,
        void (*handler)(fusion_params & params, const std::string &)
    ) : args(args), value_hint(value_hint), help(help), handler_string(handler) {}

    fusion_arg(
        const std::initializer_list<const char *> & args,
        const char * value_hint,
        const std::string & help,
        void (*handler)(fusion_params & params, int)
    ) : args(args), value_hint(value_hint), help(help), handler_int(handler) {}

    fusion_arg(
        const std::initializer_list<const char *> & args,
        const std::string & help,
        void (*handler)(fusion_params & params)
    ) : args(args), help(help), handler_void(handler) {}

    fusion_arg(
        const std::initializer_list<const char *> & args,
        const std::initializer_list<const char *> & args_neg,
        const std::string & help,
        void (*handler)(fusion_params & params, bool)
    ) : args(args), args_neg(args_neg), help(help), handler_bool(handler) {}

    fusion_arg(
        const std::initializer_list<const char *> & args,
        const char * value_hint,
        const char * value_hint_2,
        const std::string & help,
        void (*handler)(fusion_params & params, const std::string &, const std::string &)
    ) : args(args), value_hint(value_hint), value_hint_2(value_hint_2), help(help), handler_str_str(handler) {}

    fusion_arg & set_examples(std::initializer_list<enum fusion_example> examples);
    fusion_arg & set_excludes(std::initializer_list<enum fusion_example> excludes);
    fusion_arg & set_env(const char * env);
    fusion_arg & set_sampling();
    fusion_arg & set_spec();
    fusion_arg & set_preset_only();
    bool in_example(enum fusion_example ex);
    bool is_exclude(enum fusion_example ex);
    bool get_value_from_env(std::string & output) const;
    bool has_value_from_env() const;
    std::string to_string() const;

    bool operator<(const fusion_arg & other) const {
        if (args.empty() || other.args.empty()) {
            return false;
        }
        return strcmp(args[0], other.args[0]) < 0;
    }
    bool operator==(const fusion_arg & other) const {
        if (args.empty() || other.args.empty()) {
            return false;
        }
        return strcmp(args[0], other.args[0]) == 0;
    }

    std::vector<std::string> get_args() const;
    std::vector<std::string> get_env() const;
};

namespace fusion_arg_utils {
    bool is_truthy(const std::string & value);
    bool is_falsey(const std::string & value);
    bool is_autoy(const std::string & value);
}

struct fusion_params_context {
    enum fusion_example ex = FUSION_EXAMPLE_COMMON;
    fusion_params & params;
    std::vector<fusion_arg> options;
    void (*print_usage)(int, char **) = nullptr;
    fusion_params_context(fusion_params & params) : params(params) {}
};

bool fusion_params_parse(int argc, char ** argv, fusion_params & params, fusion_example ex, void (*print_usage)(int, char **) = nullptr);

void fusion_print_available_devices();

bool fusion_params_to_map(int argc, char ** argv, fusion_example ex, std::map<fusion_arg, std::string> & out_map);

void fusion_params_add_preset_options(std::vector<fusion_arg> & args);

struct fusion_models_handler {
    fusion_download_hf_plan plan;
    fusion_download_hf_plan plan_spec;
    fusion_download_opts    opts;
};

fusion_models_handler fusion_models_handler_init(const fusion_params & params, fusion_example curr_ex);

bool fusion_models_handler_is_preset_repo(const fusion_models_handler & handler);

std::string fusion_get_default_local_path(const std::string & url);

void fusion_models_handler_apply(fusion_models_handler & handler, fusion_params & params, fusion_download_callback * callback = nullptr);

fusion_params_context fusion_params_parser_init(fusion_params & params, fusion_example ex, void (*print_usage)(int, char **) = nullptr);
