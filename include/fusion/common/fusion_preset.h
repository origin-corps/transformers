// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/preset.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Arg/params types are the Fusion subset types.
#pragma once

#include "fusion/common/fusion_params.h"
#include "fusion/common/fusion_arg.h"

#include <filesystem>
#include <string>
#include <vector>
#include <map>
#include <set>

//
// INI preset parser and writer
//

constexpr const char * FUSION_PRESET_DEFAULT_NAME = "default";

struct fusion_preset_context;

struct fusion_preset {
    std::string name;

    // options are stored as fusion_arg to string mapping, representing CLI arg and its value
    std::map<fusion_arg, std::string> options;

    // convert preset to CLI argument list
    std::vector<std::string> to_args(const std::string & bin_path = "") const;

    // convert preset to INI format string
    std::string to_ini() const;

    // convert preset to environment-variable mapping: env var name -> value,
    // for every option whose fusion_arg declares an env name (options without
    // an env name are omitted). Later options win on duplicate env names.
    std::map<std::string, std::string> to_env() const;

    // modify preset options where argument is identified by its env variable
    void set_option(const fusion_preset_context & ctx, const std::string & env, const std::string & value);

    // unset option by its env variable
    void unset_option(const std::string & env);

    // get option value by its env variable, return false if not found
    bool get_option(const std::string & env, std::string & value) const;

    // merge another preset into this one, overwriting existing options
    void merge(const fusion_preset & other);

    // apply preset options to fusion_params
    // optionally specify handled_keys to only apply a subset of options (identified by their env), if empty, apply all options
    void apply_to_params(fusion_params & params, const std::set<std::string> & handled_keys = std::set<std::string>()) const;
};

// interface for multiple presets in one file
using fusion_presets = std::map<std::string, fusion_preset>;

// context for loading and editing presets
struct fusion_preset_context {
    fusion_params default_params; // unused for now
    fusion_params_context ctx_params;
    std::map<std::string, fusion_arg> key_to_opt;

    bool filter_allowed_keys = false;
    std::set<std::string> allowed_keys;

    // if true, options unknown to the current example are skipped instead of being an error
    // used for config files shared by all binaries, where each binary only knows a subset of options
    bool ignore_unknown_keys = false;

    // if only_remote_allowed is true, only accept whitelisted keys
    fusion_preset_context(fusion_example ex);

    // load presets from INI file
    fusion_presets load_from_ini(const std::filesystem::path & path, fusion_preset & global) const;

    // generate presets from cached models
    fusion_presets load_from_cache() const;

    // generate presets from local models directory
    // for the directory structure, see "Using multiple models" in server/README.md
    fusion_presets load_from_models_dir(const std::string & models_dir) const;

    // generate one preset from CLI arguments
    fusion_preset load_from_args(int argc, char ** argv) const;

    // cascade multiple presets if exist on both: base < added
    // if preset does not exist in base, it will be added without modification
    fusion_presets cascade(const fusion_presets & base, const fusion_presets & added) const;

    // apply presets over a base preset (same idea as CSS cascading)
    fusion_presets cascade(const fusion_preset & base, const fusion_presets & presets) const;
};
