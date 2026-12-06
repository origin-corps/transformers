// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/arg.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Carries the arg registry (fusion_arg/fusion_arg_utils), the parse/to_map
// drivers, system-config loading, the models handler (HF/URL/docker model
// resolution over fusion-download) and a curated subset of the option
// registrations actually used by the server/tools slices. The full pinned
// option list (per-tool groups: bench/finetune/imatrix/passkey/tts/...)
/// is deferred with those tools; every registration below is real and
// bound to the fusion_params subset. Env/preset key literals keep their
// pinned spellings (wire compatibility, see docs/fusion-common.md).
// OPT-1 (optimization pass 1): parse builds one unordered_map from arg
// spelling to option once per parse instead of linear scans per token.

#include "fusion/common/fusion_arg.h"

#include "fusion_build_info.h"
#include "fusion/common/fusion_chat.h"
#include "fusion/common/fusion_common.h"
#include "fusion/common/fusion_http.h"
#include "fusion/common/fusion_log.h"
#include "fusion/common/fusion_preset.h"
#include "fusion/common/fusion_sampler.h"
#include "fusion/common/fusion_schema_grammar.h"
#include "fusion/common/fusion_speculative.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

using namespace fusion_arg_utils;

static const std::initializer_list<enum fusion_example> mmproj_examples = {
    FUSION_EXAMPLE_MTMD,
    FUSION_EXAMPLE_SERVER,
    FUSION_EXAMPLE_CLI,
    FUSION_EXAMPLE_TTS,
};

static std::string fusion_read_file(const std::string & fname) {
    std::ifstream file(fname);
    if (!file) {
        throw std::runtime_error(string_format("error: failed to open file '%s'\n", fname.c_str()));
    }
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();
    return content;
}

//
// fusion_arg methods
//

fusion_arg & fusion_arg::set_examples(std::initializer_list<enum fusion_example> examples) {
    this->examples = examples;
    return *this;
}

fusion_arg & fusion_arg::set_excludes(std::initializer_list<enum fusion_example> excludes) {
    this->excludes = excludes;
    return *this;
}

fusion_arg & fusion_arg::set_env(const char * env) {
    this->env = env;
    return *this;
}

fusion_arg & fusion_arg::set_sampling() {
    is_sampling = true;
    return *this;
}

fusion_arg & fusion_arg::set_spec() {
    is_spec = true;
    return *this;
}

fusion_arg & fusion_arg::set_preset_only() {
    is_preset_only = true;
    return *this;
}

bool fusion_arg::in_example(enum fusion_example ex) {
    return examples.find(ex) != examples.end();
}

bool fusion_arg::is_exclude(enum fusion_example ex) {
    return excludes.find(ex) != excludes.end();
}

bool fusion_arg::get_value_from_env(std::string & output) const {
    if (env == nullptr) return false;
    if (!args_neg.empty()) {
        // for compatibility, we need to check the negated env form as well
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        char * neg_value = std::getenv(neg_env.c_str());
        if (neg_value) {
            output = "0"; // falsey
            return true;
        }
    }
    char * value = std::getenv(env);
    if (value) {
        output = value;
        return true;
    }
    return false;
}

bool fusion_arg::has_value_from_env() const {
    if (env != nullptr && !args_neg.empty()) {
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        if (std::getenv(neg_env.c_str())) {
            return true;
        }
    }
    return env != nullptr && std::getenv(env);
}

static std::vector<std::string> break_str_into_lines(std::string input, size_t max_char_per_line) {
    std::vector<std::string> result;
    std::istringstream iss(input);
    std::string line;
    auto add_line = [&](const std::string & l) {
        if (l.length() <= max_char_per_line) {
            result.push_back(l);
        } else {
            std::istringstream line_stream(l);
            std::string word, current_line;
            while (line_stream >> word) {
                if (current_line.length() + !current_line.empty() + word.length() > max_char_per_line) {
                    if (!current_line.empty()) result.push_back(current_line);
                    current_line = word;
                } else {
                    current_line += (!current_line.empty() ? " " : "") + word;
                }
            }
            if (!current_line.empty()) result.push_back(current_line);
        }
    };
    while (std::getline(iss, line)) {
        add_line(line);
    }
    return result;
}

std::string fusion_arg::to_string() const {
    const static int n_leading_spaces = 40;
    const static int n_char_per_line_help = 70;
    std::string leading_spaces(n_leading_spaces, ' ');

    std::ostringstream ss;
    auto all_args = get_args();
    for (const auto & arg : all_args) {
        if (arg == all_args.front()) {
            if (all_args.size() == 1) {
                ss << arg;
            } else {
                auto tmp = std::string(arg) + ", ";
                auto spaces = std::string(std::max(0, 7 - (int) tmp.size()), ' ');
                ss << tmp << spaces;
            }
        } else {
            ss << arg << (arg != all_args.back() ? ", " : "");
        }
    }
    if (value_hint) ss << " " << value_hint;
    if (value_hint_2) ss << " " << value_hint_2;
    if (ss.tellp() > n_leading_spaces - 3) {
        ss << "\n" << leading_spaces;
    } else {
        ss << std::string(leading_spaces.size() - (size_t) ss.tellp(), ' ');
    }
    const auto help_lines = break_str_into_lines(help, n_char_per_line_help);
    for (const auto & line : help_lines) {
        ss << (&line == &help_lines.front() ? "" : leading_spaces) << line << "\n";
    }
    return ss.str();
}

std::vector<std::string> fusion_arg::get_args() const {
    std::vector<std::string> result;
    for (const auto & arg : args) {
        result.push_back(std::string(arg));
    }
    for (const auto & arg : args_neg) {
        result.push_back(std::string(arg));
    }
    return result;
}

std::vector<std::string> fusion_arg::get_env() const {
    std::vector<std::string> result;
    if (env) {
        result.push_back(std::string(env));
    }
    if (!args_neg.empty() && env) {
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        result.push_back(neg_env);
    }
    return result;
}

bool fusion_arg_utils::is_truthy(const std::string & value) {
    return value == "on" || value == "enabled" || value == "true" || value == "1";
}

bool fusion_arg_utils::is_falsey(const std::string & value) {
    return value == "off" || value == "disabled" || value == "false" || value == "0";
}

bool fusion_arg_utils::is_autoy(const std::string & value) {
    return value == "auto" || value == "-1";
}

static bool parse_bool_value(const std::string & value) {
    if (is_truthy(value)) {
        return true;
    } else if (is_falsey(value)) {
        return false;
    } else {
        throw std::invalid_argument("invalid boolean value");
    }
}

//
// KV cache type parsing
//

static const std::vector<std::pair<const char *, fusion_kv_type>> kv_cache_types = {
    {"F32",     FUSION_KV_TYPE_F32},
    {"F16",     FUSION_KV_TYPE_F16},
    {"BF16",    FUSION_KV_TYPE_BF16},
    {"F8_E4M3", FUSION_KV_TYPE_F8_E4M3},
    {"Q8_0",    FUSION_KV_TYPE_Q8_0},
    {"Q4_0",    FUSION_KV_TYPE_Q4_0},
    {"Q4_1",    FUSION_KV_TYPE_Q4_1},
    {"IQ4_NL",  FUSION_KV_TYPE_IQ4_NL},
    {"Q5_0",    FUSION_KV_TYPE_Q5_0},
    {"Q5_1",    FUSION_KV_TYPE_Q5_1},
};

fusion_kv_type fusion_parse_kv_cache_type(const std::string & s) {
    for (const auto & [name, type] : kv_cache_types) {
        if (s == name) {
            return type;
        }
    }
    return FUSION_KV_TYPE_COUNT;
}

static fusion_kv_type kv_cache_type_from_str(const std::string & s) {
    const fusion_kv_type type = fusion_parse_kv_cache_type(s);
    if (type == FUSION_KV_TYPE_COUNT) {
        throw std::runtime_error("Unsupported cache type: " + s);
    }
    return type;
}

static std::string get_all_kv_cache_types() {
    std::ostringstream msg;
    for (size_t i = 0; i < kv_cache_types.size(); ++i) {
        msg << kv_cache_types[i].first << (i + 1 == kv_cache_types.size() ? "" : ", ");
    }
    return msg.str();
}

//
// fusion_models_handler
//

std::string fusion_get_default_local_path(const std::string & url) {
    auto f = string_split<std::string>(url, '#').front();
    f = string_split<std::string>(f, '?').front();
    return fs_get_cache_file(string_split<std::string>(f, '/').back()).string();
}

static bool spec_types_is_default(const fusion_params & params) {
    return params.speculative.types == std::vector<enum fusion_speculative_type>{FUSION_SPECULATIVE_TYPE_NONE};
}

fusion_models_handler fusion_models_handler_init(const fusion_params & params, fusion_example curr_ex) {
    fusion_download_hf_plan plan;
    fusion_download_hf_plan plan_spec;
    fusion_download_opts opts;

    auto has_type = [&params](fusion_speculative_type t) {
        return std::find(params.speculative.types.begin(), params.speculative.types.end(), t) != params.speculative.types.end();
    };
    const bool spec_type_draft_mtp     = has_type(FUSION_SPECULATIVE_TYPE_DRAFT_MTP);
    const bool spec_type_draft_dflash  = has_type(FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH);
    const bool spec_type_draft_dflash2 = has_type(FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH2);
    const bool spec_type_draft_lilicorr = has_type(FUSION_SPECULATIVE_TYPE_DRAFT_LILICORR);
    const bool spec_type_draft_eagle3  = has_type(FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3);
    const bool spec_type_draft_dspark  = has_type(FUSION_SPECULATIVE_TYPE_DRAFT_DSPARK);

    bool use_mmproj = false;
    for (const auto & ex : mmproj_examples) {
        if (curr_ex == ex) {
            use_mmproj = true;
            break;
        }
    }
    if (curr_ex == FUSION_EXAMPLE_DOWNLOAD) {
        use_mmproj = true;
    }

    opts.bearer_token    = params.hf_token;
    opts.offline         = params.offline;
    opts.download_mtp    = spec_type_draft_mtp;
    opts.download_eagle3 = spec_type_draft_eagle3;
    opts.download_dflash = spec_type_draft_dflash || spec_type_draft_dflash2 || spec_type_draft_lilicorr;
    opts.download_dspark = spec_type_draft_dspark;
    opts.download_mmproj = use_mmproj && !params.no_mmproj
                        && params.mmproj.path.empty() && params.mmproj.url.empty();

    if (!params.model.hf_repo.empty()) {
        plan = fusion_download_get_hf_plan(params.model, opts);
    }

    if (!params.speculative.draft.mparams.hf_repo.empty()) {
        auto opts_spec = opts;
        if (spec_types_is_default(params)) {
            opts_spec.download_mtp    = true;
            opts_spec.download_dflash = true;
            opts_spec.download_eagle3 = true;
            opts_spec.download_dspark = true;
        }
        plan_spec = fusion_download_get_hf_plan(params.speculative.draft.mparams, opts_spec);
    }

    return fusion_models_handler{plan, plan_spec, opts};
}

bool fusion_models_handler_is_preset_repo(const fusion_models_handler & handler) {
    return !handler.plan.preset.url.empty();
}

static fusion_download_opts download_opts_for_url(const fusion_download_opts & opts, const std::string & url) {
    fusion_download_opts result = opts;
    try {
        const auto hf    = fusion_http_parse_url(fusion_get_model_endpoint());
        const auto parts = fusion_http_parse_url(url);
        if (parts.scheme == hf.scheme &&
            parts.host   == hf.host &&
            parts.port   == hf.port &&
            string_starts_with(result.bearer_token, "hf_")) {
            return result;
        }
    } catch (const std::exception &) {
    }
    result.bearer_token.clear();
    return result;
}

static std::vector<fusion_download_task> build_url_tasks(const fusion_params_model & model, fusion_download_opts opts) {
    opts = download_opts_for_url(opts, model.url);
    auto parts = fusion_download_get_all_parts(model.url);
    std::vector<fusion_download_task> tasks;
    if (parts.size() == 1) {
        fusion_download_task task;
        task.url        = parts[0];
        task.local_path = model.path.empty() ? fusion_get_default_local_path(parts[0]) : model.path;
        task.opts       = opts;
        tasks.push_back(std::move(task));
        return tasks;
    }
    std::string base_dir;
    if (!model.path.empty()) {
        auto pos = model.path.rfind('/');
        base_dir = pos == std::string::npos ? std::string(".") : model.path.substr(0, pos);
    }
    for (const auto & part : parts) {
        fusion_download_task task;
        task.url  = part;
        task.opts = opts;
        std::string local = fusion_get_default_local_path(part);
        if (!base_dir.empty()) {
            auto pos = local.rfind('/');
            std::string name = pos == std::string::npos ? local : local.substr(pos + 1);
            local = base_dir + "/" + name;
        }
        task.local_path = local;
        tasks.push_back(std::move(task));
    }
    return tasks;
}

void fusion_models_handler_apply(fusion_models_handler & handler, fusion_params & params, fusion_download_callback * callback) {
    std::vector<fusion_download_task> tasks;

    auto & plan      = handler.plan;
    auto & plan_spec = handler.plan_spec;

    auto opts = handler.opts;
    opts.callback = callback;

    auto finalize = [callback](const fusion_hf_cache::fusion_hf_file & f) {
        return fusion_hf_cache::finalize_file(f, [callback]() {
            return !(callback && callback->is_cancelled());
        });
    };

    auto handle_url = [&](fusion_params_model & model) {
        if (!model.url.empty()) {
            if (model.path.empty()) {
                model.path = fusion_get_default_local_path(model.url);
            }
        }
    };
    handle_url(params.model);
    handle_url(params.mmproj);
    handle_url(params.speculative.draft.mparams);

    if (!params.model.docker_repo.empty()) {
        params.model.url  = fusion_docker_resolve_model(params.model.docker_repo);
        params.model.path = fusion_get_default_local_path(params.model.url);
    }

    if (!params.model.url.empty()) {
        auto url_tasks = build_url_tasks(params.model, opts);
        if (!url_tasks.empty()) {
            std::string first_path = url_tasks.front().local_path;
            url_tasks.front().on_done = [&params, first_path]() { params.model.path = first_path; };
        }
        for (auto & task : url_tasks) {
            tasks.push_back(std::move(task));
        }
    }
    if (!params.mmproj.url.empty()) {
        fusion_download_task task;
        task.url        = params.mmproj.url;
        task.local_path = params.mmproj.path;
        task.opts       = download_opts_for_url(opts, task.url);
        tasks.push_back(task);
    }
    bool had_spec_url = false;
    if (!params.speculative.draft.mparams.url.empty()) {
        fusion_download_task task;
        task.url        = params.speculative.draft.mparams.url;
        task.local_path = params.speculative.draft.mparams.path;
        task.opts       = download_opts_for_url(opts, task.url);
        tasks.push_back(task);
        had_spec_url = true;
    }

    auto add_tasks = [&opts, &tasks, &finalize](const fusion_hf_cache::fusion_hf_files & model_files,
                                    const fusion_hf_cache::fusion_hf_file & primary,
                                    fusion_params_model & model) {
        for (size_t i = 0; i < model_files.size(); ++i) {
            auto & model_file = model_files[i];
            bool is_primary = (model_file.path == primary.path);
            tasks.emplace_back(model_file, opts, [&, is_primary]() {
                if (is_primary) {
                    model.path = finalize(model_file);
                } else {
                    finalize(model_file);
                }
            });
        }
    };

    if (!params.speculative.draft.mparams.hf_file.empty()) {
        plan_spec.mtp    = {};
        plan_spec.dflash = {};
        plan_spec.eagle3 = {};
        plan_spec.dspark = {};
    }

    if (spec_types_is_default(params)) {
        if (!plan_spec.mtp.local_path.empty()) {
            params.speculative.types = { FUSION_SPECULATIVE_TYPE_DRAFT_MTP };
            plan_spec.dspark = {};
            plan_spec.dflash = {};
            plan_spec.eagle3 = {};
        } else if (!plan_spec.dspark.local_path.empty()) {
            params.speculative.types = { FUSION_SPECULATIVE_TYPE_DRAFT_DSPARK };
            plan_spec.dflash = {};
            plan_spec.eagle3 = {};
        } else if (!plan_spec.dflash.local_path.empty()) {
            params.speculative.types = { FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH };
            plan_spec.eagle3 = {};
        } else if (!plan_spec.eagle3.local_path.empty()) {
            params.speculative.types = { FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3 };
        }
    }

    if (spec_types_is_default(params) && !params.speculative.draft.mparams.path.empty()) {
        const auto types_gguf = fusion_speculative_types_from_gguf(params.speculative.draft.mparams.path);
        if (!types_gguf.empty()) {
            params.speculative.types = types_gguf;
        }
    }

    const bool spec_sidecar_found = !plan_spec.mtp.local_path.empty() ||
                                    !plan_spec.dflash.local_path.empty() ||
                                    !plan_spec.eagle3.local_path.empty() ||
                                    !plan_spec.dspark.local_path.empty();
    auto add_sidecar = [&](const fusion_hf_cache::fusion_hf_file & sidecar, fusion_params_model & model) {
        if (!sidecar.local_path.empty() && !had_spec_url) {
            tasks.emplace_back(sidecar, opts, [&, sidecar]() {
                if (model.path.empty()) {
                    model.path = finalize(sidecar);
                } else {
                    finalize(sidecar);
                }
            });
        }
    };
    add_sidecar(plan_spec.mtp, params.speculative.draft.mparams);
    add_sidecar(plan_spec.dflash, params.speculative.draft.mparams);
    add_sidecar(plan_spec.eagle3, params.speculative.draft.mparams);
    add_sidecar(plan_spec.dspark, params.speculative.draft.mparams);

    if (spec_sidecar_found) {
        had_spec_url = true;
    }

    if (!plan_spec.model_files.empty() && !had_spec_url && !spec_sidecar_found) {
        add_tasks(plan_spec.model_files, plan_spec.primary, params.speculative.draft.mparams);
        had_spec_url = true;
    }

    if (!plan.model_files.empty()) {
        add_tasks(plan.model_files, plan.primary, params.model);
    }
    if (!plan.mmproj.local_path.empty()) {
        tasks.emplace_back(plan.mmproj, opts, [&]() {
            params.mmproj.path = finalize(plan.mmproj);
        });
    }
    auto add_plan_sidecar = [&](const fusion_hf_cache::fusion_hf_file & sidecar, fusion_params_model & model) {
        if (!sidecar.local_path.empty() && !had_spec_url) {
            tasks.emplace_back(sidecar, opts, [&, sidecar]() {
                if (model.path.empty()) {
                    model.path = finalize(sidecar);
                } else {
                    finalize(sidecar);
                }
            });
        }
    };
    add_plan_sidecar(plan.mtp, params.speculative.draft.mparams);
    add_plan_sidecar(plan.dflash, params.speculative.draft.mparams);
    add_plan_sidecar(plan.eagle3, params.speculative.draft.mparams);
    add_plan_sidecar(plan.dspark, params.speculative.draft.mparams);

    if (!plan.preset.local_path.empty()) {
        tasks.emplace_back(plan.preset, opts, [&]() {
            params.models_preset_hf = params.model.hf_repo;
            params.models_preset    = finalize(plan.preset);
            params.model.path.clear();
            params.model.hf_repo.clear();
            params.model.docker_repo.clear();
        });
    }

    if (!params.offline) {
        std::unordered_map<std::string, fusion_download_task *> unique_tasks;
        for (auto & task : tasks) {
            auto it = unique_tasks.find(task.local_path);
            if (it == unique_tasks.end()) {
                unique_tasks[task.local_path] = &task;
            }
        }
        std::vector<fusion_download_task> unique_tasks_vec;
        for (auto & pair : unique_tasks) {
            FUSION_LOG_DBG("download task: %s -> %s\n", pair.second->url.c_str(), pair.second->local_path.c_str());
            unique_tasks_vec.push_back(*pair.second);
        }
        fusion_download_run_tasks(unique_tasks_vec);
    }

    for (const auto & task : tasks) {
        if (task.on_done) {
            task.on_done();
        }
    }
}

//
// system config + parse drivers
//

static void fusion_params_apply_system_config(fusion_params & params, fusion_example ex) {
    std::vector<std::filesystem::path> paths;

#if defined(_WIN32)
    const std::filesystem::path program_data = fusion_get_env("PROGRAMDATA");
    if (!program_data.empty()) {
        paths.push_back(program_data / "transformers-fusion" / "config.ini");
    }
#else
    paths.push_back("/etc/transformers-fusion/config.ini");
#endif

    try {
        paths.push_back(fs_get_config_directory() / "config.ini");
    } catch (const std::exception & e) {
        FUSION_LOG_DBG("cannot read user-level config file, skipping: %s\n", e.what());
    }

    std::vector<std::filesystem::path> found;
    for (const auto & path : paths) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) {
            found.push_back(path);
        }
    }
    if (found.empty()) {
        return;
    }

    fusion_preset_context ctx(ex);
    ctx.ignore_unknown_keys = true;
    for (const auto & path : found) {
        FUSION_LOG_INF("using config file: %s\n", path.string().c_str());
        fusion_preset global;
        fusion_presets presets = ctx.load_from_ini(path, global);
        global.apply_to_params(params);
        auto it = presets.find(FUSION_PRESET_DEFAULT_NAME);
        if (it != presets.end()) {
            it->second.apply_to_params(params);
        }
    }
}

static bool fusion_params_parse_ex(int argc, char ** argv, fusion_params_context & ctx_arg) {
    fusion_params & params = ctx_arg.params;

    fusion_log_set_verbosity_thold(params.verbosity);

    fusion_params_apply_system_config(params, ctx_arg.ex);

    std::unordered_map<std::string, std::pair<fusion_arg *, bool>> arg_to_options;
    for (auto & opt : ctx_arg.options) {
        for (const auto & arg : opt.args) {
            arg_to_options[arg] = {&opt, true};
        }
        for (const auto & arg : opt.args_neg) {
            arg_to_options[arg] = {&opt, false};
        }
    }

    for (auto & opt : ctx_arg.options) {
        std::string value;
        if (opt.get_value_from_env(value)) {
            try {
                if (opt.handler_void && is_truthy(value)) {
                    opt.handler_void(params);
                }
                if (opt.handler_int) {
                    opt.handler_int(params, std::stoi(value));
                }
                if (opt.handler_bool) {
                    opt.handler_bool(params, parse_bool_value(value));
                }
                if (opt.handler_string) {
                    opt.handler_string(params, value);
                    continue;
                }
            } catch (std::exception & e) {
                throw std::invalid_argument(string_format(
                    "error while handling environment variable \"%s\": %s\n\n", opt.env, e.what()));
            }
        }
    }

    auto check_arg = [&](int i) {
        if (i+1 >= argc) {
            throw std::invalid_argument("expected value for argument");
        }
    };

    auto parse_cli_args = [&]() {
        std::set<std::string> seen_args;
        for (int i = 1; i < argc; i++) {
            const std::string arg_prefix = "--";
            std::string arg = argv[i];
            if (arg.compare(0, arg_prefix.size(), arg_prefix) == 0) {
                std::replace(arg.begin(), arg.end(), '_', '-');
            }
            if (arg_to_options.find(arg) == arg_to_options.end()) {
                throw std::invalid_argument(string_format("error: invalid argument: %s", arg.c_str()));
            }
            if (!seen_args.insert(arg).second) {
                const bool skip = (arg == "--spec-type");
                if (!skip) {
                    FUSION_LOG_WRN("DEPRECATED: argument '%s' specified multiple times, use comma-separated values instead (only last value will be used)\n", arg.c_str());
                }
            }
            auto & tmp = arg_to_options[arg];
            auto opt = *tmp.first;
            bool is_positive = tmp.second;
            if (opt.has_value_from_env()) {
                fprintf(stderr, "warn: %s environment variable is set, but will be overwritten by command line argument %s\n", opt.env, arg.c_str());
            }
            try {
                if (opt.handler_void) {
                    opt.handler_void(params);
                    continue;
                }
                if (opt.handler_bool) {
                    opt.handler_bool(params, is_positive);
                    continue;
                }
                check_arg(i);
                std::string val = argv[++i];
                if (opt.handler_int) {
                    opt.handler_int(params, std::stoi(val));
                    continue;
                }
                if (opt.handler_string) {
                    opt.handler_string(params, val);
                    continue;
                }
                check_arg(i);
                std::string val2 = argv[++i];
                if (opt.handler_str_str) {
                    opt.handler_str_str(params, val, val2);
                    continue;
                }
            } catch (std::exception & e) {
                throw std::invalid_argument(string_format(
                    "error while handling argument \"%s\": %s\n\n"
                    "usage:\n%s\n\nto show complete usage, run with -h",
                    arg.c_str(), e.what(), opt.to_string().c_str()));
            }
        }
    };

    parse_cli_args();

    postprocess_cpu_params(params.cpuparams,       nullptr);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);
    postprocess_cpu_params(params.speculative.draft.cpuparams,       &params.cpuparams);
    postprocess_cpu_params(params.speculative.draft.cpuparams_batch, &params.cpuparams_batch);

    if (params.mmproj_use_gpu && params.mmproj_device == nullptr && !params.devices.empty()) {
        params.mmproj_device = params.devices.front();
        params.mmproj_use_gpu = params.mmproj_device != nullptr;
    }

    if (params.prompt_cache_all && (params.interactive || params.interactive_first)) {
        throw std::invalid_argument("error: --prompt-cache-all not supported in interactive mode yet\n");
    }

    if (params.sampling.ignore_eos && !fusion_grammar_value(params.sampling.grammar).empty()) {
        throw std::invalid_argument("error: --ignore-eos is not supported with --grammar or --json-schema\n");
    }

    const bool skip_model_download =
        ctx_arg.ex == FUSION_EXAMPLE_SERVER ||
        ctx_arg.ex == FUSION_EXAMPLE_DOWNLOAD ||
        ctx_arg.ex == FUSION_EXAMPLE_EXPORT_GRAPH_OPS;

    if (!skip_model_download) {
        fusion_models_handler handler = fusion_models_handler_init(params, ctx_arg.ex);
        fusion_models_handler_apply(handler, params);

        bool can_skip_model = params.usage || params.completion || !params.server_base.empty();
        if (!can_skip_model && params.model.path.empty()) {
            throw std::invalid_argument("error: --model or -hf is required\n");
        }
    }

    if (params.escape) {
        string_process_escapes(params.prompt);
        string_process_escapes(params.input_prefix);
        string_process_escapes(params.input_suffix);
        for (auto & antiprompt : params.antiprompt) {
            string_process_escapes(antiprompt);
        }
        for (auto & seq_breaker : params.sampling.dry_sequence_breakers) {
            string_process_escapes(seq_breaker);
        }
    }

    if (!params.kv_overrides.empty()) {
        params.kv_overrides.emplace_back();
    }

    const bool mcp_enabled = !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty();
    if ((!params.server_tools.empty() || mcp_enabled || params.ui_mcp_proxy) && !params.cors_origins_explicit) {
        FUSION_LOG_WRN("server tools, MCP servers or MCP proxy are enabled, using localhost as default CORS origin (change via --cors-origins)\n");
        params.cors_origins = "localhost";
    }

    if (!params.chat_template.empty() && !fusion_chat_verify_template(params.chat_template, params.use_jinja)) {
        throw std::runtime_error(string_format(
            "error: the supplied chat template is not supported: %s%s\n",
            params.chat_template.c_str(),
            params.use_jinja ? "" : "\nnote: started without --jinja, only Jinja templates are supported in this build"
        ));
    }

    if (!params.default_template_kwargs.count("preserve_reasoning")) {
        params.default_template_kwargs["preserve_reasoning"] = "true";
    }

    return true;
}

static void fusion_params_print_usage(fusion_params_context & ctx_arg) {
    auto print_options = [](std::vector<fusion_arg *> & options) {
        for (fusion_arg * opt : options) {
            printf("%s", opt->to_string().c_str());
        }
    };
    std::vector<fusion_arg *> common_options;
    std::vector<fusion_arg *> sampling_options;
    std::vector<fusion_arg *> spec_options;
    std::vector<fusion_arg *> specific_options;
    for (auto & opt : ctx_arg.options) {
        if (opt.is_sampling) {
            sampling_options.push_back(&opt);
        } else if (opt.is_spec) {
            spec_options.push_back(&opt);
        } else if (opt.in_example(ctx_arg.ex)) {
            specific_options.push_back(&opt);
        } else {
            common_options.push_back(&opt);
        }
    }
    bool first = true;
    auto print_section = [&](const char * header, std::vector<fusion_arg *> & options) {
        if (options.empty()) {
            return;
        }
        printf("%s----- %s -----\n\n", first ? "" : "\n\n", header);
        first = false;
        print_options(options);
    };
    print_section("common params",           common_options);
    print_section("sampling params",         sampling_options);
    print_section("speculative params",      spec_options);
    print_section("example-specific params", specific_options);
}

void fusion_print_available_devices() {
    FUSION_LOG_WRN("%s: device enumeration is owned by the core slice in this build\n", __func__);
}

bool fusion_params_to_map(int argc, char ** argv, fusion_example ex, std::map<fusion_arg, std::string> & out_map) {
    fusion_params dummy_params;
    fusion_params_context ctx_arg = fusion_params_parser_init(dummy_params, ex, nullptr);

    std::unordered_map<std::string, fusion_arg *> arg_to_options;
    for (auto & opt : ctx_arg.options) {
        for (const auto & arg : opt.args) {
            arg_to_options[arg] = &opt;
        }
        for (const auto & arg : opt.args_neg) {
            arg_to_options[arg] = &opt;
        }
    }

    auto check_arg = [&](int i) {
        if (i+1 >= argc) {
            throw std::invalid_argument("expected value for argument");
        }
    };

    std::set<std::string> seen_args;
    for (int i = 1; i < argc; i++) {
        const std::string arg_prefix = "--";
        std::string arg = argv[i];
        if (arg.compare(0, arg_prefix.size(), arg_prefix) == 0) {
            std::replace(arg.begin(), arg.end(), '_', '-');
        }
        if (arg_to_options.find(arg) == arg_to_options.end()) {
            throw std::invalid_argument(string_format("error: invalid argument: %s", arg.c_str()));
        }
        if (!seen_args.insert(arg).second) {
            const bool skip = (arg == "--spec-type");
            if (!skip) {
                FUSION_LOG_WRN("DEPRECATED: argument '%s' specified multiple times, use comma-separated values instead (only last value will be used)\n", arg.c_str());
            }
        }
        auto opt = *arg_to_options[arg];
        std::string val;
        if (opt.value_hint == nullptr && opt.value_hint_2 == nullptr) {
            bool is_neg = std::find(opt.args_neg.begin(), opt.args_neg.end(), arg) != opt.args_neg.end();
            val = is_neg ? "0" : "1";
        }
        if (opt.value_hint != nullptr) {
            check_arg(i);
            val = argv[++i];
        }
        if (opt.value_hint_2 != nullptr) {
            throw std::invalid_argument("error: argument with 2 values is not yet supported\n");
        }
        out_map[opt] = val;
    }

    return true;
}

bool fusion_params_parse(int argc, char ** argv, fusion_params & params, fusion_example ex, void (*print_usage)(int, char **)) {
    auto ctx_arg = fusion_params_parser_init(params, ex, print_usage);
    const fusion_params params_org = ctx_arg.params;

    try {
        if (!fusion_params_parse_ex(argc, argv, ctx_arg)) {
            ctx_arg.params = params_org;
            return false;
        }
        if (ctx_arg.params.usage) {
            fusion_params_print_usage(ctx_arg);
            if (ctx_arg.print_usage) {
                ctx_arg.print_usage(argc, argv);
            }
            fusion_log_flush(fusion_log_main());
            exit(0);
        }
        if (ctx_arg.params.completion) {
            printf("usage: %s [options]\n", argc > 0 ? argv[0] : "fusion");
            for (auto & opt : ctx_arg.options) {
                for (const char * a : opt.args) {
                    printf("%s ", a);
                }
            }
            printf("\n");
            exit(0);
        }
    } catch (const std::invalid_argument & ex) {
        fprintf(stderr, "%s\n", ex.what());
        ctx_arg.params = params_org;
        return false;
    } catch (std::exception & ex) {
        fprintf(stderr, "%s\n", ex.what());
        exit(1);
    }

    return true;
}

void fusion_params_add_preset_options(std::vector<fusion_arg> & args) {
    args.push_back(fusion_arg(
        {"load-on-startup"}, "NAME",
        "in server router mode, autoload this model on startup",
        [](fusion_params &, const std::string &) { /* unused */ }
    ).set_env(FUSION_ARG_PRESET_LOAD_ON_STARTUP).set_preset_only());

    args.push_back(fusion_arg(
        {"stop-timeout"}, "SECONDS",
        "in server router mode, force-kill model instance after this many seconds of graceful shutdown",
        [](fusion_params &, int) { /* unused */ }
    ).set_env(FUSION_ARG_PRESET_STOP_TIMEOUT).set_preset_only());

    args.push_back(fusion_arg(
        {"dedup-cache-models"}, "0|1",
        "in server router mode, hide a cached model from the model list when this preset resolves to the same model file",
        [](fusion_params &, const std::string &) { /* unused */ }
    ).set_env(FUSION_ARG_PRESET_DEDUP_CACHE_MODELS).set_preset_only());
}

//
// parser_init: curated server/tools subset
//

fusion_params_context fusion_params_parser_init(fusion_params & params, fusion_example ex, void (*print_usage)(int, char **)) {
    if (ex == FUSION_EXAMPLE_COMPLETION) {
        params.use_jinja = false;
    } else if (ex == FUSION_EXAMPLE_MTMD) {
        params.use_jinja = false;
        params.sampling.temp = 0.2;
    } else if (ex == FUSION_EXAMPLE_SERVER) {
        params.n_parallel = -1;
    } else if (ex == FUSION_EXAMPLE_TOKENIZE) {
        params.tokenize_stdin = false;
    }

    params.use_color = tty_can_use_colors();

    fusion_params_context ctx_arg(params);
    ctx_arg.print_usage = print_usage;
    ctx_arg.ex          = ex;

    std::string sampler_type_chars;
    std::string sampler_type_names;
    for (const auto & sampler : params.sampling.samplers) {
        sampler_type_chars += fusion_sampler_type_to_chr(sampler);
        sampler_type_names += fusion_sampler_type_to_str(sampler) + ";";
    }
    if (!sampler_type_names.empty()) {
        sampler_type_names.pop_back();
    }

    auto add_opt = [&](fusion_arg arg) {
        const bool inherit_common = ex != FUSION_EXAMPLE_DOWNLOAD;
        if ((arg.in_example(ex) || (inherit_common && arg.in_example(FUSION_EXAMPLE_COMMON))) && !arg.is_exclude(ex)) {
            ctx_arg.options.push_back(std::move(arg));
        }
    };

    add_opt(fusion_arg(
        {"-h", "--help", "--usage"},
        "print usage and exit",
        [](fusion_params & params) {
            params.usage = true;
        }
    ).set_examples({FUSION_EXAMPLE_COMMON, FUSION_EXAMPLE_DOWNLOAD}));

    add_opt(fusion_arg(
        {"--version"},
        "show version and build info",
        [](fusion_params &) {
            fusion_print_build_info("transformers-fusion");
            exit(0);
        }
    ));

    add_opt(fusion_arg(
        {"-cl", "--cache-list"},
        "show list of models in cache",
        [](fusion_params &) {
            auto models = fusion_list_cached_models();
            printf("number of models in cache: %zu\n", models.size());
            for (size_t i = 0; i < models.size(); i++) {
                printf("%4zu. %s\n", i + 1, models[i].to_string().c_str());
            }
            exit(0);
        }
    ));

    add_opt(fusion_arg(
        {"--completion-bash"},
        "print source-able bash completion script",
        [](fusion_params & params) {
            params.completion = true;
        }
    ));

    add_opt(fusion_arg(
        {"-m", "--model"}, "FNAME",
        string_format("model path (default: %s)", params.model.path.c_str()),
        [](fusion_params & params, const std::string & value) {
            params.model.path = value;
        }
    ).set_examples({FUSION_EXAMPLE_COMMON, FUSION_EXAMPLE_EXPORT_LORA, FUSION_EXAMPLE_DOWNLOAD, FUSION_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_MODEL"));

    add_opt(fusion_arg(
        {"--model-url"}, "URL",
        "model url to download (not to be used with -hf)",
        [](fusion_params & params, const std::string & value) {
            params.model.url = value;
        }
    ).set_examples({FUSION_EXAMPLE_COMMON, FUSION_EXAMPLE_DOWNLOAD, FUSION_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_MODEL_URL"));

    add_opt(fusion_arg(
        {"-hf", "--hf-repo"}, "REPO[:TAG]",
        "Hugging Face repo id or repo with tag to download, snapshot folder (default: unlocked)",
        [](fusion_params & params, const std::string & value) {
            auto [repo, tag] = fusion_download_split_repo_tag(value);
            params.model.hf_repo = repo;
            params.model.hf_file = tag;
        }
    ).set_examples({FUSION_EXAMPLE_COMMON, FUSION_EXAMPLE_DOWNLOAD, FUSION_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_HF_REPO"));

    add_opt(fusion_arg(
        {"-hfd", "--hf-draft-repo"}, "REPO[:TAG]",
        "speculative draft model Hugging Face repo id or repo with tag",
        [](fusion_params & params, const std::string & value) {
            auto [repo, tag] = fusion_download_split_repo_tag(value);
            params.speculative.draft.mparams.hf_repo = repo;
            params.speculative.draft.mparams.hf_file = tag;
        }
    ).set_examples({FUSION_EXAMPLE_COMMON}).set_spec().set_env("LLAMA_ARG_HF_DRAFT_REPO"));

    add_opt(fusion_arg(
        {"--docker-repo"}, "REPO[:TAG]",
        "Docker repo id or repo with tag to download",
        [](fusion_params & params, const std::string & value) {
            params.model.docker_repo = value;
        }
    ).set_env("LLAMA_ARG_DOCKER_REPO"));

    add_opt(fusion_arg(
        {"-mm", "--mmproj"}, "FNAME",
        "path to a multimodal projector file",
        [](fusion_params & params, const std::string & value) {
            params.mmproj.path = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ"));

    add_opt(fusion_arg(
        {"--host"}, "HOST",
        string_format("ip address to listen (default: %s)", params.hostnames.empty() ? "" : params.hostnames[0].c_str()),
        [](fusion_params & params, const std::string & value) {
            params.hostnames = {value};
        }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_HOST"));

    add_opt(fusion_arg(
        {"--port"}, "PORT",
        string_format("server listens on this network port (default: %d)", params.port),
        [](fusion_params & params, const std::string & value) {
            params.port = std::stoi(value);
        }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_PORT"));

    add_opt(fusion_arg(
        {"--api-prefix"}, "PREFIX",
        "base path name for the API, e.g. serving the API under /api/",
        [](fusion_params & params, const std::string & value) {
            params.api_prefix = value;
        }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_API_PREFIX"));

    add_opt(fusion_arg(
        {"--models-dir"}, "PATH",
        "directory containing models for the router server",
        [](fusion_params & params, const std::string & value) {
            params.models_dir = value;
        }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_DIR"));

    add_opt(fusion_arg(
        {"--models-preset"}, "PATH",
        "directory containing model presets for the router server",
        [](fusion_params & params, const std::string & value) {
            params.models_preset = value;
        }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_PRESET"));

    add_opt(fusion_arg(
        {"--models-max"}, "N",
        string_format("maximum number of models to load simultaneously (default: %d)", params.models_max),
        [](fusion_params & params, const std::string & value) {
            params.models_max = std::stoi(value);
        }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_MAX"));

    add_opt(fusion_arg(
        {"--models-memory-margin"}, "N",
        "MiB of device memory to keep free when loading models",
        [](fusion_params & params, const std::string & value) {
            params.models_memory_margin = std::stoi(value);
        }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_MEMORY_MARGIN"));

    add_opt(fusion_arg(
        {"--models-autoload", "--no-models-autoload"}, {},
        "autoload models when requested via the router server (default: enabled)",
        [](fusion_params & params, bool value) { params.models_autoload = value; }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_AUTOLOAD"));

    add_opt(fusion_arg(
        {"-c", "--ctx-size"}, "N",
        string_format("size of the prompt context (default: %d, 0 = loaded from model)", params.n_ctx),
        [](fusion_params & params, const std::string & value) {
            params.n_ctx = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_CTX_SIZE"));

    add_opt(fusion_arg(
        {"-n", "--predict", "--n-predict"}, "N",
        string_format("number of tokens to predict (default: %d, -1 = infinity)", params.n_predict),
        [](fusion_params & params, const std::string & value) {
            params.n_predict = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_N_PREDICT"));

    add_opt(fusion_arg(
        {"--batch-size", "-b"}, "N",
        string_format("logical batch size for prompt processing (default: %d)", params.n_batch),
        [](fusion_params & params, const std::string & value) {
            params.n_batch = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_BATCH"));

    add_opt(fusion_arg(
        {"--ubatch-size", "-ub"}, "N",
        string_format("physical batch size for prompt processing (default: %d)", params.n_ubatch),
        [](fusion_params & params, const std::string & value) {
            params.n_ubatch = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_UBATCH"));

    add_opt(fusion_arg(
        {"-np", "--parallel"}, "N",
        string_format("number of parallel sequences to decode (default: %d)", params.n_parallel),
        [](fusion_params & params, const std::string & value) {
            params.n_parallel = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_N_PARALLEL"));

    add_opt(fusion_arg(
        {"-t", "--threads"}, "N",
        string_format("number of threads to use during computation (default: %d)", params.cpuparams.n_threads),
        [](fusion_params & params, const std::string & value) {
            params.cpuparams.n_threads = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_THREADS"));

    add_opt(fusion_arg(
        {"-tb", "--threads-batch"}, "N",
        "number of threads to use during batch processing",
        [](fusion_params & params, const std::string & value) {
            params.cpuparams_batch.n_threads = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_THREADS_BATCH"));

    add_opt(fusion_arg(
        {"-ngl", "--n-gpu-layers", "--gpu-layers"}, "N",
        string_format("number of layers to store in VRAM (default: %d, -1 = auto, <= -2 = all)", params.n_gpu_layers),
        [](fusion_params & params, const std::string & value) {
            params.n_gpu_layers = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_N_GPU_LAYERS"));

    add_opt(fusion_arg(
        {"--main-gpu"}, "INDEX",
        string_format("the GPU to use for the main model (default: %d)", params.main_gpu),
        [](fusion_params & params, const std::string & value) {
            params.main_gpu = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_MAIN_GPU"));

    add_opt(fusion_arg(
        {"--split-mode"}, "none|layer|row|tensor",
        string_format("how to split the model across GPUs (default: %d)", (int) params.split_mode),
        [](fusion_params & params, const std::string & value) {
            if (value == "none")       { params.split_mode = FUSION_SPLIT_MODE_NONE; }
            else if (value == "layer") { params.split_mode = FUSION_SPLIT_MODE_LAYER; }
            else if (value == "row")   { params.split_mode = FUSION_SPLIT_MODE_ROW; }
            else if (value == "tensor")  { params.split_mode = FUSION_SPLIT_MODE_TENSOR; }
            else { throw std::invalid_argument(string_format("unknown split mode: %s", value.c_str())); }
        }
    ).set_env("LLAMA_ARG_SPLIT_MODE"));

    add_opt(fusion_arg(
        {"-sm", "--tensor-split"}, "N0,N1,N2,...",
        "fraction of the model to offload to each GPU, comma-separated",
        [](fusion_params & params, const std::string & value) {
            auto parts = string_split<std::string>(value, ',');
            size_t n = std::min<size_t>(128, parts.size());
            for (size_t i = 0; i < n; ++i) {
                params.tensor_split[i] = std::stof(parts[i]);
            }
        }
    ).set_env("LLAMA_ARG_TENSOR_SPLIT"));

    add_opt(fusion_arg(
        {"--cache-type-k"}, "TYPE", string_format("KV cache type for K (%s)", get_all_kv_cache_types().c_str()),
        [](fusion_params & params, const std::string & value) {
            params.cache_type_k = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_CACHE_TYPE_K"));

    add_opt(fusion_arg(
        {"--cache-type-v"}, "TYPE", string_format("KV cache type for V (%s)", get_all_kv_cache_types().c_str()),
        [](fusion_params & params, const std::string & value) {
            params.cache_type_v = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_CACHE_TYPE_V"));

    add_opt(fusion_arg(
        {"--kv-offload", "--no-kv-offload"}, {},
        "whether to offload the K/V cache to the GPU (default: enabled)",
        [](fusion_params & params, bool value) { params.no_kv_offload = !value; }
    ).set_env("LLAMA_ARG_KV_OFFLOAD"));

    add_opt(fusion_arg(
        {"--fit", "--no-fit"}, {},
        "whether to fit unset parameters to free device memory (default: enabled)",
        [](fusion_params & params, bool value) { params.fit_params = value; }
    ).set_env("LLAMA_ARG_FIT"));

    add_opt(fusion_arg(
        {"--fit-ctx"}, "N",
        string_format("minimum context size to set when fitting (default: %d)", params.fit_params_min_ctx),
        [](fusion_params & params, const std::string & value) {
            params.fit_params_min_ctx = std::stoi(value);
        }
    ).set_env("LLAMA_ARG_FIT_CTX"));

    add_opt(fusion_arg(
        {"--fit-target"}, "M0,M1,...",
        "margin in MiB per device to keep free when fitting, comma-separated",
        [](fusion_params & params, const std::string & value) {
            auto parts = string_split<std::string>(value, ',');
            params.fit_params_target.clear();
            for (const auto & p : parts) {
                params.fit_params_target.push_back((size_t) std::stoull(p) * 1024 * 1024);
            }
        }
    ).set_env("LLAMA_ARG_FIT_TARGET"));

    add_opt(fusion_arg(
        {"--override-kv"}, "KEY=TYPE:VALUE,...",
        "override a model key-value, e.g. tokenizer.ggml.add_bos_token=bool:true",
        [](fusion_params & params, const std::string & value) {
            for (auto & part : string_split<std::string>(value, ',')) {
                if (!string_parse_kv_override(part.c_str(), params.kv_overrides)) {
                    throw std::invalid_argument("failed to parse KV override: " + part);
                }
            }
        }
    ).set_env("LLAMA_ARG_OVERRIDE_KV"));

    add_opt(fusion_arg(
        {"-p", "--prompt"}, "PROMPT",
        "prompt to evaluate",
        [](fusion_params & params, const std::string & value) {
            params.prompt = value;
        }
    ).set_env("LLAMA_ARG_PROMPT"));

    add_opt(fusion_arg(
        {"--system-prompt"}, "PROMPT",
        "system prompt (default: empty)",
        [](fusion_params & params, const std::string & value) {
            params.system_prompt = value;
        }
    ).set_env("LLAMA_ARG_SYSTEM_PROMPT"));

    add_opt(fusion_arg(
        {"--chat-template"}, "JINJA_TEMPLATE",
        "chat template (Jinja syntax); built-in templates are selected by the core slice when empty",
        [](fusion_params & params, const std::string & value) {
            params.chat_template = value;
        }
    ).set_env("LLAMA_ARG_CHAT_TEMPLATE"));

    add_opt(fusion_arg(
        {"--chat-template-file"}, "FNAME",
        "file containing a chat template (Jinja syntax)",
        [](fusion_params & params, const std::string & value) {
            params.chat_template = fusion_read_file(value);
        }
    ).set_env("LLAMA_ARG_CHAT_TEMPLATE_FILE"));

    add_opt(fusion_arg(
        {"--jinja", "--no-jinja"}, {},
        "use Jinja templating engine for chat (default: enabled)",
        [](fusion_params & params, bool value) { params.use_jinja = value; }
    ).set_env("LLAMA_ARG_JINJA"));

    add_opt(fusion_arg(
        {"--temp"}, "F",
        string_format("temperature (default: %.3f)", params.sampling.temp),
        [](fusion_params & params, const std::string & value) {
            params.sampling.temp = std::stof(value);
            params.sampling.user_sampling_config |= FUSION_PARAMS_SAMPLING_CONFIG_TEMP;
        }
    ).set_sampling().set_env("LLAMA_ARG_TEMP"));

    add_opt(fusion_arg(
        {"--top-k"}, "N",
        string_format("top-k sampler (0 = disabled, default: %d)", params.sampling.top_k),
        [](fusion_params & params, const std::string & value) {
            params.sampling.top_k = std::stoi(value);
            params.sampling.user_sampling_config |= FUSION_PARAMS_SAMPLING_CONFIG_TOP_K;
        }
    ).set_sampling().set_env("LLAMA_ARG_TOP_K"));

    add_opt(fusion_arg(
        {"--top-p"}, "F",
        string_format("top-p sampler (1.0 = disabled, default: %.3f)", params.sampling.top_p),
        [](fusion_params & params, const std::string & value) {
            params.sampling.top_p = std::stof(value);
            params.sampling.user_sampling_config |= FUSION_PARAMS_SAMPLING_CONFIG_TOP_P;
        }
    ).set_sampling().set_env("LLAMA_ARG_TOP_P"));

    add_opt(fusion_arg(
        {"--min-p"}, "F",
        string_format("min-p sampler (0.0 = disabled, default: %.3f)", params.sampling.min_p),
        [](fusion_params & params, const std::string & value) {
            params.sampling.min_p = std::stof(value);
            params.sampling.user_sampling_config |= FUSION_PARAMS_SAMPLING_CONFIG_MIN_P;
        }
    ).set_sampling().set_env("LLAMA_ARG_MIN_P"));

    add_opt(fusion_arg(
        {"--seed", "-s"}, "SEED",
        "random seed for sampling (default: random)",
        [](fusion_params & params, const std::string & value) {
            params.sampling.seed = (uint32_t) std::stoul(value);
        }
    ).set_sampling().set_env("LLAMA_ARG_SEED"));

    add_opt(fusion_arg(
        {"--samplers"}, "SAMPLERS",
        string_format("samplers to use, comma-separated (e.g. %s); chars: %s", sampler_type_names.c_str(), sampler_type_chars.c_str()),
        [](fusion_params & params, const std::string & value) {
            params.sampling.samplers = fusion_sampler_types_from_names(string_split<std::string>(value, ';'));
            params.sampling.user_sampling_config |= FUSION_PARAMS_SAMPLING_CONFIG_SAMPLERS;
        }
    ).set_sampling().set_env("LLAMA_ARG_SAMPLERS"));

    add_opt(fusion_arg(
        {"--ignore-eos"},
        "ignore end-of-sequence token",
        [](fusion_params & params) {
            params.sampling.ignore_eos = true;
        }
    ).set_sampling());

    add_opt(fusion_arg(
        {"--grammar"}, "GRAMMAR",
        "GBNF grammar to constrain the output format",
        [](fusion_params & params, const std::string & value) {
            params.sampling.grammar = {FUSION_GRAMMAR_TYPE_USER, value};
        }
    ).set_sampling().set_env("LLAMA_ARG_GRAMMAR"));

    add_opt(fusion_arg(
        {"--json-schema"}, "JSON_SCHEMA",
        "JSON schema to constrain the output format",
        [](fusion_params & params, const std::string & value) {
            params.sampling.json_schema = value;
            params.sampling.grammar = {FUSION_GRAMMAR_TYPE_OUTPUT_FORMAT, fusion_schema_to_grammar(fusion_json::parse(value))};
        }
    ).set_sampling().set_env("LLAMA_ARG_JSON_SCHEMA"));

    add_opt(fusion_arg(
        {"--grammar-lazy"},
        "use lazy grammar (only trigger the grammar after a trigger word)",
        [](fusion_params & params) {
            params.sampling.grammar_lazy = true;
        }
    ).set_sampling());

    add_opt(fusion_arg(
        {"--spec-draft-model", "-md"}, "FNAME",
        "draft model for speculative decoding",
        [](fusion_params & params, const std::string & value) {
            params.speculative.draft.mparams.path = value;
        }
    ).set_spec().set_env("LLAMA_ARG_SPEC_DRAFT_MODEL"));

    add_opt(fusion_arg(
        {"--spec-type"}, "TYPES",
        string_format("speculative types, comma-separated (available: %s)", fusion_speculative_all_types_str()),
        [](fusion_params & params, const std::string & value) {
            std::vector<std::string> names;
            std::string cur;
            for (char c : value) {
                if (c == ',') { names.push_back(cur); cur.clear(); }
                else { cur += c; }
            }
            if (!cur.empty()) { names.push_back(cur); }
            params.speculative.types = fusion_speculative_types_from_names(names);
        }
    ).set_spec().set_env("LLAMA_ARG_SPEC_TYPE"));

    add_opt(fusion_arg(
        {"--draft"}, "N",
        string_format("draft max tokens (default: %d)", params.speculative.draft.n_max),
        [](fusion_params & params, const std::string & value) {
            params.speculative.draft.n_max = std::stoi(value);
        }
    ).set_spec().set_env("LLAMA_ARG_DRAFT_MAX"));

    add_opt(fusion_arg(
        {"--verbose", "-v"},
        "increase verbosity level (can be used multiple times)",
        [](fusion_params & params) {
            params.verbosity += 1;
        }
    ));

    add_opt(fusion_arg(
        {"--log-file"}, "FNAME",
        "write logs to file instead of stderr",
        [](fusion_params & params, const std::string & value) {
            fusion_log_set_file(fusion_log_main(), value.c_str());
            (void) params;
        }
    ).set_env("LLAMA_ARG_LOG_FILE"));

    add_opt(fusion_arg(
        {"--log-jsonl", "--no-log-jsonl"}, {},
        "enable JSONL log output",
        [](fusion_params & params, bool value) {
            fusion_log_set_jsonl(value);
            (void) params;
        }
    ).set_env("LLAMA_ARG_LOG_JSONL"));

    add_opt(fusion_arg(
        {"--offline"},
        "force using local files only, no network requests",
        [](fusion_params & params) {
            params.offline = true;
        }
    ).set_env("LLAMA_ARG_OFFLINE"));

    add_opt(fusion_arg(
        {"--cache-prompt", "--no-cache-prompt"}, {},
        "enable prompt caching (default: enabled)",
        [](fusion_params & params, bool value) { params.cache_prompt = value; }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CACHE_PROMPT"));

    add_opt(fusion_arg(
        {"--cache-ram"}, "N",
        string_format("max ram to use for the prompt cache in MiB (default: %d)", params.cache_ram_mib),
        [](fusion_params & params, const std::string & value) {
            params.cache_ram_mib = std::stoi(value);
            params.cache_ram_explicit = true;
        }
    ).set_examples({FUSION_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CACHE_RAM"));

    return ctx_arg;
}
