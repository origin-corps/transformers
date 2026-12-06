#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s4(b)): adapted from pinned upstream
// common/common.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843. Carries only the
// helper declarations actually consumed by the translated common layer:
// string utils, env/filesystem/tty utils, CPU-info helpers and the
// vocab-seam tokenize helpers. Model/context lifecycle helpers
// (init_from_params, model_load, adapters, threadpools, seq ops) belong to
// the core slice and are deliberately absent here; see docs/fusion-common.md.

#include "fusion_params.h"

#include <cstdio>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef FUSION_RECURSIVE_LIMIT
#  define FUSION_RECURSIVE_LIMIT 128
#endif

#if defined(__GNUC__) && !defined(__MINGW32__)
#  define FUSION_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#elif defined(__MINGW32__) && !defined(__clang__)
#  define FUSION_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#  define FUSION_ATTRIBUTE_FORMAT(...)
#endif

// call once at program start if the program uses fusion-common; initializes
// the logging system (build info printing is the caller's choice).
void fusion_init();

void fusion_params_print_info(const fusion_params & params, bool print_devices = true);

bool parse_cpu_range(const std::string & range, bool (&boolmask)[FUSION_MAX_N_THREADS]);
bool parse_cpu_mask(const std::string & mask, bool (&boolmask)[FUSION_MAX_N_THREADS]);
void postprocess_cpu_params(fusion_cpu_params & cpuparams, const fusion_cpu_params * role_model = nullptr);
bool set_process_priority(enum fusion_sched_priority prio);

FUSION_ATTRIBUTE_FORMAT(1, 2)
std::string string_format(const char * fmt, ...);

std::string string_strip(const std::string & str);
std::string string_get_sortable_timestamp();
std::string string_lcs(std::string_view a, std::string_view b);

std::string              string_join(const std::vector<std::string> & values, const std::string & separator);
std::vector<std::string> string_split(const std::string & str, const std::string & delimiter);
std::string              string_repeat(const std::string & str, size_t n);

void string_replace_all(std::string & s, const std::string & search, const std::string & replace);

std::string regex_escape(const std::string & s);

template <class T>
static std::vector<T> string_split(const std::string & str, char delim) {
    static_assert(!std::is_same<T, std::string>::value, "Please use the specialized version for std::string");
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
inline std::vector<std::string> string_split<std::string>(const std::string & str, char delim) {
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

inline bool string_starts_with(std::string_view str, std::string_view prefix) {
    return str.size() >= prefix.size() &&
           str.compare(0, prefix.size(), prefix) == 0;
}

inline bool string_starts_with(std::string_view str, char prefix) {
    return !str.empty() && str.front() == prefix;
}

inline bool string_ends_with(std::string_view str, std::string_view suffix) {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool string_remove_suffix(std::string & str, std::string_view suffix) {
    if (string_ends_with(str, suffix)) {
        str.resize(str.size() - suffix.size());
        return true;
    }
    return false;
}

inline size_t string_find_partial_stop(std::string_view str, std::string_view stop) {
    if (!str.empty() && !stop.empty()) {
        const size_t max_len = std::min(str.size(), stop.size());
        const char last_char = str.back();
        for (size_t len = max_len; len > 0; --len) {
            if (stop[len - 1] == last_char) {
                if (string_ends_with(str, stop.substr(0, len))) {
                    return str.size() - len;
                }
            }
        }
    }
    return std::string::npos;
}

bool string_parse_kv_override(const char * data, std::vector<fusion_kv_override> & overrides);
void string_process_escapes(std::string & input);

std::string string_from(bool value);
std::string string_from(const std::vector<int> & values);
std::string string_from(const fusion_vocab * vocab, const fusion_vocab_ops * ops,
                        const std::vector<fusion_token> & tokens);

bool glob_match(const std::string & pattern, const std::string & str);

#ifdef _WIN32
std::string wstring_to_utf8(const std::wstring & str);
#endif

// portable environment access; unset reads as empty, empty value unsets
std::string fusion_get_env(const std::string & name);
void        fusion_set_env(const std::string & name, const std::string & value);

bool fs_validate_filename(const std::string & filename, bool allow_subdirs = false);
bool fs_is_directory(const std::string & path);

inline bool fusion_create_directories(const std::filesystem::path & path, std::error_code & ec) {
#if defined(__linux__)
    return std::filesystem::create_directories(path / "", ec);
#else
    return std::filesystem::create_directories(path, ec);
#endif
}

std::filesystem::path fs_get_cache_directory();
std::filesystem::path fs_get_cache_file(const std::string & filename);
std::filesystem::path fs_get_config_directory();

void fs_write_atomic(const std::filesystem::path & path, const std::string & data);

bool tty_can_use_colors();
bool tty_enable_ansi();
bool fusion_is_tty(FILE * file);

// model endpoint from env (MODEL_ENDPOINT, then HF_ENDPOINT)
std::string fusion_get_model_endpoint();

// monotonic clock helpers
int64_t fusion_time_us();
double  fusion_time_ms_f();
int64_t fusion_time_ms();

// vocab-seam tokenize helpers (ops table owned by the vocab slice)
fusion_tokens fusion_tokenize(const fusion_vocab * vocab, const fusion_vocab_ops * ops,
                              const std::string & text, bool add_special, bool parse_special);
std::string fusion_token_to_piece(const fusion_vocab * vocab, const fusion_vocab_ops * ops,
                                  fusion_token token, int lstrip = 0, bool special = false);
