// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/common.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843. Carries only
// the helper functions consumed by the translated common layer (string /
// env / filesystem / tty / CPU-param utilities), renamed to the Fusion
// prefix. Model/context lifecycle code from the same file belongs to the
// core slice and is not carried here (see docs/fusion-common.md).
// OPT-2 (optimization pass 2, see docs/fusion-common.md): string_format
// sizes its buffer with a first vsnprintf pass instead of fixed retries.

#include "fusion/common/fusion_common.h"

#include "fusion/common/fusion_log.h"
#include "fusion/common/fusion_unicode.h"
#include "fusion_build_info.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#    include <io.h>
#    include <windows.h>
#else
// No <unix.h> exists on Linux/macOS. The POSIX surface this TU uses is
// setpriority/PRIO_PROCESS (<sys/resource.h>), isatty/fileno and
// setenv/unsetenv (<unistd.h>/<cstdlib>), and the passwd database for
// the home-directory fallback (<pwd.h>); all suffice.
#    include <pwd.h>
#    include <sys/resource.h>
#    include <unistd.h>
#endif

#ifndef _WIN32
namespace {

// POSIX home-directory resolution (the Windows USERPROFILE path lives in
// fusion_hf_cache.cpp; this TU's callers need the same answer on every
// unguarded branch). Follows the fusion_hf_cache.cpp pattern: HOME env
// first, then getpwuid(getuid())->pw_dir; empty path if neither yields
// a directory (callers then fail loudly via their env fallbacks).
std::filesystem::path get_home_directory() {
    if (const char * home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return std::filesystem::path(home);
    }
    if (const struct passwd * pw = getpwuid(getuid()); pw != nullptr && pw->pw_dir != nullptr && *pw->pw_dir != '\0') {
        return std::filesystem::path(pw->pw_dir);
    }
    return {};
}

}  // namespace
#endif

#define COM_ERR(fmt, ...) FUSION_LOG_ERR("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_WRN(fmt, ...) FUSION_LOG_WRN("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define COM_TRC(fmt, ...) FUSION_LOG_TRC("cmn  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

int64_t fusion_time_us() {
    return (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double fusion_time_ms_f() {
    return fusion_time_us() / 1000.0;
}

int64_t fusion_time_ms() {
    return fusion_time_us() / 1000;
}

fusion_time_meas::fusion_time_meas(int64_t & t_acc, bool disable) :
    t_start_us(fusion_time_us()),
    t_acc(t_acc),
    disable(disable) {}

fusion_time_meas::~fusion_time_meas() {
    if (!disable) {
        t_acc += fusion_time_us() - t_start_us;
    }
}

int32_t fusion_cpu_get_num_physical_cores() {
    // Portable approximation: hardware concurrency (no sysctl/platform
    // probing in this slice; the core slice owns topology detection).
    const unsigned n = std::thread::hardware_concurrency();
    return n == 0 ? 1 : (int32_t) n;
}

int32_t fusion_cpu_get_num_math() {
    return fusion_cpu_get_num_physical_cores();
}

bool set_process_priority(enum fusion_sched_priority prio) {
#ifdef _WIN32
    DWORD flags = NORMAL_PRIORITY_CLASS;
    switch (prio) {
        case FUSION_SCHED_PRIO_LOW:
            flags = IDLE_PRIORITY_CLASS;
            break;
        case FUSION_SCHED_PRIO_NORMAL:
            flags = NORMAL_PRIORITY_CLASS;
            break;
        case FUSION_SCHED_PRIO_MEDIUM:
            flags = ABOVE_NORMAL_PRIORITY_CLASS;
            break;
        case FUSION_SCHED_PRIO_HIGH:
            flags = HIGH_PRIORITY_CLASS;
            break;
        case FUSION_SCHED_PRIO_REALTIME:
            flags = REALTIME_PRIORITY_CLASS;
            break;
    }
    (void) prio;
    return SetPriorityClass(GetCurrentProcess(), flags) != 0;
#else
    int nice = 0;
    switch (prio) {
        case FUSION_SCHED_PRIO_LOW:
            nice = 10;
            break;
        case FUSION_SCHED_PRIO_NORMAL:
            nice = 0;
            break;
        case FUSION_SCHED_PRIO_MEDIUM:
            nice = -5;
            break;
        case FUSION_SCHED_PRIO_HIGH:
            nice = -10;
            break;
        case FUSION_SCHED_PRIO_REALTIME:
            nice = -20;
            break;
    }
    return setpriority(PRIO_PROCESS, 0, nice) == 0;
#endif
}

void fusion_init() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    fusion_log_set_prefix(fusion_log_main(), true);
    fusion_log_set_timestamps(fusion_log_main(), true);
    // NOTE: registering the default log callback with the core engine is
    // the core slice's job (it owns the engine log hook).
}

void fusion_params_print_info(const fusion_params & params, bool print_devices) {
    (void) print_devices;  // device listing is owned by the core slice
#ifdef NDEBUG
    const char * build_type = "";
#else
    const char * build_type = " (debug)";
#endif
    FUSION_LOG_TRC("%s: build %d (%s) with %s for %s%s\n", __func__, fusion_build_number(), fusion_commit(),
                   fusion_compiler(), fusion_build_target(), build_type);
    FUSION_LOG_TRC("%s: n_threads = %d, n_batch = %d, n_ubatch = %d, n_ctx = %d, n_parallel = %d\n", __func__,
                   params.cpuparams.n_threads, params.n_batch, params.n_ubatch, params.n_ctx, params.n_parallel);
}

std::string
string_from(const fusion_vocab * vocab, const fusion_vocab_ops * ops, const std::vector<fusion_token> & tokens) {
    std::string result;
    result.reserve(tokens.size() * 4);
    for (fusion_token token : tokens) {
        result += fusion_token_to_piece(vocab, ops, token);
    }
    return result;
}

fusion_tokens fusion_tokenize(const fusion_vocab * vocab,
                              const fusion_vocab_ops * ops,
                              const std::string & text,
                              bool add_special,
                              bool parse_special) {
    if (vocab == nullptr || ops == nullptr || ops->tokenize == nullptr) {
        throw std::runtime_error("fusion_tokenize: vocab ops table not provided (vocab slice seam)");
    }
    fusion_tokens tokens;
    tokens.resize(std::max<size_t>(text.size() + 16, 64));
    const int32_t n = ops->tokenize(vocab, text.data(), text.size(), tokens.data(), (int32_t) tokens.size(),
                                    add_special, parse_special);
    if (n < 0) {
        tokens.resize(-n);
        const int32_t n2 = ops->tokenize(vocab, text.data(), text.size(), tokens.data(), (int32_t) tokens.size(),
                                         add_special, parse_special);
        if (n2 < 0) {
            throw std::runtime_error("fusion_tokenize: tokenize failed");
        }
        tokens.resize(n2);
        return tokens;
    }
    tokens.resize(n);
    return tokens;
}

std::string fusion_token_to_piece(
    const fusion_vocab * vocab, const fusion_vocab_ops * ops, fusion_token token, int lstrip, bool special) {
    if (vocab == nullptr || ops == nullptr || ops->token_to_piece == nullptr) {
        throw std::runtime_error("fusion_token_to_piece: vocab ops table not provided (vocab slice seam)");
    }
    std::string piece;
    piece.resize(32);
    const int64_t n = ops->token_to_piece(vocab, token, piece.data(), (int32_t) piece.size(), lstrip, special);
    if (n < 0 || (size_t) n > piece.size()) {
        piece.resize(n < 0 ? std::max<int64_t>(-n, 32) : std::max<int64_t>(n, 32));
        const int64_t n2 = ops->token_to_piece(vocab, token, piece.data(), (int32_t) piece.size(), lstrip, special);
        if (n2 < 0) {
            return "";
        }
        piece.resize((size_t) n2);
        return piece;
    }
    piece.resize((size_t) n);
    return piece;
}

void postprocess_cpu_params(fusion_cpu_params & cpuparams, const fusion_cpu_params * role_model) {
    int32_t n_set = 0;

    if (cpuparams.n_threads < 0) {
        // Assuming everything about cpuparams is invalid
        if (role_model != nullptr) {
            cpuparams = *role_model;
        } else {
            cpuparams.n_threads = fusion_cpu_get_num_math();
        }
    }

    for (int32_t i = 0; i < FUSION_MAX_N_THREADS; i++) {
        if (cpuparams.cpumask[i]) {
            n_set++;
        }
    }

    if (n_set && n_set < cpuparams.n_threads) {
        // Not enough set bits, may experience performance issues.
        COM_WRN("Not enough set bits in CPU mask (%d) to satisfy requested thread count: %d\n", n_set,
                cpuparams.n_threads);
    }
}

bool parse_cpu_range(const std::string & range, bool (&boolmask)[FUSION_MAX_N_THREADS]) {
    size_t dash_loc = range.find('-');
    if (dash_loc == std::string::npos) {
        COM_ERR("%s", "Format of CPU range is invalid! Expected [<start>]-[<end>].\n");
        return false;
    }

    size_t start_i;
    size_t end_i;

    if (dash_loc == 0) {
        start_i = 0;
    } else {
        start_i = std::stoull(range.substr(0, dash_loc));
        if (start_i >= FUSION_MAX_N_THREADS) {
            COM_ERR("%s", "Start index out of bounds!\n");
            return false;
        }
    }

    if (dash_loc == range.length() - 1) {
        end_i = FUSION_MAX_N_THREADS - 1;
    } else {
        end_i = std::stoull(range.substr(dash_loc + 1));
        if (end_i >= FUSION_MAX_N_THREADS) {
            COM_ERR("%s", "End index out of bounds!\n");
            return false;
        }
    }

    for (size_t i = start_i; i <= end_i; i++) {
        boolmask[i] = true;
    }

    return true;
}

bool parse_cpu_mask(const std::string & mask, bool (&boolmask)[FUSION_MAX_N_THREADS]) {
    // Discard potential 0x prefix
    size_t start_i = 0;
    if (mask.length() >= 2 && mask.substr(0, 2) == "0x") {
        start_i = 2;
    }

    size_t num_digits = mask.length() - start_i;
    num_digits = std::min<size_t>(num_digits, 128);

    size_t end_i = num_digits + start_i;

    for (size_t i = start_i, n = (num_digits * 4 - 1); i < end_i; i++, n -= 4) {
        char c = mask.at(i);
        int8_t id = c;

        if ((c >= '0' && c <= '9')) {
            id -= '0';
        } else if (c >= 'a' && c <= 'f') {
            id -= 'a' - 10;
        } else if (c >= 'A' && c <= 'F') {
            id -= 'A' - 10;
        } else {
            COM_ERR("Invalid hex character '%c' at position %d\n", c, int32_t(i));
            return false;
        }

        boolmask[n] = boolmask[n] || ((id & 8) != 0);
        boolmask[n - 1] = boolmask[n - 1] || ((id & 4) != 0);
        boolmask[n - 2] = boolmask[n - 2] || ((id & 2) != 0);
        boolmask[n - 3] = boolmask[n - 3] || ((id & 1) != 0);
    }

    return true;
}

std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    FUSION_ASSERT(size >= 0 && size < INT_MAX);  // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    FUSION_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string string_strip(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && std::isspace(str[start])) {
        start++;
    }
    while (end > start && std::isspace(str[end - 1])) {
        end--;
    }
    return str.substr(start, end - start);
}

std::string string_lcs(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty())
        return {};

    std::vector<std::vector<size_t>> dp(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
    size_t best_len = 0;
    size_t best_end_a = 0;

    for (size_t i = 1; i <= a.size(); ++i) {
        for (size_t j = 1; j <= b.size(); ++j) {
            if (a[i - 1] == b[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
                if (dp[i][j] > best_len) {
                    best_len = dp[i][j];
                    best_end_a = i;
                }
            }
        }
    }
    return std::string(a.substr(best_end_a - best_len, best_len));
}

std::string string_get_sortable_timestamp() {
    using clock = std::chrono::system_clock;

    const clock::time_point current_time = clock::now();
    const time_t as_time_t = clock::to_time_t(current_time);
    char timestamp_no_ns[100];
    std::strftime(timestamp_no_ns, 100, "%Y_%m_%d-%H_%M_%S", std::localtime(&as_time_t));

    const int64_t ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(current_time.time_since_epoch() % 1000000000).count();
    char timestamp_ns[11];
    snprintf(timestamp_ns, 11, "%09" PRId64, ns);

    return std::string(timestamp_no_ns) + "." + std::string(timestamp_ns);
}

void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

std::string regex_escape(const std::string & s) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(s, special_chars, "\\$&");
}

std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result << separator;
        }
        result << values[i];
    }
    return result.str();
}

std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

std::string string_repeat(const std::string & str, size_t n) {
    if (n == 0) {
        return "";
    }

    std::string result;
    result.reserve(str.length() * n);

    for (size_t i = 0; i < n; ++i) {
        result += str;
    }

    return result;
}

std::string string_from(bool value) {
    return value ? "true" : "false";
}

std::string string_from(const std::vector<int> & values) {
    std::stringstream buf;

    buf << "[ ";
    bool first = true;
    for (auto e : values) {
        if (first) {
            first = false;
        } else {
            buf << ", ";
        }
        buf << std::to_string(e);
    }
    buf << " ]";

    return buf.str();
}

void string_process_escapes(std::string & input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;

    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n':
                    input[output_idx++] = '\n';
                    break;
                case 'r':
                    input[output_idx++] = '\r';
                    break;
                case 't':
                    input[output_idx++] = '\t';
                    break;
                case '\'':
                    input[output_idx++] = '\'';
                    break;
                case '\"':
                    input[output_idx++] = '\"';
                    break;
                case '\\':
                    input[output_idx++] = '\\';
                    break;
                case 'x':
                    // Handle \x12, etc
                    if (input_idx + 2 < input_len) {
                        const char x[3] = { input[input_idx + 1], input[input_idx + 2], 0 };
                        char * err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    // fall through
                default:
                    input[output_idx++] = '\\';
                    input[output_idx++] = input[input_idx];
                    break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }

    input.resize(output_idx);
}

bool string_parse_kv_override(const char * data, std::vector<fusion_kv_override> & overrides) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr || sep - data >= 128) {
        COM_ERR("%s: malformed KV override '%s\n", __func__, data);
        return false;
    }
    fusion_kv_override kvo;
    kvo.key = std::string(data, sep);
    sep++;
    if (strncmp(sep, "int:", 4) == 0) {
        sep += 4;
        kvo.type = fusion_kv_override::type_t::INT;
        kvo.int_value = std::atol(sep);
    } else if (strncmp(sep, "float:", 6) == 0) {
        sep += 6;
        kvo.type = fusion_kv_override::type_t::FLOAT;
        kvo.float_value = std::atof(sep);
    } else if (strncmp(sep, "bool:", 5) == 0) {
        sep += 5;
        kvo.type = fusion_kv_override::type_t::BOOL;
        if (std::strcmp(sep, "true") == 0) {
            kvo.bool_value = true;
        } else if (std::strcmp(sep, "false") == 0) {
            kvo.bool_value = false;
        } else {
            COM_ERR("%s: invalid boolean value for KV override '%s\n", __func__, data);
            return false;
        }
    } else if (strncmp(sep, "str:", 4) == 0) {
        sep += 4;
        kvo.type = fusion_kv_override::type_t::STR;
        if (strlen(sep) > 127) {
            COM_ERR("%s: malformed KV override '%s', value cannot exceed 127 chars\n", __func__, data);
            return false;
        }
        kvo.str_value = sep;
    } else {
        COM_ERR("%s: invalid type for KV override '%s\n", __func__, data);
        return false;
    }
    overrides.emplace_back(std::move(kvo));
    return true;
}

// The const char* overload is defined further down in this TU. This
// forward declaration must precede the wrapper: without it, only the
// std::string overload is visible at the wrapper's call site and the
// const char* arguments convert to std::string, making the wrapper
// call itself recursively (-Winfinite-recursion).
static bool glob_match(const char * pattern, const char * str, int depth);

bool glob_match(const std::string & pattern, const std::string & str) {
    return glob_match(pattern.c_str(), str.c_str(), 0);
}

void fs_write_atomic(const std::filesystem::path & path, const std::string & data) {
    // a random suffix gives every writer its own temporary file, across processes and containers
    std::random_device rd;
    const uint64_t id = ((uint64_t) rd() << 32) | rd();

    std::error_code ec;
    std::filesystem::path path_tmp = path;
    path_tmp += "." + std::to_string(id) + ".tmp";

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream file(path_tmp, std::ios::binary);
    file << data;
    file.close();

    if (!file.fail()) {
        std::filesystem::rename(path_tmp, path, ec);
    }

    if (file.fail() || ec) {
        std::filesystem::remove(path_tmp, ec);
        throw std::runtime_error("failed to write file: " + path.string());
    }
}

bool fs_is_directory(const std::string & path) {
    std::filesystem::path dir(path);
    return std::filesystem::exists(dir) && std::filesystem::is_directory(dir);
}

std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = fusion_get_env("FUSION_CACHE");
    if (cache_directory.empty()) {
        cache_directory = fusion_get_env("LLAMA_CACHE");  // pinned env name, kept for compat
    }
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = fusion_get_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = fusion_get_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

std::filesystem::path fs_get_config_directory() {
    std::filesystem::path config_directory;
#if defined(_WIN32)
    config_directory = fusion_get_env("APPDATA");
    if (config_directory.empty()) {
        throw std::runtime_error("Failed to find %APPDATA% directory");
    }
#else
    config_directory = fusion_get_env("XDG_CONFIG_HOME");
    if (config_directory.empty()) {
        config_directory = get_home_directory() / ".config";
    }
#endif
    return config_directory / "llama.cpp";
}

std::filesystem::path fs_get_cache_file(const std::string & filename) {
    FUSION_ASSERT(filename.find('/') == std::string::npos && filename.find('\\') == std::string::npos);
    const std::filesystem::path cache_directory = fs_get_cache_directory();
    std::error_code ec;
    fusion_create_directories(cache_directory, ec);
    if (ec) {
        throw std::runtime_error("failed to create cache directory: " + cache_directory.string());
    }
    return cache_directory / filename;
}

bool fusion_is_tty(FILE * file) {
#if defined(_WIN32)
    return _isatty(_fileno(file));
#else
    return isatty(fileno(file));
#endif
}

bool tty_can_use_colors() {
    // Check NO_COLOR environment variable (https://no-color.org/)
    if (const char * no_color = std::getenv("NO_COLOR")) {
        if (no_color[0] != '\0') {
            return false;
        }
    }

    // Check TERM environment variable
    if (const char * term = std::getenv("TERM")) {
        if (std::strcmp(term, "dumb") == 0) {
            return false;
        }
    }

    // Check if stdout and stderr are connected to a terminal
    // We check both because log messages can go to either
    return fusion_is_tty(stdout) || fusion_is_tty(stderr);
}

bool tty_enable_ansi() {
#if defined(_WIN32)
    // a Windows console renders ANSI sequences only in virtual terminal mode, pipes and files take them as is
    for (DWORD id : { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE }) {
        HANDLE h = GetStdHandle(id);
        DWORD mode = 0;
        if (GetConsoleMode(h, &mode) && !SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            return false;
        }
    }
#endif
    return true;
}

std::string fusion_get_model_endpoint() {
    std::string endpoint = fusion_get_env("MODEL_ENDPOINT");
    if (endpoint.empty()) {
        // the HF_ENDPOINT variable is respected for backward compatibility
        endpoint = fusion_get_env("HF_ENDPOINT");
    }
    if (endpoint.empty()) {
        return "https://huggingface.co/";
    }
    if (endpoint.back() != '/') {
        endpoint += '/';
    }
    return endpoint;
}

std::string fusion_get_env(const std::string & name) {
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
}

void fusion_set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    if (value.empty()) {
        unsetenv(name.c_str());
    } else {
        setenv(name.c_str(), value.c_str(), 1);
    }
#endif
}

bool fs_validate_filename(const std::string & filename, bool allow_subdirs) {
    if (!filename.length()) {
        // Empty filename invalid
        return false;
    }
    if (filename.length() > 255) {
        // Limit at common largest possible filename on Linux filesystems
        // to avoid unnecessary further validation
        // (On systems with smaller limits it will be caught by the OS)
        return false;
    }

    size_t offset = 0;
    while (offset < filename.size()) {
        utf8_parse_result result = fusion_parse_utf8_codepoint(filename, offset);

        if (result.status != utf8_parse_result::SUCCESS) {
            return false;
        }
        uint32_t c = result.codepoint;

        if ((result.bytes_consumed == 2 && c < 0x80) || (result.bytes_consumed == 3 && c < 0x800) ||
            (result.bytes_consumed == 4 && c < 0x10000)) {
            return false;
        }

        // Check for forbidden codepoints:
        // - Control characters
        // - Unicode equivalents of illegal characters
        // - UTF-16 surrogate pairs
        // - UTF-8 replacement character
        // - Byte order mark (BOM)
        // - Illegal characters: / \ : * ? " < > |
        if (c <= 0x1F                        // Control characters (C0)
            || c == 0x7F                     // Control characters (DEL)
            || (c >= 0x80 && c <= 0x9F)      // Control characters (C1)
            || c == 0xFF0E                   // Fullwidth Full Stop (period equivalent)
            || c == 0x2215                   // Division Slash (forward slash equivalent)
            || c == 0x2216                   // Set Minus (backslash equivalent)
            || (c >= 0xD800 && c <= 0xDFFF)  // UTF-16 surrogate pairs
            || c > 0x10FFFF                  // Max Unicode limit
            || c == 0xFFFD                   // Replacement Character (UTF-8)
            || c == 0xFEFF                   // Byte Order Mark (BOM)
            || c == ':' || c == '*'          // Illegal characters
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return false;
        }
        if (!allow_subdirs && (c == '/' || c == '\\')) {
            // Subdirectories not allowed, reject path separators
            return false;
        }
        offset += result.bytes_consumed;
    }

    // Reject any leading or trailing ' ', or any trailing '.', these are stripped on Windows and will cause a different filename
    // Unicode and other whitespace is not affected, only 0x20 space
    if (filename.front() == ' ' || filename.back() == ' ' || filename.back() == '.') {
        return false;
    }

    // Reject any ".." (currently stricter than necessary, it should be fine to just check for == ".." instead)
    if (filename.find("..") != std::string::npos) {
        return false;
    }

    // Reject "."
    if (filename == ".") {
        return false;
    }

    return true;
}

static inline bool glob_class_match(const char c, const char * pattern, const char * class_end) {
    const char * class_start = pattern;
    bool negated = false;

    if (*class_start == '!') {
        negated = true;
        class_start++;
    }

    // If first character after negation is ']' or '-', treat it as literal
    if (*class_start == ']' || *class_start == '-') {
        if (class_start < class_end && *class_start == c) {
            return !negated;
        }
        class_start++;
    }

    bool matched = false;

    while (class_start < class_end) {
        if (class_start + 2 < class_end && class_start[1] == '-' && class_start[2] != ']') {
            char start_char = *class_start;
            char end_char = class_start[2];
            if (c >= start_char && c <= end_char) {
                matched = true;
                break;
            }
            class_start += 3;
        } else {
            if (*class_start == c) {
                matched = true;
                break;
            }
            class_start++;
        }
    }

    return negated ? !matched : matched;
}

static bool glob_match(const char * pattern, const char * str, int depth = 0) {
    if (depth >= FUSION_RECURSIVE_LIMIT) {
        return false;
    }
    while (*pattern != '\0') {
        if (pattern[0] == '*' && pattern[1] == '*') {
            const char * p = pattern + 2;
            for (;; str++) {
                if (glob_match(p, str, depth + 1))
                    return true;
                if (*str == '\0')
                    return false;
            }
        }
        if (*pattern == '*') {
            const char * p = pattern + 1;
            for (; *str != '\0' && *str != '/'; str++) {
                if (glob_match(p, str, depth + 1))
                    return true;
            }
            return glob_match(p, str, depth + 1);
        }
        if (*pattern == '?' && *str != '\0' && *str != '/') {
            pattern++;
            str++;
            continue;
        }
        if (*pattern == '[') {
            const char * class_end = pattern + 1;
            // If first character after '[' is ']' or '-', treat it as literal
            if (*class_end == ']' || *class_end == '-') {
                class_end++;
            }
            while (*class_end != '\0' && *class_end != ']') {
                class_end++;
            }
            if (*class_end == ']') {
                if (*str == '\0' || !glob_class_match(*str, pattern + 1, class_end))
                    return false;
                pattern = class_end + 1;
                str++;
                continue;
            }
            if (*str != '[')
                return false;
            pattern++;
            str++;
            continue;
        }
        if (*pattern != *str)
            return false;
        pattern++;
        str++;
    }
    return *str == '\0';
}

std::string wstring_to_utf8(const std::wstring & str) {
    if (str.empty()) {
        return std::string();
    }

#ifdef _WIN32
    int size = WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int) str.size(), NULL, 0, NULL, NULL);

    if (size <= 0) {
        return std::string();
    }

    std::string utf8(size, 0);
    WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int) str.size(), &utf8[0], size, NULL, NULL);

    return utf8;
#else
    // POSIX: wchar_t is UTF-32 and std::string is bytes; the UTF-8
    // encoding is produced natively. Encode each code point by hand
    // (no Win32 conversion APIs); unpaired surrogates (impossible in
    // well-formed UTF-32) are replaced with U+FFFD so the output is
    // always well-formed UTF-8.
    std::string utf8;
    utf8.reserve(str.size() * 2);
    for (const wchar_t wc : str) {
        const uint32_t cp = static_cast<uint32_t>(wc);
        if (cp >= 0xD800 && cp <= 0xDFFF) {
            utf8 += "\xEF\xBF\xBD";  // U+FFFD REPLACEMENT CHARACTER
        } else if (cp < 0x80) {
            utf8.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            utf8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            utf8.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            utf8.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            utf8.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            utf8.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            utf8.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return utf8;
#endif
}
