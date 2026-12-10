// FUSION-SERVER-SHIM (L3 debt): implementations for model_shim_misc.h.
// URL parsing, free-port probe, base64, SHA-256 and subprocess spawning are
// real; downloads, model resolution and speculative state are stubs.

// Compile the vendored sheredom subprocess implementation exactly once (here).
#define SUBPROCESS_IMPLEMENTATION
#include "model_shim_misc.h"
#undef SUBPROCESS_IMPLEMENTATION

#include "fusion_mtmd_hash.h"

#include "fusion/common/fusion_speculative.h" // .quant-aware common detection (E-121)

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <stdexcept>

#ifdef _WIN32
#    include <winsock2.h>
#    include <ws2tcpip.h>
#else
#    include <arpa/inet.h>
#    include <netinet/in.h>
#    include <sys/socket.h>
#    include <unistd.h>
#endif

// ---------------------------------------------------------------------------
// hf cache
// ---------------------------------------------------------------------------

namespace hf_cache {

hf_files get_repo_files(const std::string &, const std::string &) {
    return {};
}

hf_files get_cached_files(const std::string &) {
    return {};
}

std::string get_lock_path(const std::string & repo_id, const std::string & oid) {
    if (repo_id.empty() || oid.empty()) {
        return "";
    }
    std::string folder = repo_id;
    fusion_common_string_replace_all(folder, "/", "--");
    return get_cache_path() + "/.locks/" + folder + "/" + oid + ".lock";
}

hf_file finalize_file(const hf_file & file, const std::function<bool()> &) {
    return file;
}

bool remove_cached_repo(const std::string &) {
    return false;
}

std::string get_cache_path() {
    if (const char * hf_home = std::getenv("HF_HOME")) {
        return std::string(hf_home) + "/hub";
    }
    if (const char * xdg = std::getenv("XDG_CACHE_HOME")) {
        return std::string(xdg) + "/huggingface/hub";
    }
    if (const char * home = std::getenv("HOME")) {
        return std::string(home) + "/.cache/huggingface/hub";
    }
#ifdef _WIN32
    if (const char * local = std::getenv("LOCALAPPDATA")) {
        return std::string(local) + "/huggingface/hub";
    }
#endif
    return ".cache/huggingface/hub";
}

} // namespace hf_cache

// ---------------------------------------------------------------------------
// downloads (stubs)
// ---------------------------------------------------------------------------

std::pair<long, std::vector<char>> fusion_common_remote_get_content(const std::string &, const fusion_common_remote_params &) {
    throw std::runtime_error("fusion_common shim: remote content fetching is not implemented in this slice");
}

std::pair<std::string, std::string> fusion_common_download_split_repo_tag(const std::string & hf_repo_with_tag) {
    size_t slash = hf_repo_with_tag.rfind('/');
    size_t colon = hf_repo_with_tag.rfind(':');
    if (colon != std::string::npos && (slash == std::string::npos || colon > slash)) {
        return {hf_repo_with_tag.substr(0, colon), hf_repo_with_tag.substr(colon + 1)};
    }
    return {hf_repo_with_tag, ""};
}

void fusion_common_download_run_tasks(const std::vector<fusion_common_download_task> &) {}

std::vector<std::string> fusion_common_download_get_all_parts(const std::string & url) {
    return {url};
}

std::vector<fusion_common_cached_model_info> fusion_common_list_cached_models() {
    return {};
}

std::string fusion_common_download_resolve_path(const std::string &, const std::string &) {
    return "";
}

int fusion_common_download_file_single(const std::string &, const std::string &, const fusion_common_download_opts &, bool, const std::string &, const std::string &) {
    return -1;
}

std::string fusion_common_docker_resolve_model(const std::string &) {
    throw std::runtime_error("fusion_common shim: docker model resolution is not implemented in this slice");
}

bool fusion_common_download_remove(const std::string &) {
    return false;
}

bool fusion_common_download_remove_sidecars(const std::string &, const fusion_common_download_opts &) {
    return false;
}

fusion_common_download_hf_plan fusion_common_download_get_hf_plan(const fusion_common_params_model &, const fusion_common_download_opts &) {
    return {};
}

const std::vector<fusion_common_download_sidecar> & fusion_common_download_sidecars() {
    static const std::vector<fusion_common_download_sidecar> sidecars = {
        {"mmproj", "mmproj", false, &fusion_common_download_opts::download_mmproj, &fusion_common_download_hf_plan::mmproj},
        {"mtp", "mtp", true, &fusion_common_download_opts::download_mtp, &fusion_common_download_hf_plan::mtp},
        {"eagle3", "eagle3", true, &fusion_common_download_opts::download_eagle3, &fusion_common_download_hf_plan::eagle3},
        {"dflash", "dflash", true, &fusion_common_download_opts::download_dflash, &fusion_common_download_hf_plan::dflash},
        {"dspark", "dspark", true, &fusion_common_download_opts::download_dspark, &fusion_common_download_hf_plan::dspark},
    };
    return sidecars;
}

bool fusion_common_download_opts_add_sidecar(fusion_common_download_opts & opts, const std::string & kind) {
    for (const auto & sidecar : fusion_common_download_sidecars()) {
        if (kind == sidecar.name) {
            opts.*(sidecar.opt) = true;
            return true;
        }
    }
    return false;
}

std::vector<std::string> fusion_common_download_plan_sidecars(const fusion_common_download_hf_plan & plan) {
    std::vector<std::string> out;
    for (const auto & sidecar : fusion_common_download_sidecars()) {
        const auto & file = plan.*(sidecar.file);
        if (!file.local_path.empty() || !file.url.empty()) {
            out.emplace_back(sidecar.name);
        }
    }
    return out;
}

std::vector<fusion_common_download_partial> fusion_common_download_plan_partials(const fusion_common_download_hf_plan & plan) {
    std::vector<fusion_common_download_partial> out;
    auto consider = [&](const std::string & kind, const hf_cache::hf_file & file) {
        if (!file.local_path.empty() && !std::filesystem::exists(file.local_path)) {
            out.push_back({kind, file.local_path});
        }
    };
    consider("", plan.primary);
    for (const auto & sidecar : fusion_common_download_sidecars()) {
        consider(sidecar.name, plan.*(sidecar.file));
    }
    return out;
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

fusion_common_http_url fusion_common_http_parse_url(const std::string & url) {
    fusion_common_http_url parts;
    auto scheme_end = url.find("://");
    if (scheme_end == std::string::npos) {
        throw std::runtime_error("invalid URL: no scheme");
    }
    parts.scheme = url.substr(0, scheme_end);
    if (parts.scheme != "http" && parts.scheme != "https") {
        throw std::runtime_error("unsupported URL scheme: " + parts.scheme);
    }
    auto rest = url.substr(scheme_end + 3);
    auto at_pos = rest.find('@');
    if (at_pos != std::string::npos) {
        auto auth = rest.substr(0, at_pos);
        auto colon_pos = auth.find(':');
        if (colon_pos != std::string::npos) {
            parts.user = auth.substr(0, colon_pos);
            parts.password = auth.substr(colon_pos + 1);
        } else {
            parts.user = auth;
        }
        rest = rest.substr(at_pos + 1);
    }
    auto slash_pos = rest.find('/');
    if (slash_pos != std::string::npos) {
        parts.host = rest.substr(0, slash_pos);
        parts.path = rest.substr(slash_pos);
    } else {
        parts.host = rest;
        parts.path = "/";
    }
    std::string port_str;
    if (!parts.host.empty() && parts.host.front() == '[') {
        auto close = parts.host.find(']');
        if (close == std::string::npos) {
            throw std::runtime_error("invalid IPv6 URL authority: " + parts.host);
        }
        auto after = parts.host.substr(close + 1);
        if (!after.empty() && after.front() == ':') {
            port_str = after.substr(1);
        }
        parts.host = parts.host.substr(1, close - 1);
    } else {
        auto colon_pos = parts.host.find(':');
        if (colon_pos != std::string::npos) {
            port_str = parts.host.substr(colon_pos + 1);
            parts.host = parts.host.substr(0, colon_pos);
        }
    }
    if (!port_str.empty()) {
        parts.port = std::stoi(port_str);
    } else if (parts.scheme == "http") {
        parts.port = 80;
    } else {
        parts.port = 443;
    }
    return parts;
}

std::string fusion_common_http_resolve_location(const std::string & base_url, const std::string & location) {
    if (location.find("://") != std::string::npos) {
        return location;
    }
    const fusion_common_http_url base = fusion_common_http_parse_url(base_url);
    if (location.compare(0, 2, "//") == 0) {
        return base.scheme + ":" + location;
    }
    const std::string origin = base.scheme + "://" + fusion_common_http_format_host(base.host) + ":" + std::to_string(base.port);
    const std::string path = base.path.substr(0, base.path.find('?'));
    if (!location.empty() && location[0] == '/') {
        return origin + location;
    }
    if (!location.empty() && location[0] == '?') {
        return origin + path + location;
    }
    return origin + path.substr(0, path.rfind('/') + 1) + location;
}

namespace {
std::string to_lower_str(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}
} // namespace

bool fusion_common_http_is_loopback(const std::string & host) {
    const std::string h = to_lower_str(host);
    if (h == "localhost" || h == "::1" || h == "0.0.0.0") {
        return true;
    }
    if (h.size() > 10 && h.compare(h.size() - 10, 10, ".localhost") == 0) {
        return true;
    }
    int octets[4] = {0, 0, 0, 0};
    size_t pos = 0;
    int n = 0;
    bool complete = false;
    while (n < 4 && pos <= h.size()) {
        size_t dot = h.find('.', pos);
        if (dot == std::string::npos) {
            dot = h.size();
        }
        if (dot == pos || dot - pos > 3) {
            return false;
        }
        int val = 0;
        for (size_t i = pos; i < dot; i++) {
            if (h[i] < '0' || h[i] > '9') {
                return false;
            }
            val = val * 10 + (h[i] - '0');
        }
        if (val > 255) {
            return false;
        }
        octets[n++] = val;
        if (dot == h.size()) {
            complete = (n == 4);
            break;
        }
        pos = dot + 1;
    }
    return complete && octets[0] == 127;
}

bool fusion_common_http_proxy_bypass(const std::string & no_proxy, const std::string & host) {
    const std::string h = to_lower_str(host);
    for (size_t pos = 0; pos < no_proxy.size();) {
        size_t end = no_proxy.find(',', pos);
        if (end == std::string::npos) {
            end = no_proxy.size();
        }
        std::string entry = to_lower_str(fusion_common_string_strip(no_proxy.substr(pos, end - pos)));
        pos = end + 1;
        if (entry == "*") {
            return true;
        }
        if (!entry.empty() && entry.front() == '.') {
            entry.erase(0, 1);
        }
        if (entry.empty()) {
            continue;
        }
        if (h == entry) {
            return true;
        }
        if (h.size() > entry.size() && h[h.size() - entry.size() - 1] == '.' &&
            h.compare(h.size() - entry.size(), entry.size(), entry) == 0) {
            return true;
        }
    }
    return false;
}

int fusion_common_http_get_free_port() {
#ifdef _WIN32
    WSADATA wsa_data;
    if (WSAStartup(MAKEWORD(2, 2), &wsa_data) != 0) {
        return -1;
    }
    using native_socket_t = SOCKET;
    const auto invalid_socket = INVALID_SOCKET;
    auto close_socket = [](native_socket_t s) { closesocket(s); };
#else
    using native_socket_t = int;
    const auto invalid_socket = -1;
    auto close_socket = [](native_socket_t s) { close(s); };
#endif
    native_socket_t sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock == invalid_socket) {
        return -1;
    }
    sockaddr_in serv_addr{};
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = htonl(INADDR_ANY);
    serv_addr.sin_port = htons(0);
    int result = -1;
    if (bind(sock, (struct sockaddr *) &serv_addr, sizeof(serv_addr)) == 0) {
        socklen_t namelen = sizeof(serv_addr);
        if (getsockname(sock, (struct sockaddr *) &serv_addr, &namelen) == 0) {
            result = ntohs(serv_addr.sin_port);
        }
    }
    close_socket(sock);
    return result;
}

// ---------------------------------------------------------------------------
// memory fit (stubs)
// ---------------------------------------------------------------------------

void fusion_common_memory_breakdown_print(const fusion_model_context *) {}

std::vector<fusion_common_memory_breakdown_row> fusion_common_memory_breakdown_rows(const fusion_model_context *) {
    return {};
}

fusion_common_memory_reports fusion_common_measure_memory(fusion_common_params &) {
    throw std::runtime_error("fusion_common shim: memory measurement is not implemented in this slice");
}

// ---------------------------------------------------------------------------
// speculative decoding (stubs)
// ---------------------------------------------------------------------------

struct fusion_common_speculative {
    std::map<fusion_model_seq_id, fusion_common_speculative_draft_params> draft_params;
    std::vector<double> synth_probs;
};

std::string fusion_common_speculative_type_to_str(fusion_common_speculative_type type) {
    switch (type) {
        case FUSION_COMMON_SPECULATIVE_TYPE_NONE:            return "none";
        case FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:    return "draft-simple";
        case FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:    return "draft-eagle3";
        case FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_MTP:       return "draft-mtp";
        case FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:    return "draft-dflash";
        case FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:    return "draft-dspark";
        case FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:   return "draft-dflash2";
        case FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:  return "draft-lilicorr";
        case FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:    return "ngram-simple";
        case FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:     return "ngram-map-k";
        case FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:   return "ngram-map-k4v";
        case FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MOD:       return "ngram-mod";
        case FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:     return "ngram-cache";
        default:                                             return "unknown";
    }
}

fusion_common_speculative_type fusion_common_speculative_type_from_name(const std::string & name) {
    for (int v = 0; v < (int) FUSION_COMMON_SPECULATIVE_TYPE_COUNT; v++) {
        auto t = (fusion_common_speculative_type) v;
        if (fusion_common_speculative_type_to_str(t) == name) {
            return t;
        }
    }
    return FUSION_COMMON_SPECULATIVE_TYPE_NONE;
}

std::string fusion_common_speculative_type_name_str(const std::vector<fusion_common_speculative_type> & types) {
    std::string out;
    for (auto t : types) {
        if (!out.empty()) {
            out += ",";
        }
        out += fusion_common_speculative_type_to_str(t);
    }
    return out;
}

const char * fusion_common_speculative_all_types_str() {
    static const std::string all = [] {
        std::vector<fusion_common_speculative_type> all;
        for (int v = 1; v < (int) FUSION_COMMON_SPECULATIVE_TYPE_COUNT; v++) {
            all.push_back((fusion_common_speculative_type) v);
        }
        return fusion_common_speculative_type_name_str(all);
    }();
    return all.c_str();
}

std::vector<fusion_common_speculative_type> fusion_common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<fusion_common_speculative_type> out;
    for (const auto & name : names) {
        auto t = fusion_common_speculative_type_from_name(name);
        if (t != FUSION_COMMON_SPECULATIVE_TYPE_NONE) {
            out.push_back(t);
        }
    }
    if (out.empty()) {
        out.push_back(FUSION_COMMON_SPECULATIVE_TYPE_NONE);
    }
    return out;
}

std::vector<fusion_common_speculative_type> fusion_common_speculative_types_from_gguf(const std::string & path) {
    // Delegate to the fusion-common detector (GGUF hand-rolled
    // reader + QUA1 FQM1/QW01 branch, E-121) and map by type name.
    std::vector<fusion_common_speculative_type> out;
    for (auto t : fusion_speculative_types_from_gguf(path)) {
        auto mapped = fusion_common_speculative_type_from_name(fusion_speculative_type_to_str(t));
        if (mapped != FUSION_COMMON_SPECULATIVE_TYPE_NONE) {
            out.push_back(mapped);
        }
    }
    return out;
}

int32_t fusion_common_speculative_n_max(const fusion_common_params_speculative * spec) {
    if (spec == nullptr) {
        return 0;
    }
    if (spec->has_dft()) {
        return spec->draft.n_max;
    }
    for (auto t : spec->types) {
        if (t == FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MOD || t == FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_CACHE) {
            return spec->ngram_mod.n_max;
        }
        if (t == FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || t == FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K ||
            t == FUSION_COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V) {
            return 0; // SHIM: ngram draft counts come from the real speculative layer
        }
    }
    return 0;
}

int32_t fusion_common_speculative_n_max(const fusion_common_speculative *) {
    return 0;
}

std::vector<double> fusion_common_speculative_synth_rates_resolve(const fusion_common_params_speculative * spec, int32_t) {
    return spec ? spec->synth_rates : std::vector<double>();
}

const std::vector<double> & fusion_common_speculative_get_synth_probs(const fusion_common_speculative * spec) {
    static const std::vector<double> empty;
    return spec ? spec->synth_probs : empty;
}

fusion_common_params fusion_common_base_params_to_speculative(const fusion_common_params & params) {
    return params;
}

fusion_common_speculative_output_limits fusion_common_speculative_get_output_limits(int32_t n_batch, int32_t n_parallel, int32_t) {
    int32_t per_seq = n_parallel > 0 ? std::max(1, n_batch / n_parallel) : n_batch;
    return {n_batch, per_seq};
}

bool fusion_common_speculative_are_compatible(const fusion_model * model_tgt, const fusion_model * model_dft) {
    return model_tgt != nullptr && model_tgt == model_dft;
}

fusion_common_speculative * fusion_common_speculative_init(fusion_common_params_speculative & params, uint32_t) {
    bool disabled = params.types.size() == 1 && params.types[0] == FUSION_COMMON_SPECULATIVE_TYPE_NONE && !params.has_synth();
    return disabled ? nullptr : new fusion_common_speculative();
}

void fusion_common_speculative_free(fusion_common_speculative * spec) {
    delete spec;
}

fusion_common_speculative_draft_params & fusion_common_speculative_get_draft_params(fusion_common_speculative * spec, fusion_model_seq_id seq_id) {
    static fusion_common_speculative_draft_params fallback;
    if (spec == nullptr) {
        return fallback;
    }
    return spec->draft_params[seq_id];
}

void fusion_common_speculative_begin(fusion_common_speculative *, fusion_model_seq_id, const fusion_model_tokens &) {}
bool fusion_common_speculative_process(fusion_common_speculative * spec, const fusion_common_batch & batch) {
    // No speculative engine exists in this build (DEFERRED-CORE), so
    // `spec` is never a live drafting engine here: the honest
    // process is a plain decode of the batch into its context. This
    // is also the server's MTMD image-chunk decode path (callback
    // returns speculative_process(...) ? 0 : 1) — returning false
    // unconditionally made every image chunk fail. When a real
    // engine lands it must replace this decode, not bypass it.
    if (spec != nullptr) {
        return false;
    }
    if (batch.ctx == nullptr || batch.size() == 0) {
        return false;
    }
    fusion_common_batch & mutable_batch = const_cast<fusion_common_batch &>(batch);
    return fusion_model_process(mutable_batch.ctx, FUSION_MODEL_PROCESS_TYPE_DECODE, mutable_batch.get()) == 0;
}
void fusion_common_speculative_draft(fusion_common_speculative *) {}
void fusion_common_speculative_accept(fusion_common_speculative *, fusion_model_seq_id, uint16_t) {}
bool fusion_common_speculative_get_state(fusion_common_speculative *, fusion_model_seq_id, std::vector<uint8_t> &) { return false; }
void fusion_common_speculative_set_state(fusion_common_speculative *, fusion_model_seq_id, const std::vector<uint8_t> &) {}
void fusion_common_speculative_print_stats(const fusion_common_speculative *) {}

struct fusion_common_speculative_init_result::impl {
    fusion_model * model = nullptr;
    fusion_model_context * context = nullptr;
};

fusion_common_speculative_init_result::fusion_common_speculative_init_result(fusion_common_params &, fusion_model *, fusion_model_context *)
    : pimpl(std::make_unique<impl>()) {}

fusion_common_speculative_init_result::~fusion_common_speculative_init_result() = default;
fusion_model * fusion_common_speculative_init_result::model() { return pimpl->model; }
fusion_model_context * fusion_common_speculative_init_result::context() { return pimpl->context; }

fusion_common_speculative_init_result_ptr fusion_common_speculative_init_from_params(fusion_common_params & params, fusion_model * model_tgt, fusion_model_context * ctx_tgt) {
    return std::make_unique<fusion_common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

// ---------------------------------------------------------------------------
// subprocess (real spawning over the vendored sheredom subprocess header)
// ---------------------------------------------------------------------------

namespace {

std::vector<char *> to_cstr_vec(const std::vector<std::string> & v) {
    std::vector<char *> r;
    r.reserve(v.size() + 1);
    for (const auto & s : v) {
        r.push_back(const_cast<char *>(s.c_str()));
    }
    r.push_back(nullptr);
    return r;
}

} // namespace

fusion_common_subproc::~fusion_common_subproc() {
    if (is_created) {
        subprocess_destroy(&proc);
        is_created = false;
    }
}

bool fusion_common_subproc::create(const std::vector<std::string> & args, int options, const std::vector<std::string> & env, const char * cwd) {
    auto argv = to_cstr_vec(args);
    int result;
    if (env.empty() && cwd == nullptr) {
        result = subprocess_create(argv.data(), options, &proc);
    } else {
        auto envp = to_cstr_vec(env);
        result = subprocess_create_ex(argv.data(), options, env.empty() ? nullptr : envp.data(), cwd, &proc);
    }
    is_created = result == 0;
    return is_created;
}

bool fusion_common_subproc::has_handle() const {
    if (!is_created) {
        return false;
    }
#if defined(_WIN32)
    return proc.hProcess != nullptr;
#else
    return proc.child > 0;
#endif
}

bool fusion_common_subproc::alive() {
    return is_created && subprocess_alive(&proc) != 0;
}

bool fusion_common_subproc::is_supported() {
    return true;
}

FILE * fusion_common_subproc::stdin_file() {
    return is_created ? subprocess_stdin(&proc) : nullptr;
}

FILE * fusion_common_subproc::stdout_file() {
    return is_created ? subprocess_stdout(&proc) : nullptr;
}

FILE * fusion_common_subproc::stderr_file() {
    return is_created ? subprocess_stderr(&proc) : nullptr;
}

void fusion_common_subproc::close_stdin() {
    if (is_created && proc.stdin_file) {
        std::fclose(proc.stdin_file);
        proc.stdin_file = nullptr;
    }
}

void fusion_common_subproc::terminate() {
    if (has_handle()) {
        subprocess_terminate(&proc);
    }
}

int fusion_common_subproc::join() {
    int exit_code = -1;
    if (is_created) {
        subprocess_join(&proc, &exit_code);
        subprocess_destroy(&proc);
        is_created = false;
    }
    return exit_code;
}

// ---------------------------------------------------------------------------
// base64 (own implementation)
// ---------------------------------------------------------------------------

namespace {
const char base64_alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

int base64_value(char c) {
    if (c >= 'A' && c <= 'Z') {
        return c - 'A';
    }
    if (c >= 'a' && c <= 'z') {
        return c - 'a' + 26;
    }
    if (c >= '0' && c <= '9') {
        return c - '0' + 52;
    }
    if (c == '+') {
        return 62;
    }
    if (c == '/') {
        return 63;
    }
    return -1;
}
} // namespace

std::string fusion_common_base64_decode(const std::string & input) {
    std::string out;
    int val = 0;
    int bits = 0;
    for (char c : input) {
        int v = base64_value(c);
        if (v < 0) {
            if (c == '=') {
                break;
            }
            continue; // skip whitespace and stray characters
        }
        val = (val << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += (char) ((val >> bits) & 0xFF);
        }
    }
    return out;
}

std::string fusion_common_base64_encode(const std::string & input) {
    std::string out;
    size_t i = 0;
    while (i + 3 <= input.size()) {
        uint32_t n = ((uint32_t) (unsigned char) input[i] << 16) | ((uint32_t) (unsigned char) input[i + 1] << 8) | (unsigned char) input[i + 2];
        out += base64_alphabet[(n >> 18) & 63];
        out += base64_alphabet[(n >> 12) & 63];
        out += base64_alphabet[(n >> 6) & 63];
        out += base64_alphabet[n & 63];
        i += 3;
    }
    size_t rem = input.size() - i;
    if (rem == 1) {
        uint32_t n = (uint32_t) (unsigned char) input[i] << 16;
        out += base64_alphabet[(n >> 18) & 63];
        out += base64_alphabet[(n >> 12) & 63];
        out += '=';
        out += '=';
    } else if (rem == 2) {
        uint32_t n = ((uint32_t) (unsigned char) input[i] << 16) | ((uint32_t) (unsigned char) input[i + 1] << 8);
        out += base64_alphabet[(n >> 18) & 63];
        out += base64_alphabet[(n >> 12) & 63];
        out += base64_alphabet[(n >> 6) & 63];
        out += '=';
    }
    return out;
}

namespace base64 {

std::string encode(const char * data, size_t size) {
    return fusion_common_base64_encode(std::string(data, size));
}

std::string encode(const std::string & input) {
    return fusion_common_base64_encode(input);
}

std::string decode(const std::string & input) {
    // validate the alphabet first so callers can turn bad input into a 400
    for (char c : input) {
        if (base64_value(c) < 0 && c != '=' && c != ' ' && c != '\n' && c != '\r' && c != '\t') {
            throw std::invalid_argument("invalid base64 character");
        }
    }
    return fusion_common_base64_decode(input);
}

} // namespace base64

// ---------------------------------------------------------------------------
// SHA-256 (vendored public-domain implementation, third_party/hash/sha256)
// ---------------------------------------------------------------------------

std::array<uint8_t, 32> fusion_common_hash_sha256(const void * data, size_t len) {
    // Deduplicated at integration: canonical vendored SHA-256 lives in
    // third_party/fusion_mtmd_hash (wrapper API); no second copy.
    return fusion_mtmd_hash_sha256(data, len);
}

std::string fusion_common_hash_sha256_hex(const void * data, size_t len) {
    return fusion_mtmd_hash_sha256_hex(data, len);
}

// ---------------------------------------------------------------------------
// build info (Fusion build)
// ---------------------------------------------------------------------------

int fusion_model_build_number() {
    return 0;
}

const char * fusion_model_commit() {
    return "";
}

const char * fusion_model_compiler() {
#if defined(__clang__)
    return "clang";
#elif defined(_MSC_VER)
    return "msvc";
#elif defined(__GNUC__)
    return "gcc";
#else
    return "unknown";
#endif
}

const char * fusion_model_build_target() {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#else
    return "unknown";
#endif
}

const char * fusion_model_build_info() {
    static const std::string info = fusion_common_string_format("%s-%s", fusion_model_compiler(), fusion_model_build_target());
    return info.c_str();
}

void fusion_model_print_build_info(const char * fmt, FILE * file) {
    if (file == nullptr) {
        file = stderr;
    }
    if (fmt != nullptr) {
        std::fprintf(file, "%s", fmt);
    }
    std::fprintf(file, "build info: %s\n", fusion_model_build_info());
}

// ---------------------------------------------------------------------------
// JSON schema to grammar (stub) + GBNF formatting helpers (honest basics)
// ---------------------------------------------------------------------------

std::string fusion_common_json_schema_to_grammar(const fusion_common_json &, bool) {
    FUSION_LOG_WRN("%s", "fusion_common shim: json-schema-to-grammar is not implemented in this slice\n");
    return "";
}

std::string fusion_common_json_schema_to_grammar(const fusion_common_chat_schema_document &) {
    return fusion_common_json_schema_to_grammar(fusion_common_json::object(), false);
}

std::string fusion_common_gbnf_format_literal(const std::string & literal) {
    std::string out = "\"";
    for (char c : literal) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += c;
    }
    out += '"';
    return out;
}

std::string fusion_common_gbnf_format_rule_name(const std::string & name) {
    std::string out;
    for (char c : name) {
        if (std::isalnum((unsigned char) c) || c == '-' || c == '_') {
            out += c;
        } else {
            out += '-';
        }
    }
    if (out.empty()) {
        out = "root";
    }
    return out;
}

std::string fusion_common_build_grammar(const std::function<void(const fusion_common_grammar_builder &)> &, const fusion_common_grammar_options &) {
    return "";
}
