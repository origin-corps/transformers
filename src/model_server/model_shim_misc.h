#pragma once

// FUSION-SERVER-SHIM (L3 debt): remaining fusion_common surface consumed by
// the model server — HF cache, downloads, HTTP client helpers, memory-fit
// reporting, speculative decoding state, subprocess spawning (disabled
// mode), base64, SHA-256, build info, and JSON-schema-to-grammar. URL
// parsing and the free-port probe are real; downloads/model resolution
// throw or return empty (no network layer in this slice). The common
// slice (L5) replaces this header.

#include "model_shim_common.h"

// The HTTP client surface lives here (as in the pinned upstream http
// header); the cors-proxy translation unit uses httplib::Client through it.
#include <cpp-httplib/httplib.h>

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// hf cache
// ---------------------------------------------------------------------------

namespace hf_cache {

struct hf_file {
    std::string path;
    std::string url;
    std::string local_path;
    std::string final_path;
    std::string oid;
    std::string repo_id;
};

using hf_files = std::vector<hf_file>;

hf_files get_repo_files(const std::string & repo_id, const std::string & token);
hf_files get_cached_files(const std::string & repo_id = {});
std::string get_lock_path(const std::string & repo_id, const std::string & oid);
hf_file finalize_file(const hf_file & file, const std::function<bool()> & keep_waiting = {});
bool remove_cached_repo(const std::string & repo_id);
std::string get_cache_path();

} // namespace hf_cache

// ---------------------------------------------------------------------------
// downloads
// ---------------------------------------------------------------------------

struct fusion_common_params_model;

using fusion_common_header = std::pair<std::string, std::string>;
using fusion_common_header_list = std::vector<fusion_common_header>;

struct fusion_common_download_progress {
    std::string url;
    size_t downloaded = 0;
    size_t total = 0;
    bool cached = false;
};

class fusion_common_download_callback {
  public:
    virtual ~fusion_common_download_callback() = default;
    virtual void on_start(const fusion_common_download_progress & p) = 0;
    virtual void on_update(const fusion_common_download_progress & p) = 0;
    virtual void on_done(const fusion_common_download_progress & p, bool ok) = 0;
    virtual bool is_cancelled() const { return false; }
};

struct fusion_common_remote_params {
    fusion_common_header_list headers;
    long timeout = 0;
    long max_size = 0;
    std::function<std::string(const std::string & host)> resolve_host;
};

std::pair<long, std::vector<char>> fusion_common_remote_get_content(const std::string & url, const fusion_common_remote_params & params);
std::pair<std::string, std::string> fusion_common_download_split_repo_tag(const std::string & hf_repo_with_tag);

struct fusion_common_cached_model_info {
    std::string repo;
    std::string tag;
    std::string to_string() const { return repo + ":" + tag; }
};

struct fusion_common_download_opts {
    std::string bearer_token;
    fusion_common_header_list headers;
    bool offline = false;
    bool download_mmproj = false;
    bool download_mtp = false;
    bool download_eagle3 = false;
    bool download_dflash = false;
    bool download_dspark = false;
    fusion_common_download_callback * callback = nullptr;
};

struct fusion_common_download_task {
    fusion_common_download_opts opts;
    std::string url;
    std::string local_path;
    std::function<void()> on_done;
    bool is_hf = false;
    std::string lock_path;
    std::string alt_path;

    fusion_common_download_task() = default;
    fusion_common_download_task(hf_cache::hf_file f, const fusion_common_download_opts & opts_, std::function<void()> on_done_ = nullptr)
        : opts(opts_), url(f.url), local_path(f.local_path), on_done(std::move(on_done_)), is_hf(true),
          lock_path(hf_cache::get_lock_path(f.repo_id, f.oid)), alt_path(f.final_path) {}
};

void fusion_common_download_run_tasks(const std::vector<fusion_common_download_task> & tasks);
std::vector<std::string> fusion_common_download_get_all_parts(const std::string & url);
std::vector<fusion_common_cached_model_info> fusion_common_list_cached_models();
std::string fusion_common_download_resolve_path(const std::string & hf_repo_with_tag, const std::string & hf_file = "");
int fusion_common_download_file_single(const std::string & url, const std::string & path, const fusion_common_download_opts & opts = {}, bool skip_etag = false, const std::string & lock_path = "", const std::string & alt_path = "");
std::string fusion_common_docker_resolve_model(const std::string & docker);
bool fusion_common_download_remove(const std::string & hf_repo_with_tag);
bool fusion_common_download_remove_sidecars(const std::string & hf_repo_with_tag, const fusion_common_download_opts & opts);

struct fusion_common_download_hf_plan {
    hf_cache::hf_file primary;
    hf_cache::hf_files model_files;
    hf_cache::hf_file mmproj;
    hf_cache::hf_file mtp;
    hf_cache::hf_file eagle3;
    hf_cache::hf_file dflash;
    hf_cache::hf_file dspark;
    hf_cache::hf_file preset;
};
fusion_common_download_hf_plan fusion_common_download_get_hf_plan(const fusion_common_params_model & model, const fusion_common_download_opts & opts);

struct fusion_common_download_sidecar {
    const char * name;
    const char * keyword;
    bool draft;
    bool fusion_common_download_opts::* opt;
    hf_cache::hf_file fusion_common_download_hf_plan::* file;
};

const std::vector<fusion_common_download_sidecar> & fusion_common_download_sidecars();
bool fusion_common_download_opts_add_sidecar(fusion_common_download_opts & opts, const std::string & kind);
std::vector<std::string> fusion_common_download_plan_sidecars(const fusion_common_download_hf_plan & plan);

struct fusion_common_download_partial {
    std::string kind;
    std::string path;
};
std::vector<fusion_common_download_partial> fusion_common_download_plan_partials(const fusion_common_download_hf_plan & plan);

// ---------------------------------------------------------------------------
// HTTP client helpers (URL logic is real; only what the server consumes)
// ---------------------------------------------------------------------------

struct fusion_common_http_url {
    std::string scheme;
    std::string user;
    std::string password;
    std::string host;
    int port = 0;
    std::string path;
};

inline std::string fusion_common_http_format_host(const std::string & host) {
    return host.find(':') != std::string::npos ? "[" + host + "]" : host;
}

fusion_common_http_url fusion_common_http_parse_url(const std::string & url);
std::string fusion_common_http_resolve_location(const std::string & base_url, const std::string & location);
bool fusion_common_http_is_loopback(const std::string & host);
bool fusion_common_http_proxy_bypass(const std::string & no_proxy, const std::string & host);
int fusion_common_http_get_free_port();

// ---------------------------------------------------------------------------
// memory fit reporting (stubs)
// ---------------------------------------------------------------------------

struct fusion_common_memory_breakdown_row {
    enum kind_t { DEVICE, HOST, BUFFER_TYPE };
    kind_t kind = DEVICE;
    std::string name;
    std::string description;
    int64_t total = 0;
    int64_t free = 0;
    size_t model = 0;
    size_t context = 0;
    size_t compute = 0;
};

struct fusion_common_memory_reports {
    uint32_t n_ctx_train = 0;
    uint32_t n_ctx_max = 0;
    uint32_t n_ctx_min = 0;
    std::vector<fusion_common_memory_breakdown_row> info_max;
    std::vector<fusion_common_memory_breakdown_row> info_min;
};

struct fusion_common_device_memory_data {
    int64_t total = 0;
    int64_t free = 0;
    size_t model = 0;
    size_t context = 0;
    size_t compute = 0;
};
using fusion_common_device_memory_data_vec = std::vector<fusion_common_device_memory_data>;

void fusion_common_memory_breakdown_print(const fusion_model_context * ctx);
std::vector<fusion_common_memory_breakdown_row> fusion_common_memory_breakdown_rows(const fusion_model_context * ctx);
fusion_common_memory_reports fusion_common_measure_memory(fusion_common_params & params);

// ---------------------------------------------------------------------------
// speculative decoding (state stubs)
// ---------------------------------------------------------------------------

struct fusion_common_speculative;

std::string fusion_common_speculative_type_name_str(const std::vector<fusion_common_speculative_type> & types);
const char * fusion_common_speculative_all_types_str();
std::vector<fusion_common_speculative_type> fusion_common_speculative_types_from_names(const std::vector<std::string> & names);
std::vector<fusion_common_speculative_type> fusion_common_speculative_types_from_gguf(const std::string & path);
fusion_common_speculative_type fusion_common_speculative_type_from_name(const std::string & name);
std::string fusion_common_speculative_type_to_str(fusion_common_speculative_type type);
int32_t fusion_common_speculative_n_max(const fusion_common_params_speculative * spec);
int32_t fusion_common_speculative_n_max(const fusion_common_speculative * spec);
std::vector<double> fusion_common_speculative_synth_rates_resolve(const fusion_common_params_speculative * spec, int32_t n_max);
const std::vector<double> & fusion_common_speculative_get_synth_probs(const fusion_common_speculative * spec);
fusion_common_params fusion_common_base_params_to_speculative(const fusion_common_params & params);

struct fusion_common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};
fusion_common_speculative_output_limits fusion_common_speculative_get_output_limits(int32_t n_batch, int32_t n_parallel, int32_t n_draft);
bool fusion_common_speculative_are_compatible(const fusion_model * model_tgt, const fusion_model * model_dft);

fusion_common_speculative * fusion_common_speculative_init(fusion_common_params_speculative & params, uint32_t n_seq);
void fusion_common_speculative_free(fusion_common_speculative * spec);

struct fusion_common_speculative_draft_params {
    bool drafting = false;
    int32_t n_max = -1;
    fusion_model_pos pos0 = 0;
    fusion_model_token id_last = FUSION_MODEL_TOKEN_NULL;
    const fusion_model_tokens * prompt = nullptr;
    fusion_model_tokens * result = nullptr;
    std::vector<std::vector<fusion_model_token_data>> * result_q = nullptr;
    float temp = 1.0f;
    uint32_t seed = FUSION_MODEL_DEFAULT_SEED;
};

fusion_common_speculative_draft_params & fusion_common_speculative_get_draft_params(fusion_common_speculative * spec, fusion_model_seq_id seq_id);
void fusion_common_speculative_begin(fusion_common_speculative * spec, fusion_model_seq_id seq_id, const fusion_model_tokens & prompt);
bool fusion_common_speculative_process(fusion_common_speculative * spec, const fusion_common_batch & batch);
void fusion_common_speculative_draft(fusion_common_speculative * spec);
void fusion_common_speculative_accept(fusion_common_speculative * spec, fusion_model_seq_id, uint16_t n_accepted);
bool fusion_common_speculative_get_state(fusion_common_speculative * spec, fusion_model_seq_id seq_id, std::vector<uint8_t> & data);
void fusion_common_speculative_set_state(fusion_common_speculative * spec, fusion_model_seq_id seq_id, const std::vector<uint8_t> & data);
void fusion_common_speculative_print_stats(const fusion_common_speculative * spec);

struct fusion_common_speculative_deleter {
    void operator()(fusion_common_speculative * s) { fusion_common_speculative_free(s); }
};
using fusion_common_speculative_ptr = std::unique_ptr<fusion_common_speculative, fusion_common_speculative_deleter>;

struct fusion_common_speculative_init_result {
    fusion_common_speculative_init_result(fusion_common_params & params, fusion_model * model_tgt, fusion_model_context * ctx_tgt);
    ~fusion_common_speculative_init_result();
    fusion_common_speculative_init_result(const fusion_common_speculative_init_result &) = delete;
    fusion_common_speculative_init_result & operator=(const fusion_common_speculative_init_result &) = delete;
    fusion_model * model();
    fusion_model_context * context();

  private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
using fusion_common_speculative_init_result_ptr = std::unique_ptr<fusion_common_speculative_init_result>;
fusion_common_speculative_init_result_ptr fusion_common_speculative_init_from_params(fusion_common_params & params, fusion_model * model_tgt, fusion_model_context * ctx_tgt);

// ---------------------------------------------------------------------------
// subprocess (real child-process spawning over the vendored sheredom
// subprocess header, third_party/sheredom; the implementation section is
// compiled once in model_shim_misc.cpp)
// ---------------------------------------------------------------------------

#include <sheredom/subprocess.h>

struct fusion_common_subproc {
    fusion_common_subproc() = default;
    ~fusion_common_subproc();
    fusion_common_subproc(const fusion_common_subproc &) = delete;
    fusion_common_subproc & operator=(const fusion_common_subproc &) = delete;

    // spawn a child process; if env is non-empty it replaces the child's environment
    bool create(const std::vector<std::string> & args, int options, const std::vector<std::string> & env = {}, const char * cwd = nullptr);
    bool alive();
    static bool is_supported();
    FILE * stdin_file();
    FILE * stdout_file();
    FILE * stderr_file();
    void close_stdin();
    void terminate();
    int join();

  private:
    subprocess_s proc {};
    bool is_created = false;
    bool has_handle() const;
};

// ---------------------------------------------------------------------------
// base64 / hash / build info / grammar helpers
// ---------------------------------------------------------------------------

std::string fusion_common_base64_decode(const std::string & input);
std::string fusion_common_base64_encode(const std::string & input);

// Namespace spelling used by the translated server call sites.
namespace base64 {
std::string encode(const char * data, size_t size);
std::string encode(const std::string & input);
std::string decode(const std::string & input);
} // namespace base64
std::array<uint8_t, 32> fusion_common_hash_sha256(const void * data, size_t len);
std::string fusion_common_hash_sha256_hex(const void * data, size_t len);

int fusion_model_build_number();
const char * fusion_model_commit();
const char * fusion_model_compiler();
const char * fusion_model_build_target();
const char * fusion_model_build_info();
void fusion_model_print_build_info(const char * fmt, FILE * file = stderr);

struct fusion_common_chat_schema {
    fusion_common_json schema;
};
struct fusion_common_chat_schema_document {
    fusion_common_chat_schema root;
};

std::string fusion_common_json_schema_to_grammar(const fusion_common_json & schema, bool force_gbnf = false);
std::string fusion_common_json_schema_to_grammar(const fusion_common_chat_schema_document & schema);

struct fusion_common_grammar_builder {
    std::function<std::string(const std::string &, const std::string &)> add_rule;
    std::function<std::string(const std::string &, const fusion_common_chat_schema &)> add_schema;
};
struct fusion_common_grammar_options {
    bool dotall = false;
};

std::string fusion_common_gbnf_format_literal(const std::string & literal);
std::string fusion_common_gbnf_format_rule_name(const std::string & name);
std::string fusion_common_build_grammar(const std::function<void(const fusion_common_grammar_builder &)> & cb, const fusion_common_grammar_options & options = {});
