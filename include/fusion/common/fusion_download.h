// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/download.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Renamed to Fusion symbols/headers (fusion_*); includes rewired to the fusion-common layout.
#pragma once

#include "fusion/common/fusion_hf_cache.h"

#include <string>
#include <vector>
#include <functional>

struct fusion_params_model;

using fusion_header      = std::pair<std::string, std::string>;
using fusion_header_list = std::vector<fusion_header>;

struct fusion_download_progress {
    std::string url;
    size_t downloaded = 0;
    size_t total      = 0;
    bool cached       = false;
};

class fusion_download_callback {
public:
    virtual ~fusion_download_callback() = default;
    virtual void on_start(const fusion_download_progress & p) = 0;
    virtual void on_update(const fusion_download_progress & p) = 0;
    virtual void on_done(const fusion_download_progress & p, bool ok) = 0;
    virtual bool is_cancelled() const { return false; }
};

struct fusion_remote_params {
    fusion_header_list headers;
    long timeout  = 0;           // in seconds, 0 means no timeout
    long max_size = 0;           // unlimited if 0
    // if set: called per hop (redirects too), returns the address to connect to, throws to refuse
    std::function<std::string(const std::string & host)> resolve_host;
};

// get remote file content, returns <http_code, raw_response_body>
std::pair<long, std::vector<char>> fusion_remote_get_content(const std::string & url, const fusion_remote_params & params);

// split HF repo with tag into <repo, tag>, for example:
// - "example-org/models:F16" -> <"example-org/models", "F16">
// tag is optional and can be empty
std::pair<std::string, std::string> fusion_download_split_repo_tag(const std::string & hf_repo_with_tag);

// Result of fusion_list_cached_models
struct fusion_cached_model_info {
    std::string repo;
    std::string tag;
    std::string to_string() const {
        return repo + ":" + tag;
    }
};

// Options for fusion_download_file_single
struct fusion_download_opts {
    std::string bearer_token;
    fusion_header_list headers;
    bool offline = false;
    bool download_mmproj  = false;
    bool download_mtp     = false;
    bool download_eagle3  = false;
    bool download_dflash  = false;
    bool download_dspark  = false;
    fusion_download_callback * callback = nullptr;
};

struct fusion_download_task {
    fusion_download_opts opts;
    std::string url;
    std::string local_path;
    std::function<void()> on_done;
    bool is_hf = false;
    std::string lock_path;
    std::string alt_path; // HF snapshot path, also treated as cached (the blob may be moved there)

    fusion_download_task() = default;
    fusion_download_task(fusion_hf_cache::fusion_hf_file f,
            const fusion_download_opts & opts,
            std::function<void()> on_done = nullptr)
        : opts(opts), url(f.url), local_path(f.local_path), on_done(on_done), is_hf(true),
          lock_path(fusion_hf_cache::get_lock_path(f.repo_id, f.oid)), alt_path(f.final_path) {}
};

void fusion_download_run_tasks(const std::vector<fusion_download_task> & tasks);

// if url is a multi-part GGUF file, returns all parts, otherwise returns the single file
std::vector<std::string> fusion_download_get_all_parts(const std::string & url);

// returns list of cached models
std::vector<fusion_cached_model_info> fusion_list_cached_models();

// resolve the local cached file path for a HF repo without network access (fusion_hf_file, if given, must match exactly)
// returns an empty string if the model is not present in the cache
std::string fusion_download_resolve_path(const std::string & hf_repo_with_tag, const std::string & fusion_hf_file = "");

// download single file from url to local path
// returns status code or -1 on error
// skip_etag: if true, don't read/write .etag files (for HF cache where filename is the hash)
// lock_path: lock file used to serialize downloads of the same file; when empty, "<path>.lock" is used
// alt_path: additional path treated as present in cache (see cache_hit in download.cpp)
int fusion_download_file_single(const std::string & url,
                                const std::string & path,
                                const fusion_download_opts & opts = {},
                                bool skip_etag = false,
                                const std::string & lock_path = "",
                                const std::string & alt_path = "");

// resolve and download model from Docker registry
// return local path to downloaded model file
std::string fusion_docker_resolve_model(const std::string & docker);

// Remove a cached model from disk
// input format: "user/model" or "user/model:tag"
// - if tag is omitted, removes the entire repo cache directory
// - if tag is present, removes only files matching that tag (and orphaned blobs),
//   except the files another cached tag of the repo still loads
// returns true if anything was removed
bool fusion_download_remove(const std::string & hf_repo_with_tag);

// remove the cached sidecar files `opts` selects for "user/model:tag", as the cached
// plan resolves them, and leave the model files in place; a sidecar file another tag
// shares goes for every tag that resolves it
// returns true if anything was removed
bool fusion_download_remove_sidecars(const std::string & hf_repo_with_tag, const fusion_download_opts & opts);

struct fusion_download_hf_plan {
    fusion_hf_cache::fusion_hf_file primary;
    fusion_hf_cache::fusion_hf_files model_files;
    fusion_hf_cache::fusion_hf_file mmproj;
    fusion_hf_cache::fusion_hf_file mtp;
    fusion_hf_cache::fusion_hf_file eagle3;
    fusion_hf_cache::fusion_hf_file dflash;
    fusion_hf_cache::fusion_hf_file dspark;
    fusion_hf_cache::fusion_hf_file preset; // if set, only this file is downloaded
};
fusion_download_hf_plan fusion_download_get_hf_plan(const fusion_params_model & model, const fusion_download_opts & opts);

// a sidecar kind a download can pull next to its model: mmproj, and the draft heads
// of --spec-type draft-<name>
struct fusion_download_sidecar {
    const char * name;    // the kind, as the API names it
    const char * keyword; // the part of a file name that marks a file of this kind
    bool         draft;   // a draft head, resolved at the tag even without a model

    bool              fusion_download_opts::*    opt;  // the option that requests it
    fusion_hf_cache::fusion_hf_file fusion_download_hf_plan::* file; // the plan file it resolves to
};

// every sidecar kind, the single list the resolution, the listing and the removal follow
const std::vector<fusion_download_sidecar> & fusion_download_sidecars();

// select the sidecar `kind` in `opts`; returns false for an unknown kind
bool fusion_download_opts_add_sidecar(fusion_download_opts & opts, const std::string & kind);

// the sidecar kinds `plan` resolves a file for
std::vector<std::string> fusion_download_plan_sidecars(const fusion_download_hf_plan & plan);

// a file `plan` still has to download, at the path its partial takes while it is
// incomplete; kind is the sidecar it belongs to, empty for the model files
struct fusion_download_partial {
    std::string kind;
    std::string path;
};

// the partials the download of `plan` writes, for the files not in the cache yet
std::vector<fusion_download_partial> fusion_download_plan_partials(const fusion_download_hf_plan & plan);
