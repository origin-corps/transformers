// Adapted from the pinned upstream model-server sources (tools/server/server-models.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_shim_common.h"
#include "model_shim_misc.h"
#include "model_shim_arg.h"
#include "model_common.h"
#include "model_http.h"
#include "model_models_sched.h"
#include "model_queue.h"

#include <atomic>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

/**
 * state diagram:
 *
 * DOWNLOADING ──► DOWNLOADED ──► (replaced by new instance)
 *
 * UNLOADED ──► LOADING ──► LOADED ◄──── SLEEPING
 *  ▲            │            │               ▲
 *  └───failed───┘            │               │
 *  ▲                         └──sleeping─────┘
 *  └────────unloaded─────────┘
 */
enum fusion_server_model_status {
    FUSION_SERVER_MODEL_STATUS_DOWNLOADING,
    FUSION_SERVER_MODEL_STATUS_INCOMPLETE, // a download that never finished, listed without an instance
    FUSION_SERVER_MODEL_STATUS_DOWNLOADED,
    FUSION_SERVER_MODEL_STATUS_UNLOADED,
    FUSION_SERVER_MODEL_STATUS_LOADING,
    FUSION_SERVER_MODEL_STATUS_LOADED,
    FUSION_SERVER_MODEL_STATUS_SLEEPING
};

enum fusion_server_model_source {
    FUSION_SERVER_MODEL_SOURCE_PRESET,
    FUSION_SERVER_MODEL_SOURCE_MODELS_DIR,
    FUSION_SERVER_MODEL_SOURCE_CACHE,
};

static std::string fusion_server_model_status_to_string(fusion_server_model_status status) {
    switch (status) {
        case FUSION_SERVER_MODEL_STATUS_DOWNLOADING: return "downloading";
        case FUSION_SERVER_MODEL_STATUS_INCOMPLETE:  return "incomplete";
        case FUSION_SERVER_MODEL_STATUS_DOWNLOADED:  return "downloaded";
        case FUSION_SERVER_MODEL_STATUS_UNLOADED:    return "unloaded";
        case FUSION_SERVER_MODEL_STATUS_LOADING:     return "loading";
        case FUSION_SERVER_MODEL_STATUS_LOADED:      return "loaded";
        case FUSION_SERVER_MODEL_STATUS_SLEEPING:    return "sleeping";
        default:                              return "unknown";
    }
}

static std::string fusion_server_model_source_to_string(fusion_server_model_source source) {
    switch (source) {
        case FUSION_SERVER_MODEL_SOURCE_PRESET:     return "preset";
        case FUSION_SERVER_MODEL_SOURCE_MODELS_DIR: return "models_dir";
        case FUSION_SERVER_MODEL_SOURCE_CACHE:      return "cache";
        default:                             return "unknown";
    }
}

struct fusion_server_model_meta {
    fusion_server_model_source source = FUSION_SERVER_MODEL_SOURCE_CACHE;
    fusion_common_preset preset;
    std::string name;
    std::set<std::string> aliases; // additional names that resolve to this model
    std::set<std::string> tags;    // informational tags, not used for routing
    int port = 0;
    fusion_server_model_status status = FUSION_SERVER_MODEL_STATUS_UNLOADED;
    int64_t last_used = 0; // for LRU unloading
    std::vector<std::string> args; // args passed to the model instance, will be populated by render_args()
    fusion_server_json loaded_info; // info to be reflected via /v1/models endpoint ; if in DOWNLOADING state, it should contain download progress info
    fusion_server_json progress; // reflect load or download progress info, if any
    int exit_code = 0; // exit code of the model instance process (only valid if status == FAILED)
    int stop_timeout = 0; // seconds to wait before force-killing the model instance during shutdown
    bool hidden = false; // hidden from GET /models, but still accept if requested
    fusion_server_json architecture = fusion_server_model_architecture_json(false, false, false, {"text"});
    uint32_t n_ctx_train = 0; // trained context, read from the file metadata; 0 when unknown
    std::string architecture_wire; // general.architecture from file metadata; empty when unknown
    bool has_vision = false; // clip.has_vision_encoder in file metadata (GGUF/FQM1/QW01); false when absent
    bool has_audio = false;  // clip.has_audio_encoder in file metadata (GGUF/FQM1/QW01); false when absent

    // only populated with --models-memory-margin, see server_models_sched
    fusion_server_model_memory_info memory = {};

    bool fusion_server_is_ready() const {
        return status == FUSION_SERVER_MODEL_STATUS_LOADED;
    }

    bool is_running() const {
        return status == FUSION_SERVER_MODEL_STATUS_LOADED || status == FUSION_SERVER_MODEL_STATUS_LOADING || status == FUSION_SERVER_MODEL_STATUS_SLEEPING;
    }

    bool fusion_server_is_ready_or_sleep() const {
        return status == FUSION_SERVER_MODEL_STATUS_LOADED || status == FUSION_SERVER_MODEL_STATUS_SLEEPING;
    }

    bool fusion_server_is_failed() const {
        return status == FUSION_SERVER_MODEL_STATUS_UNLOADED && exit_code != 0;
    }

    void fusion_server_update_args(fusion_common_preset_context & ctx_presets, std::string bin_path);
    void fusion_server_update_caps(const fusion_common_params & base);
};

// a download that never finished: the tag it was asked under, the sidecar kinds it
// pulls and the partial files its plan writes
struct fusion_server_unfinished_download {
    std::string                          model;
    std::vector<std::string>             sidecars;
    std::vector<fusion_common_download_partial> partials;
};

// the downloads that never finished, recorded next to the model cache. The cache names
// partial files after their content hash, so this record is the only trace of what is
// still incomplete: it lets a restarted router list, resume or remove them
// a partial another recorded download also writes is never deleted
// these functions are thread-safe
struct fusion_server_unfinished_downloads {
    // read the record an earlier run left
    void load();

    // record a download that starts, replacing an earlier record of the same model,
    // and delete the partials of that record the new plan no longer writes
    void add(const fusion_server_unfinished_download & download);

    // forget a download whose files are complete
    void fusion_server_forget(const std::string & model);

    // forget a download and delete its partials; returns false when it is not recorded
    bool remove(const std::string & model);

    // drop the sidecar `kind` from a download and delete its partials; returns false
    // when the download is not recorded with that kind
    bool fusion_server_remove_sidecar(const std::string & model, const std::string & kind);

    // every recorded download
    std::vector<fusion_server_unfinished_download> fusion_server_get_all();

private:
    std::mutex mutex;
    std::vector<fusion_server_unfinished_download> downloads;

    // write the record back; callers hold the mutex
    void fusion_server_save();

    // delete the partials of `parts` no recorded download writes; callers hold the mutex
    void fusion_server_delete_partials(const std::vector<fusion_common_download_partial> & parts);
};

// broadcasts model events to the clients of GET /models/sse, used by both router and single-model mode
struct fusion_server_models_sse {
    // send the last event to each new client, for single-model mode where GET /models is unavailable while loading
    const bool replay_last;

    fusion_server_models_sse(bool replay_last = false) : replay_last(replay_last) {}

    // thread-safe
    void notify(const std::string & event, const std::string & model_id, const fusion_server_json & data = nullptr);

    // handler for GET /models/sse, a client is disconnected once should_stop() returns true
    fusion_server_http_context::fusion_server_handler_t fusion_server_make_handler(std::function<bool()> fusion_server_should_stop);

private:
    std::mutex      mutex;
    fusion_server_json            last_event;
    fusion_server_response queue;
};

struct fusion_server_models_routes;
struct fusion_server_monitor; // defined in server-models.cpp

struct fusion_server_models {
    friend struct fusion_server_models_routes;
    friend struct fusion_server_models_sched;
    friend struct fusion_server_monitor;

private:
    struct fusion_server_instance_t {
        std::shared_ptr<fusion_server_subproc> subproc; // shared with the monitor thread
        fusion_server_model_meta meta;
        int req_count = 0; // number of active proxy requests
        bool download_stop_requested = false; // a client asked the download to stop (pause or cancel)

        // ask the child to exit (it handles the command on its stdin, see server_role::setup)
        void fusion_server_request_exit() const;
    };

    std::mutex mutex;
    std::condition_variable cv;
    std::map<std::string, fusion_server_instance_t> mapping;

    // models asked to stop, still counted as running until the monitor records their exit
    std::set<std::string> stopping_models;

    // downloads that never finished, with the sidecar kinds they pull
    fusion_server_unfinished_downloads unfinished_downloads;

    // set to true while load_models() is executing a reload; load() will wait until clear
    bool is_reloading = false;

    // if true, the next get_meta() will trigger a reload of model list
    bool need_reload = false;

    // models marked with load-on-startup, unset once load_startup_models() drains it
    // no value means the startup phase is over, so a reload must not queue anything
    std::optional<std::vector<std::string>> startup_models{std::in_place};

    // conv_id -> model name that currently serves its stream session, lets the resumable stream
    // routes go straight to the owning child instead of polling every one. populated when
    // proxy_request forwards a POST carrying an X-Conversation-Id. best effort: a stale entry just
    // makes the child answer not found and the client recovers. owns its lock, one mutex per struct
    struct fusion_server_conv_model_tracker {
        // returns the ticket of this registration, 0 when nothing was registered. erasing or
        // replacing the entry invalidates the ticket, which is how a stop cancels a request
        // parked in the model load wait
        uint64_t fusion_server_remember(const std::string & conv_id, const std::string & model) {
            if (conv_id.empty() || model.empty()) {
                return 0;
            }
            std::lock_guard<std::mutex> lock(mu);
            uint64_t ticket = next_ticket++;
            map[conv_id] = { model, ticket };
            return ticket;
        }

        // false means a stop erased the entry or a newer request replaced it
        bool alive(const std::string & conv_id, uint64_t ticket) {
            std::lock_guard<std::mutex> lock(mu);
            auto it = map.find(conv_id);
            return it != map.end() && it->second.ticket == ticket;
        }

        std::optional<std::string> fusion_server_lookup(const std::string & conv_id) {
            if (conv_id.empty()) {
                return std::nullopt;
            }
            std::lock_guard<std::mutex> lock(mu);
            auto it = map.find(conv_id);
            if (it == map.end()) {
                return std::nullopt;
            }
            return it->second.model;
        }

        void fusion_server_forget(const std::string & conv_id) {
            if (conv_id.empty()) {
                return;
            }
            std::lock_guard<std::mutex> lock(mu);
            map.erase(conv_id);
        }

      private:
        struct fusion_server_entry_t {
            std::string model;
            uint64_t    ticket;
        };
        std::mutex                               mu;
        uint64_t                                 next_ticket = 1;
        std::unordered_map<std::string, fusion_server_entry_t> map;
    };

    fusion_common_preset_context ctx_preset;

    fusion_common_params base_params;
    std::string bin_path;
    std::vector<std::string> base_env;
    fusion_common_preset base_preset; // base preset from fusion model-server CLI args

    // request queue (models_max) and memory accounting
    std::unique_ptr<fusion_server_models_sched> sched;

    // if true, add some delay to simulate works (useful for testing)
    bool debug_fake_timing = false;

    void fusion_server_update_meta(const std::string & name, const fusion_server_model_meta & meta);

    // not thread-safe, caller must hold mutex
    void fusion_server_add_model(fusion_server_model_meta && meta);

    // ask the monitor to stop a running instance; send_exit is false for a child that was already force-killed
    // not thread-safe, caller must hold mutex
    void fusion_server_request_stop(const std::string & name, bool send_exit = true);

    // let the monitor watch a child; kill_after > 0 force-kills it after that many seconds
    void fusion_server_watch_child(const std::string & name, std::shared_ptr<fusion_server_subproc> proc, fusion_server_role_type role, int port, int kill_after = 0);

    // called by the monitor once a child exited and was reaped
    void fusion_server_on_child_exit(const std::string & name, const std::shared_ptr<fusion_server_subproc> & proc, fusion_server_role_type role, int exit_code);

    // notify SSE clients
    void fusion_server_notify_sse(const std::string & event, const std::string & model_id, const fusion_server_json & data = nullptr);

public:
    // conv_id -> model tracker for the resumable stream routes, owns its lock
    fusion_server_conv_model_tracker conv_models;

    fusion_server_models(const fusion_common_params & params, int argc, char ** argv);
    ~fusion_server_models();

    fusion_server_models_sse sse; // for real-time updates via SSE endpoint

    // (re-)load the list of models from various sources and prepare the metadata mapping
    // - if this is called the first time, simply populate the metadata
    // - if this is called subsequently (e.g. when refreshing from disk):
    //   - if a model is running but updated or removed from the source, it will be unloaded
    //   - if a model is not running, it will be added or updated according to the source
    void fusion_server_load_models();

    // lazy-load startup_models, to be called after main() setup phase
    void fusion_server_load_startup_models();

    // check if a model instance exists (thread-safe)
    bool fusion_server_has_model(const std::string & name);

    // downloads that never finished, with their sidecar kinds (thread-safe)
    std::vector<fusion_server_unfinished_download> fusion_server_unfinished_downloads_get();

    // drop a download that will never be resumed, its record and its partial files;
    // throws for a name that is not recorded (thread-safe)
    void fusion_server_unfinished_downloads_remove(const std::string & name);

    // remove the sidecar `kind` of a model that is not in use, its files and partials (thread-safe)
    bool fusion_server_remove_sidecar(const std::string & name, const std::string & kind);

    // return a copy of model metadata (thread-safe)
    std::optional<fusion_server_model_meta> fusion_server_get_meta(const std::string & name);

    // return a copy of all model metadata (thread-safe)
    std::vector<fusion_server_model_meta> fusion_server_get_all_meta();

    struct fusion_server_load_options {
        fusion_server_role_type role = FUSION_SERVER_ROLE_INSTANCE;
        // used for spawning a downloading child process
        std::optional<fusion_server_model_meta> custom_meta = std::nullopt;
        // download mode: the sidecar kinds pulled with the model, as -hf would, and
        // the partial files the download plan writes
        std::vector<std::string>             sidecars;
        std::vector<fusion_common_download_partial> partials;
    };

    // load and unload model instances
    // these functions are thread-safe
    void load(const std::string & name);
    void load(const std::string & name, const fusion_server_load_options & opts);
    void fusion_server_unload(const std::string & name);
    void fusion_server_unload_all();

    struct fusion_server_update_status_args {
        fusion_server_model_status status;
        int exit_code = 0; // only valid if status == UNLOADED
        fusion_server_json loaded_info = nullptr;
        fusion_server_json progress = nullptr;
        std::optional<fusion_server_model_memory> memory = std::nullopt; // what the instance allocated, sent with READY
    };
    // update the status of a model instance (thread-safe)
    // also send SSE notification to /models/sse endpoint
    void fusion_server_update_status(const std::string & name, const fusion_server_update_status_args & args);
    void fusion_server_update_download_progress(const std::string & name, const fusion_common_download_progress & progress, bool done, bool ok = true);

    // remove a cache model from disk and update the list (thread-safe)
    // note: only cache models can be removed; returns false if the model doesn't exist or is not a cache model
    bool remove(const std::string & name);

    // wait until the model instance is fully loaded (thread-safe)
    // note: predicate is called while holding the lock
    // return when the model no longer in "loading" state
    void wait(const std::string & name, std::function<bool(const fusion_server_model_meta &)> predicate);
    void wait(std::unique_lock<std::mutex> & lk, const std::string & name, std::function<bool(const fusion_server_model_meta &)> predicate);

    // ensure the model is in ready state (thread-safe)
    // return false if model is ready
    // otherwise, load the model and blocking wait until it's ready, then return true (meta may need to be refreshed)
    // if models_max is reached, the request waits in a queue until a slot frees up
    // throws if the load fails, or if should_stop fires while waiting
    bool fusion_server_ensure_model_ready(const std::string & name, const std::function<bool()> & fusion_server_should_stop = nullptr);

    // proxy an HTTP request to the model instance
    fusion_server_http_res_ptr fusion_server_proxy_request(const fusion_server_http_req & req, const std::string & method, const std::string & name, bool update_last_used, bool detached = false);
    // forward a websocket connection to the child, returns when either side closes
    void fusion_server_proxy_ws(const fusion_server_http_req & req, fusion_server_http_context::fusion_server_ws_conn & conn, const std::string & name);

    // handle message sent from server_role::notify_to_router()
    // raw input must starts with CMD_CHILD_TO_ROUTER_STATE, followed by a JSON string
    // called from the monitor thread
    // payload per state:
    //     state = downloading -> payload = {url, downloaded, total}, or {result: "download_finished" | "download_failed"} to end it
    //     state = loading     -> payload = {stages, current, value} progress, shown as "progress" in /models
    //     state = ready       -> payload = model_info (json) with a "memory" field, or {} if wakeup from sleeping
    //     state = sleeping    -> payload = {}
    //     state = measuring   -> payload = {result: "measured", min, max} or {result: "failed", error}
    void fusion_server_handle_child_state(const std::string & name, fusion_server_role_type role, const std::string & raw_input);

private:
    // end the download feed of an instance that pulls files while loading (thread-safe)
    void fusion_server_finish_instance_download(const std::string & name, bool ok);

    // one thread watching every child; keep last, the destructor joins the thread
    std::unique_ptr<fusion_server_monitor> monitor;
};

struct fusion_server_models_routes {
    fusion_common_params params;
    fusion_server_json ui_settings = fusion_server_json::object();     // Primary: new name
    std::atomic<bool> stopping = false;    // for graceful disconnecting SSE clients during shutdown
    fusion_server_models models;
    fusion_server_models_routes(const fusion_common_params & params, int argc, char ** argv)
            : params(params), models(params, argc, argv) {
        const std::string & cfg = this->params.ui_config_json;
        if (!cfg.empty()) {
            try {
                fusion_server_json json_settings = fusion_server_json::parse(cfg);
                ui_settings = json_settings;
            } catch (const std::exception & e) {
                FUSION_LOG_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                throw;
            }
        }
        fusion_server_init_routes();
    }

    void fusion_server_init_routes();
    // handlers using lambda function, so that they can capture `this` without `std::bind`
    fusion_server_http_context::fusion_server_handler_t get_router_props;
    fusion_server_http_context::fusion_server_handler_t proxy_get;
    fusion_server_http_context::fusion_server_handler_t proxy_post;
    fusion_server_http_context::fusion_server_ws_handler_t fusion_server_proxy_ws;

    fusion_server_http_context::fusion_server_handler_t get_router_models;
    fusion_server_http_context::fusion_server_handler_t post_router_models_load;
    fusion_server_http_context::fusion_server_handler_t post_router_models_unload;
    // management API
    fusion_server_http_context::fusion_server_handler_t get_router_models_sse;
    fusion_server_http_context::fusion_server_handler_t post_router_models;
    fusion_server_http_context::fusion_server_handler_t del_router_models;

    // router side handlers for the resumable streaming routes. each resolves the child that owns
    // a conversation through the conv_id -> model map, no probing or fan out
    fusion_server_http_context::fusion_server_handler_t router_stream_get;
    fusion_server_http_context::fusion_server_handler_t router_streams_lookup;
    fusion_server_http_context::fusion_server_handler_t router_stream_delete;
};

/**
 * A simple HTTP proxy that forwards requests to another server
 * and relays the responses back.
 */
struct fusion_server_http_proxy : fusion_server_http_res {
    std::function<void()> fusion_server_cleanup = nullptr;
    fusion_server_http_proxy(const std::string & method,
                      const std::string & scheme,
                      const std::string & host,
                      int port,
                      const std::string & path,
                      const std::map<std::string, std::string> & headers,
                      const std::string & body,
                      const std::map<std::string, fusion_server_uploaded_file> & files,
                      const std::function<bool()> fusion_server_should_stop,
                      int32_t timeout_read,
                      int32_t timeout_write,
                      const std::string & resolved_addr = "" // if set: connect to this address only, do not follow redirects
                      );
    ~fusion_server_http_proxy() {
        if (fusion_server_cleanup_pipes) {
            fusion_server_cleanup_pipes();
        }
        if (fusion_server_cleanup) {
            fusion_server_cleanup();
        }
    }
private:
    std::function<void()> fusion_server_cleanup_pipes = nullptr;
    std::thread thread;
    struct fusion_server_msg_t {
        std::map<std::string, std::string> headers;
        int status = 0;
        std::string data;
        std::string content_type;
    };
};
