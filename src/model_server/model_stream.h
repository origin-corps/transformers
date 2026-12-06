// Adapted from the pinned upstream model-server sources (tools/server/server-stream.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_http.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// streaming buffer for one generation, survives HTTP disconnect. the producer appends SSE bytes,
// readers drain from any offset via read_from. keyed by conversation_id, one conv = one live session

enum class fusion_server_stream_read_status {
    OK,
    FUSION_SERVER_OFFSET_LOST,
};

struct fusion_server_stream_session {
    std::string conversation_id;
    int64_t     started_ts; // unix seconds at construction

    fusion_server_stream_session(std::string conversation_id_, size_t max_bytes_);
    fusion_server_stream_session(const fusion_server_stream_session &)             = delete;
    fusion_server_stream_session & operator=(const fusion_server_stream_session &) = delete;

    bool append(const char * data, size_t len);

    void fusion_server_finalize();

    // drain from offset into sink, blocking for more bytes or finalize. OFFSET_LOST if offset
    // fell below the dropped prefix
    fusion_server_stream_read_status fusion_server_read_from(size_t offset,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & fusion_server_should_stop);

    // append what is buffered from offset to out without waiting. OFFSET_LOST if offset fell below the dropped prefix
    fusion_server_stream_read_status fusion_server_read_available(size_t offset, std::string & out) const;

    bool    fusion_server_is_done() const;
    bool    is_cancelled() const;
    size_t  fusion_server_total_size() const;     // bytes that ever entered the session
    size_t  fusion_server_dropped_prefix() const; // bytes evicted from the front due to cap
    int64_t fusion_server_completed_at() const;   // 0 while alive, unix seconds after finalize

    void fusion_server_cancel();

private:
    mutable std::mutex      mu;
    std::condition_variable cv;
    std::vector<char>       buffer;
    size_t                  prefix_dropped;
    size_t                  cap_bytes;
    bool                    done;
    std::atomic<bool>       cancelled; // polled lock-free by the should_stop closure, no mu
    int64_t                 completed_ts;
};

using fusion_server_stream_session_ptr = std::shared_ptr<fusion_server_stream_session>;

// base of the producer/consumer pipe ends. virtual dtor so each runs its own teardown:
// the producer finalizes the session, the consumer leaves it untouched
struct fusion_server_stream_pipe {
    virtual ~fusion_server_stream_pipe() = default;

    bool is_cancelled() const;

protected:
    explicit fusion_server_stream_pipe(fusion_server_stream_session_ptr session);

    fusion_server_stream_session_ptr session_;
};

// producer end: writes chunks into the ring buffer and owns the session lifetime, finalizing it
// on destruction.
struct fusion_server_stream_pipe_producer : fusion_server_stream_pipe {
    ~fusion_server_stream_pipe_producer() override;

    bool write(const char * data, size_t len);

    static fusion_server_stream_pipe_producer * create(fusion_server_stream_session_ptr session);

private:
    explicit fusion_server_stream_pipe_producer(fusion_server_stream_session_ptr session);
};

void fusion_server_stream_session_manager_start();
void fusion_server_stream_session_manager_stop();

// route handler factories wired under /v1/stream/* by server.cpp
// child-side handlers for the resumable stream routes. the conv id travels in the conv_id
// query string because it can embed a model name containing slashes (org/repo), which the
// decoded path would split before the param is captured
fusion_server_http_context::fusion_server_handler_t fusion_server_stream_make_get_handler();
// POST /v1/streams/lookup with body {"conversation_ids": [...]}: only answers for ids the
// caller already owns (Fusion Chat passes the convs visible in its sidebar), the server never
// lists ids it has not been asked about, so a random caller cannot enumerate live sessions
fusion_server_http_context::fusion_server_handler_t fusion_server_stream_make_lookup_handler();
fusion_server_http_context::fusion_server_handler_t fusion_server_stream_make_delete_handler();

// extract the X-Conversation-Id header value (case-insensitive), empty when absent
std::string fusion_server_stream_conv_id_from_headers(const std::map<std::string, std::string> & headers);

// implement tee-style pipe (spipe) for "stream replay" functionality
struct fusion_server_res_spipe : fusion_server_http_res {
private:
    // if set, the stream survives a client disconnect:
    // connection kept alive, output is forwarded to spipe and reuse later
    std::unique_ptr<fusion_server_stream_pipe_producer> spipe;
    // if spipe is set, use this next_orig to implement tee-style pipe
    std::function<bool(std::string &)> next_orig;
    const fusion_server_http_req * req = nullptr;
    // set once next_orig reports no more data, so on_complete() doesn't re-drain a finished stream
    bool next_finished = false;

public:
    void fusion_server_set_req(const fusion_server_http_req * req);
    bool fusion_server_conn_alive();
    bool fusion_server_should_stop();
    void fusion_server_on_complete() override;
    void fusion_server_set_next(std::function<bool(std::string &)> next_fn);
};
