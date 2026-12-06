// Adapted from the pinned upstream model-server sources (tools/server/server-http.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <cstdint>
#include <unordered_map>

struct fusion_common_params;

// generator-like API for HTTP response generation
// this object response with one of the 2 modes:
// 1) normal response: `data` contains the full response body
// 2) streaming response: each call to next(output) generates the next chunk
//    when next(output) returns false, no more data after the current chunk
//    note: some chunks can be empty, in which case no data is sent for that chunk
struct fusion_server_http_res {
    std::string content_type = "application/json; charset=utf-8";
    int status = 200;
    std::string data;
    std::map<std::string, std::string> headers;

    std::function<bool(std::string &)> fusion_server_next = nullptr;
    bool fusion_server_is_stream() const {
        return fusion_server_next != nullptr;
    }

    // fired before req and res are destroyed
    virtual void fusion_server_on_complete() {}

    virtual ~fusion_server_http_res() = default;
};

// unique pointer, used by set_chunked_content_provider
// httplib requires the stream provider to be stored in heap
using fusion_server_http_res_ptr = std::unique_ptr<fusion_server_http_res>;
using fusion_server_raw_buffer = std::vector<uint8_t>;

struct fusion_server_uploaded_file {
    fusion_server_raw_buffer data;
    std::string filename;
    std::string content_type;
};

struct fusion_server_http_req {
    std::map<std::string, std::string> params; // path_params + query_params
    std::map<std::string, std::string> headers; // used by MCP proxy
    std::string path;
    std::string query_string; // query parameters string (e.g. "action=save")
    std::string body;
    std::map<std::string, fusion_server_uploaded_file> files; // used for file uploads (form data)
    const std::function<bool()> & fusion_server_should_stop;

    std::string fusion_server_get_param(const std::string & key, const std::string & def = "") const {
        auto it = params.find(key);
        if (it != params.end()) {
            return it->second;
        }
        return def;
    }
};

struct fusion_server_http_context {
    class fusion_server_Impl;
    std::unique_ptr<fusion_server_Impl> pimpl;

    std::atomic<bool> fusion_server_is_ready = false;

    // note: the handler should never throw exceptions
    using fusion_server_handler_t = std::function<fusion_server_http_res_ptr(const fusion_server_http_req & req)>;
    mutable std::unordered_map<std::string, fusion_server_handler_t> handlers;

    // websocket connection, see ws()
    struct fusion_server_ws_conn {
        // blocking read, returns 1 for a text message, 2 for a binary message, 0 when the connection is closed
        virtual int  read(std::string & msg) = 0;
        // thread-safe, can be called while another thread is in read()
        virtual bool send(const std::string & msg) = 0;
        virtual bool send_binary(const std::string & msg) = 0;
        virtual bool is_open() const = 0;
        virtual void close() = 0;
        virtual ~fusion_server_ws_conn() = default;
    };
    // the handler runs on its own HTTP thread for the whole lifetime of the connection
    using fusion_server_ws_handler_t = std::function<void(const fusion_server_http_req & req, fusion_server_ws_conn & conn)>;

    std::string path_prefix;
    int port    = 9931;
    bool is_ssl = false;

    fusion_server_http_context();
    ~fusion_server_http_context();

    bool init(const fusion_common_params & params);
    bool start();
    void stop() const;
    void join();

    void get(const std::string & path, const fusion_server_handler_t & handler) const;
    void post(const std::string & path, const fusion_server_handler_t & handler) const;
    void del(const std::string & path, const fusion_server_handler_t & handler) const;
    void ws(const std::string & path, const fusion_server_ws_handler_t & handler) const;

    // Register the Google Cloud Platform (Vertex AI) compat (AIP_PREDICT_ROUTE env var, or /predict)
    // Must be called AFTER all other API routes are registered
    void fusion_server_register_gcp_compat() const;

    // for debugging
    std::vector<std::string> listening_addresses;

private:
    bool fusion_server_init_listener(const fusion_common_params & params);
};
