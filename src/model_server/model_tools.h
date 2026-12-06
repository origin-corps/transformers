// Adapted from the pinned upstream model-server sources (tools/server/server-tools.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_common.h"
#include "model_http.h"
#include "model_queue.h"
#include "model_mcp.h"

#include <atomic>
#include <functional>
#include <memory>

struct fusion_server_tool {
    std::string name;
    std::string display_name;
    bool permission_write = false;
    bool support_stream = false; // if true, output can be streamed
    bool uses_cwd = false;       // if true, the tool resolves paths and runs against the working directory

    virtual ~fusion_server_tool() = default;
    virtual fusion_server_json get_definition() const = 0;
    virtual std::string type() const { return "server"; }

    struct stream {
        fusion_server_response & qr;
        int id;
        std::function<bool()> alive;
        void push(const std::string & chunk);
        void fusion_server_push_data(const fusion_server_json & data);
    };
    // should_stop: true once the caller stopped waiting, e.g. the client dropped the connection; a null should_stop means "never stop"
    virtual fusion_server_json invoke(fusion_server_json params, stream * st = nullptr, const std::function<bool()> & fusion_server_should_stop = nullptr) const = 0;

    virtual fusion_server_json fusion_server_to_json() const;
};

struct fusion_server_tools_runtime; // impl detail, defined in server-tools.cpp
struct fusion_server_tools_tasks;         // impl detail, defined in server-tools.cpp

struct fusion_server_tools {
    std::vector<std::unique_ptr<fusion_server_tool>> tools;

    // for streaming
    fusion_server_response queue_res;
    std::atomic<int> res_id{0};

    // set when --tools-runtime is configured; routes every tool call through an isolate
    std::unique_ptr<fusion_server_tools_runtime> runtime;

    // background tasks started by exec_shell_command, stopped with everything they started when this is destroyed
    std::unique_ptr<fusion_server_tools_tasks> tasks;

    void fusion_server_setup(const std::vector<std::string> & enabled_tools,
               fusion_server_mcp & mcp_mgr,
               const std::string & tools_runtime);

    fusion_server_http_context::fusion_server_handler_t handle_get;
    fusion_server_http_context::fusion_server_handler_t handle_post;
    fusion_server_http_context::fusion_server_handler_t handle_tasks_events; // GET    /tools/tasks/events?conv_ids=a,b
    fusion_server_http_context::fusion_server_handler_t handle_tasks_create; // POST   /tools/tasks {"conv_id": c, "from_exec_id": n}
    fusion_server_http_context::fusion_server_handler_t handle_tasks_output; // GET    /tools/tasks/output?conv_id=c&id=n&from=offset
    fusion_server_http_context::fusion_server_handler_t handle_tasks_stop;   // DELETE /tools/tasks?conv_id=c&id=n

    fusion_server_tools();
    ~fusion_server_tools();

private:
    void fusion_server_setup_tasks_routes();
};
