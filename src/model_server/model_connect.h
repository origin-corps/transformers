// Adapted from the pinned upstream model-server sources (tools/server/server-connect.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_shim_common.h"

#include <atomic>
#include <memory>
#include <string>
#include <thread>

struct fusion_common_subproc;

// spawns fusion model-connect, which exposes this server to a remote browser over WebRTC
// core binary is in a separate project: (pinned upstream reference)
struct fusion_server_connect {
    fusion_server_connect();
    ~fusion_server_connect();

    fusion_server_connect(const fusion_server_connect &) = delete;
    fusion_server_connect & operator=(const fusion_server_connect &) = delete;

    // path of the fusion model-connect binary, empty if not found
    static std::string fusion_server_find_binary();

    // why --connect cannot work here, empty if it can
    static std::string fusion_server_unavailable_reason(const fusion_common_params & params);

    static std::string fusion_server_resolve_code(const std::string & code);

    // port is the bound one, it differs from params.port with --port 0 or the GCP override
    bool start(const fusion_common_params & params, int port);

    // idempotent, also called by the destructor
    void stop();

private:
    std::unique_ptr<fusion_common_subproc> proc;
    std::thread log_thread;
    std::atomic<bool> stopping{false}; // tells the log thread the exit is expected
};
