// Adapted from the pinned upstream model-server sources (tools/server/server-connect.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_connect.h"

#include "model_common.h"
#include "model_shim_misc.h"

#include <cctype>
#include <chrono>
#include <exception>
#include <filesystem>
#include <random>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

// share code = room code + pass code, must match fusion model-connect and Fusion Chat
// ref: (pinned upstream reference)
static constexpr size_t CONNECT_ROOM_CODE_LEN = 8;
static constexpr size_t CONNECT_PASS_CODE_LEN = 32;

static const std::string CONNECT_CODE_CHARS = "ABCDEFGHJKMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789";

#if defined(_WIN32)
static const std::string CONNECT_EXE_NAME = "fusion-connect.exe";
static constexpr char    PATH_SEPARATOR   = ';';
#else
static const std::string CONNECT_EXE_NAME = "fusion-connect";
static constexpr char    PATH_SEPARATOR   = ':';
#endif

// how long to wait for the child to notice the closed stdin before killing it
static constexpr int CONNECT_STOP_TIMEOUT_MS = 3000;

// the pass code guards the tunnel, so do not use random_string(): its mt19937 is predictable
static std::string fusion_server_gen_share_code() {
    std::random_device rd;
    std::uniform_int_distribution<size_t> dist(0, CONNECT_CODE_CHARS.size() - 1);

    std::string code(CONNECT_ROOM_CODE_LEN + CONNECT_PASS_CODE_LEN, ' ');
    for (char & c : code) {
        c = CONNECT_CODE_CHARS[dist(rd)];
    }

    return code;
}

static std::string fusion_server_format_share_code(const std::string & code) {
    std::string out;
    for (size_t i = 0; i < code.size(); i += 8) {
        if (i > 0) {
            out += ' ';
        }
        out += code.substr(i, 8);
    }
    return out;
}

// whitespace is tolerated, Fusion Chat shows the code in blocks and users paste it back
// returns an empty string if it is not a valid share code
static std::string fusion_server_normalize_share_code(const std::string & key) {
    std::string code;
    for (char c : key) {
        if (!std::isspace((unsigned char) c)) {
            code += c;
        }
    }

    if (code.size() != CONNECT_ROOM_CODE_LEN + CONNECT_PASS_CODE_LEN) {
        return "";
    }

    if (code.find_first_not_of(CONNECT_CODE_CHARS) != std::string::npos) {
        return "";
    }

    return code;
}

// fusion model-connect logs as "[LEVEL] text", forward at the same level so our verbosity filter applies
static void fusion_server_forward_child_log(const std::string & line) {
    static const std::pair<std::string_view, fusion_tensor_log_level> tags[] = {
        { "[ERROR] ", FUSION_TENSOR_LOG_LEVEL_ERROR },
        { "[WARN] ",  FUSION_TENSOR_LOG_LEVEL_WARN  },
        { "[INFO] ",  FUSION_TENSOR_LOG_LEVEL_INFO  },
        { "[DEBUG] ", FUSION_TENSOR_LOG_LEVEL_DEBUG },
        { "[TRACE] ", FUSION_TENSOR_LOG_LEVEL_DEBUG },
    };

    // untagged lines are the startup banner, show them as info
    fusion_tensor_log_level level = FUSION_TENSOR_LOG_LEVEL_INFO;
    const char * text = line.c_str();

    for (const auto & [tag, tag_level] : tags) {
        if (fusion_common_string_starts_with(line, tag)) {
            level = tag_level;
            text += tag.size();
            break;
        }
    }

    switch (level) {
        case FUSION_TENSOR_LOG_LEVEL_ERROR: FUSION_LOG_ERR("connect | %s", text); break;
        case FUSION_TENSOR_LOG_LEVEL_WARN:  FUSION_LOG_WRN("connect | %s", text); break;
        case FUSION_TENSOR_LOG_LEVEL_DEBUG: FUSION_LOG_DBG("connect | %s", text); break;
        default:                   FUSION_LOG_INF("connect | %s", text); break;
    }
}

// the child dials over TCP: a wildcard bind is reached on loopback, a specific address on itself
// empty when every listener is a unix socket
static std::string fusion_server_upstream_host(const std::vector<std::string> & hosts) {
    for (const auto & host : hosts) {
        if (fusion_common_string_ends_with(host, ".sock")) {
            continue;
        }
        if (host == "0.0.0.0") {
            return "127.0.0.1";
        }
        if (host == "::") {
            return "[::1]";
        }
        // fusion model-connect builds http://host:port, so an IPv6 literal needs brackets
        if (host.find(':') != std::string::npos && host[0] != '[') {
            return "[" + host + "]";
        }
        return host;
    }
    return "";
}

static bool fusion_server_path_is_file(const std::filesystem::path & p) {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec);
}

std::string fusion_server_connect::fusion_server_find_binary() {
    // prefer the copy shipped next to fusion model-server over an unrelated one in PATH
    try {
        auto sibling = fusion_server_get_server_exec_path().parent_path() / CONNECT_EXE_NAME;
        if (fusion_server_path_is_file(sibling)) {
            return sibling.string();
        }
    } catch (const std::exception & e) {
        FUSION_SRV_WRN("could not resolve the fusion-model-server path (%s), looking for fusion-connect in PATH only\n", e.what());
    }

    const std::string path_env = fusion_common_get_env("PATH");
    size_t start = 0;
    while (start <= path_env.size()) {
        size_t end = path_env.find(PATH_SEPARATOR, start);
        if (end == std::string::npos) {
            end = path_env.size();
        }
        const std::string dir = path_env.substr(start, end - start);
        if (!dir.empty()) {
            auto candidate = std::filesystem::path(dir) / CONNECT_EXE_NAME;
            if (fusion_server_path_is_file(candidate)) {
                return candidate.string();
            }
        }
        start = end + 1;
    }

    return "";
}

std::string fusion_server_connect::fusion_server_unavailable_reason(const fusion_common_params & params) {
    if (!fusion_common_subproc::is_supported()) {
        return "this build has subprocess support disabled";
    }

    if (!params.fusion_server_connect_code.empty() && fusion_server_normalize_share_code(params.fusion_server_connect_code).empty()) {
        return "--connect-code must be " + std::to_string(CONNECT_ROOM_CODE_LEN + CONNECT_PASS_CODE_LEN)
             + " characters from '" + CONNECT_CODE_CHARS + "'";
    }

    if (fusion_server_upstream_host(params.hostnames).empty()) {
        return "fusion-connect reaches the server over TCP, add a TCP address to --host";
    }

    if (fusion_server_find_binary().empty()) {
        return "could not find '" + CONNECT_EXE_NAME + "' next to fusion-model-server or in PATH.\n"
               "    it is a separate binary: install the fusion-connect tool alongside the server\n"
               "    or build the server with fusion-connect support to have it fetched automatically";
    }

    return "";
}

std::string fusion_server_connect::fusion_server_resolve_code(const std::string & code) {
    return code.empty() ? fusion_server_gen_share_code() : fusion_server_normalize_share_code(code);
}

bool fusion_server_connect::start(const fusion_common_params & params, int port) {
    const std::string bin = fusion_server_find_binary();
    if (bin.empty()) {
        FUSION_SRV_ERR("%s", "fusion-connect binary not found\n");
        return false;
    }

    // main() resolves this before anything can read it from /props
    const std::string & code = params.fusion_server_connect_code;
    FUSION_TENSOR_ASSERT(!code.empty());

    const std::vector<std::string> args = {
        bin,
        "--host", fusion_server_upstream_host(params.hostnames),
        "--port", std::to_string(port),
        "--code", code,
        // the kernel closes our end of this pipe even if we are killed without cleanup
        // this is what stops the child from outliving us
        "--exit-on-stdin-eof",
    };

    proc = std::make_unique<fusion_common_subproc>();

    const int options = subprocess_option_no_window
                      | subprocess_option_combined_stdout_stderr
                      | subprocess_option_inherit_environment;

    if (!proc->create(args, options)) {
        FUSION_SRV_ERR("failed to spawn '%s'\n", bin.c_str());
        proc.reset();
        return false;
    }

    log_thread = std::thread([this]() {
        FILE * out = proc->stdout_file();
        if (out == nullptr) {
            FUSION_SRV_ERR("%s", "failed to get stdout of the fusion-connect process\n");
            return;
        }
        std::vector<char> buf(4096);
        while (fgets(buf.data(), (int) buf.size(), out) != nullptr) {
            fusion_server_forward_child_log(buf.data());
        }
        // EOF means the child is gone
        if (!stopping.load(std::memory_order_acquire)) {
            FUSION_SRV_ERR("%s", "fusion-connect exited on its own, remote access is no longer available\n");
        }
    });

    FUSION_SRV_INF("%s", "-----------------\n");
    FUSION_SRV_INF("%s", "remote access is enabled via fusion-connect\n");
    FUSION_SRV_INF("share code (enter it in the chat UI under Settings -> Remote Access): %s\n",
            fusion_server_format_share_code(code).c_str());
    FUSION_SRV_WRN("%s", "anyone with this code can use this server, do not share it publicly\n");
    FUSION_SRV_INF("%s", "-----------------\n");

    return true;
}

void fusion_server_connect::stop() {
    if (!proc) {
        return;
    }

    FUSION_SRV_INF("%s", "stopping fusion-connect...\n");

    stopping.store(true, std::memory_order_release);

    proc->close_stdin();

    for (int elapsed = 0; elapsed < CONNECT_STOP_TIMEOUT_MS && proc->alive(); elapsed += 100) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    // no-op if the child already exited. the log thread leaves fgets() on EOF, which the kernel
    // raises once every writer of the stdout pipe is gone, so fusion model-connect must not spawn
    // children of its own: one of them holding that pipe blocks the join below forever
    proc->terminate();

    if (log_thread.joinable()) {
        try {
            log_thread.join();
        } catch (const std::system_error & e) {
            // ~thread() on a still-joinable thread calls std::terminate, detach instead
            FUSION_SRV_ERR("failed to join the fusion-connect log thread: %s\n", e.what());
            log_thread.detach();
        }
    }

    proc->join(); // reap the zombie
    proc.reset();
}

fusion_server_connect::fusion_server_connect() = default;

fusion_server_connect::~fusion_server_connect() {
    try {
        stop();
    } catch (const std::exception & e) {
        FUSION_SRV_ERR("failed to stop fusion-connect: %s\n", e.what());
    } catch (...) {
        FUSION_SRV_ERR("%s", "failed to stop fusion-connect\n");
    }
}
