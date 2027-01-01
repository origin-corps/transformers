// Adapted from the pinned upstream model-server sources (tools/server/server.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_connect.h"
#include "model_context.h"
#include "model_http.h"
#include "model_models.h"
// model_cors_proxy.h uses fusion_server_http_proxy (declared in model_models.h),
// so it must follow it; clang-format's sort would otherwise break the build.
#include "model_cors_proxy.h"
#include "model_quantize.h"
#include "model_shim_arg.h"
#include "model_shim_common.h"
#include "model_shim_log.h"
#include "model_shim_misc.h"
#include "model_shim_runtime.h"
#include "model_stream.h"
#include "model_tools.h"

#include <signal.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <clocale>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>  // for std::thread::hardware_concurrency
#include <unordered_map>

extern "C" {
#include "sha256.h"
}

#if defined(_WIN32)
#    include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

#if !defined(_WIN32)
// shutdown_handler locks mutexes, so it cannot run inside a signal handler
// the signal handler wakes up server_signal_handlers, which calls shutdown_handler
// never freed, so a late signal cannot use a destroyed waiter
static fusion_server_fd_waiter * signal_waiter = nullptr;
static std::atomic<int> signal_received{ 0 };
#endif

static void fusion_server_signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fusion_server_signal_exit("Received second interrupt, terminating immediately.\n");
    }
#if defined(_WIN32)
    // the console handler runs on its own thread, so it can call shutdown_handler directly
    shutdown_handler(signal);
#else
    fusion_server_signal_notify(*signal_waiter, signal_received, signal);
#endif
}

// how the server is run; everything is on when it is the fusion model-server binary
struct fusion_server_run_opts {
    bool install_signal_handlers = true;  // off when embedded in fusion model-cli, which handles them itself
    bool resolve_model = true;  // download / resolve -hf and docker models; off when the caller did it already
};

// satisfies -Wmissing-declarations (used by fusion model command)
int fusion_server_main(int argc, char ** argv);

// to be used via CLI (argc / argv are used by router mode only)
int fusion_server_main(fusion_common_params & params, int argc, char ** argv);
void fusion_server_terminate();
void fusion_server_terminate() {
    if (shutdown_handler) {
        shutdown_handler(0);
    }
}

// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static fusion_server_http_context::fusion_server_handler_t
fusion_server_ex_wrapper(fusion_server_http_context::fusion_server_handler_t func) {
    return [func = std::move(func)](const fusion_server_http_req & req) -> fusion_server_http_res_ptr {
        std::string message;
        fusion_server_error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const fusion_common_json_error & e) {
            // JSON parse and type errors are invalid requests (400)
            error = FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = FUSION_SERVER_ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = FUSION_SERVER_ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<fusion_server_http_res>();
        res->status = 500;
        try {
            fusion_server_json error_data = fusion_server_format_error_response(message, error);
            res->status = fusion_server_json_value(error_data, "code", 500);
            res->data = fusion_server_safe_json_to_str({ { "error", error_data } });
            FUSION_SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

//
// shared by every role
//

static fusion_server_role_type fusion_server_role_detect(const fusion_common_params & params,
                                                         fusion_server_role & role) {
    if (role.fusion_server_is_managed_by_router()) {
        return role.fusion_server_get_role();
    }
    // a server given no model is a router
    const bool fusion_server_has_model = !params.model.path.empty() || !params.model.url.empty() ||
                                         !params.model.hf_repo.empty() || !params.model.docker_repo.empty();
    return fusion_server_has_model ? FUSION_SERVER_ROLE_INSTANCE : FUSION_SERVER_ROLE_ROUTER;
}

// adjust the params for the role; returns false on a configuration error
static bool fusion_server_prepare_params(fusion_common_params & params, fusion_server_role_type role_type) {
    if (role_type != FUSION_SERVER_ROLE_ROUTER) {
        // validate batch size for embeddings
        // embeddings require all tokens to be processed in a single ubatch
        // see (pinned upstream reference)
        if (params.embedding && params.n_batch > params.n_ubatch) {
            FUSION_SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
            FUSION_SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
            params.n_batch = params.n_ubatch;
        }

        if (params.n_parallel < 0) {
            FUSION_SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n");

            params.n_parallel = 4;
            params.kv_unified = true;
        }
    }

    // size the KV pool from --kv-unified-per-slot, unless the user pinned it with -c
    // or with -c 0 for max context
    const bool ctx_pool_auto_sized =
        params.kv_unified_per_slot > 0 && params.n_ctx == 0 && (uint32_t) params.fit_params_min_ctx != UINT32_MAX;

    if (ctx_pool_auto_sized) {
        params.n_ctx = params.n_parallel * params.kv_unified_per_slot;
        FUSION_SRV_INF("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = %d * %d = %d\n",
                       params.n_parallel, params.kv_unified_per_slot, params.n_ctx);
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // check early, so a missing fusion model-connect fails-fast
    if (params.fusion_server_connect) {
        const std::string reason = fusion_server_connect::fusion_server_unavailable_reason(params);
        if (!reason.empty()) {
            FUSION_SRV_ERR("--connect is not available: %s\n", reason.c_str());
            return false;
        }
        params.fusion_server_connect_code =
            fusion_server_connect::fusion_server_resolve_code(params.fusion_server_connect_code);
    } else if (!params.fusion_server_connect_code.empty()) {
        // the code is only meaningful while the tunnel runs, and /props keys off it being set
        FUSION_SRV_WRN("%s", "--connect-code is ignored without --connect\n");
        params.fusion_server_connect_code.clear();
    }

    return true;
}

// ---------------------------------------------------------------------------
// Ollama-style pull verb + registry-compatible manifest/blob serving for
// local files. Scope bound (documented, not claimed):
//   - local regular files only; no remote registry downloads. Proven
//     bound: the vendored cpp-httplib target is built without
//     CPPHTTPLIB_OPENSSL_SUPPORT (third_party/cpp-httplib/CMakeLists.txt),
//     so no HTTPS client surface exists in-tree and model_models.cpp
//     throws on any HTTPS URL; Ollama's registry is HTTPS-only.
//   - name resolution order: explicit existing local model path; current
//     model match (path/filename/stem); `models_dir` + name(+known ext);
//   - known model extensions only; names containing `..`, `/`, `\`, `:`
//     (after Ollama `name:tag` tag stripping) are rejected;
//   - `:tag` (Ollama `name:tag`) is accepted and ignored for local files;
//   - content type application/octet-stream for blobs.
// ---------------------------------------------------------------------------

namespace {

constexpr const char * kPullKnownExtensions[] = { ".gguf", ".ftiny", ".quant", ".safetensors", ".bin" };

bool pull_extension_allowed(const std::string & path) {
    const std::string ext = [&]() {
        std::string s = path;
        for (char & c : s)
            c = char(std::tolower(static_cast<unsigned char>(c)));
        const size_t dot = s.find_last_of('.');
        return dot == std::string::npos ? std::string() : s.substr(dot);
    }();
    for (const char * known : kPullKnownExtensions) {
        if (ext == known)
            return true;
    }
    return false;
}

bool pull_name_segment_safe(const std::string & name) {
    if (name.empty())
        return false;
    if (name == "." || name == "..")
        return false;
    if (name.find("..") != std::string::npos)
        return false;
    for (char c : name) {
        if (c == '/' || c == '\\' || c == ':' || c == '?' || c == '*' || c == '"' || c == '<' || c == '>' || c == '|' ||
            c == '\0')
            return false;
    }
    return true;
}

std::string pull_strip_tag(const std::string & name) {
    const size_t colon = name.find(':');
    return colon == std::string::npos ? name : name.substr(0, colon);
}

bool pull_is_regular_file(const std::string & p) {
    std::error_code ec;
    return !p.empty() && std::filesystem::is_regular_file(std::filesystem::path(p), ec);
}

std::string pull_normalize_name(const std::string & raw_name) {
    std::string name = raw_name;
    // strip common remote-style prefixes for local-file matching; remote pull
    // itself is out of scope (error reported by caller)
    const std::string prefixes[] = { "ollama://", "docker://", "hf://", "hf.co/", "http://", "https://" };
    for (const std::string & p : prefixes) {
        if (name.size() > p.size() && name.compare(0, p.size(), p) == 0)
            name = name.substr(p.size());
    }
    return name;
}

std::string pull_find_local_model(const std::string & raw_name, const fusion_common_params & params) {
    if (raw_name.empty())
        return "";

    const std::string name_in = pull_normalize_name(raw_name);
    const std::string name = pull_strip_tag(name_in);

    // currently loaded model match (path / filename / stem)
    std::string current;
    if (!params.model.path.empty()) {
        const std::filesystem::path cur(params.model.path);
        if (pull_is_regular_file(params.model.path))
            current = params.model.path;
        // match by full path, filename or stem
        if (!current.empty()) {
            if (name == params.model.path || name == cur.filename().string() || name == cur.stem().string())
                return current;
        }
    }

    // Security audit 6 / S6-2: an explicit absolute path used to be accepted
    // for any existing file with a model extension, and stamped into the
    // registry (then served by the blob route): arbitrary file enumeration
    // outside models_dir. Only paths under an explicit --models-dir survive;
    // the current model's own path stays served via the match above.
    if (pull_is_regular_file(name) && pull_extension_allowed(name)) {
        if (!params.models_dir.empty()) {
            std::error_code ec;
            const auto dir_abs = std::filesystem::weakly_canonical(std::filesystem::path(params.models_dir), ec);
            const auto name_abs = std::filesystem::weakly_canonical(std::filesystem::path(name), ec);
            // Security audit 7 / A7-02: containment must compare path
            // COMPONENTS, not string prefixes — sibling dirs like
            // "<models_dir>-evil" share the prefix and slipped through the
            // S6-2 string check. lexically_relative that does not begin with
            // ".." means name_abs is dir_abs or a descendant of it.
            if (!ec) {
                const auto rel = name_abs.lexically_relative(dir_abs);
                const std::string rel_s = rel.string();
                const bool inside = !rel.empty() && rel_s.rfind("..", 0) != 0;
                if (inside)
                    return name;
            }
        }
        return "";
    }

    if (!pull_name_segment_safe(name))
        return "";

    // models_dir + name(+known ext)
    if (!params.models_dir.empty()) {
        const std::filesystem::path dir(params.models_dir);
        for (const char * known : kPullKnownExtensions) {
            const std::filesystem::path p1 = dir / name;
            const std::filesystem::path p2 = dir / (name + known);
            if (pull_is_regular_file(p1.string()) && pull_extension_allowed(p1.string()))
                return p1.string();
            if (pull_is_regular_file(p2.string()))
                return p2.string();
        }
        const std::filesystem::path p3 = dir / name;
        if (pull_is_regular_file(p3.string()) && pull_extension_allowed(p3.string()))
            return p3.string();
    }

    return "";
}

std::string sha256_hex_buf(const void * data, size_t len) {
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_hash(digest, reinterpret_cast<const unsigned char *>(data), len);
    const char * hex = "0123456789abcdef";
    std::string out(SHA256_DIGEST_SIZE * 2, '0');
    for (int i = 0; i < SHA256_DIGEST_SIZE; i++) {
        out[2 * i] = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 0xF];
    }
    return out;
}

std::string pull_file_sha256(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr)
        return "";
    sha256_t ctx;
    sha256_init(&ctx);
    unsigned char buf[65536];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0)
        sha256_update(&ctx, buf, n);
    std::fclose(f);
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&ctx, digest);
    const char * hex = "0123456789abcdef";
    std::string out(SHA256_DIGEST_SIZE * 2, '0');
    for (int i = 0; i < SHA256_DIGEST_SIZE; i++) {
        out[2 * i] = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 0xF];
    }
    return out;
}

uint64_t pull_file_size(const std::string & path) {
    std::error_code ec;
    const auto n = std::filesystem::file_size(std::filesystem::path(path), ec);
    return ec ? 0 : uint64_t(n);
}

fusion_server_http_res_ptr pull_json_response(int status, const fusion_server_json & body) {
    auto res = std::make_unique<fusion_server_http_res>();
    res->status = status;
    res->content_type = "application/json; charset=utf-8";
    res->data = fusion_server_safe_json_to_str(body);
    return res;
}

fusion_server_http_res_ptr
pull_error(int status,
           const std::string & message,
           const enum fusion_server_error_type type = FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST) {
    return pull_json_response(status, fusion_server_format_error_response(message, type));
}

// read entire local file (bounded by existing file size; local-file scope)
bool pull_read_file(const std::string & path, std::string & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr)
        return false;
    char buf[65536];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0)
        out.append(buf, n);
    const bool ok = std::feof(f) != 0;
    std::fclose(f);
    return ok;
}

std::string pull_extract_name(const fusion_server_json & body) {
    if (body.contains("name") && body["name"].is_string())
        return body["name"].get<std::string>();
    if (body.contains("model") && body["model"].is_string())
        return body["model"].get<std::string>();
    if (body.contains("path") && body["path"].is_string())
        return body["path"].get<std::string>();
    if (body.is_string())
        return body.get<std::string>();
    return "";
}

fusion_server_http_res_ptr pull_handle_api_pull(const fusion_server_http_req & req,
                                                const fusion_common_params & params) {
    fusion_server_json body;
    try {
        body = req.body.empty() ? fusion_server_json::object() : fusion_server_json::parse(req.body);
    } catch (const std::exception & e) {
        return pull_error(400, std::string("invalid JSON body: ") + e.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
    }
    // a bare query name also works (name= / model= / path= query params)
    std::string name = pull_extract_name(body);
    if (name.empty())
        name = req.fusion_server_get_param("name");
    if (name.empty())
        name = req.fusion_server_get_param("model");
    if (name.empty())
        name = req.fusion_server_get_param("path");
    if (name.empty())
        return pull_error(400, "pull requires a local file name in \"name\" (or \"model\"/\"path\")",
                          FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);

    const std::string local = pull_find_local_model(name, params);
    if (local.empty()) {
        return pull_error(404,
                          "no local model file for name '" + name +
                              "'. Ollama-style pull here serves existing local files only "
                              "(no remote registry download); known extensions: .gguf .ftiny .quant .safetensors .bin; "
                              "checked current model, explicit path, and models-dir",
                          FUSION_SERVER_ERROR_TYPE_NOT_FOUND);
    }

    const uint64_t size = pull_file_size(local);
    const std::string digest_hex = pull_file_sha256(local);
    const std::string digest = "sha256:" + digest_hex;
    const std::filesystem::path fp(local);
    const std::string stem = fp.stem().string();

    // Ollama streams progress frames; return the canonical progress sequence
    // as one document plus `status=success`. `stream:false` (or omitted)
    // returns the same document; streaming framing is intentionally minimal.
    fusion_server_json progress = fusion_server_json::array();
    progress.push_back({ { "status", "pulling manifest" } });
    progress.push_back(
        { { "status", "downloading digest" }, { "digest", digest }, { "total", size }, { "completed", size } });
    progress.push_back({ { "status", "verifying sha256 digest" } });
    progress.push_back({ { "status", "writing manifest" } });
    progress.push_back({ { "status", "success" } });

    return pull_json_response(200, {
                                       { "status", "success" },
                                       { "name", pull_strip_tag(pull_normalize_name(name)) },
                                       { "model", stem },
                                       { "path", local },
                                       { "size", size },
                                       { "total", size },
                                       { "completed", size },
                                       { "digest", digest },
                                       { "progress", progress },
                                   });
}

// OCI/Docker registry-style manifest + blob serving for a local file.
std::string pull_registry_name(const fusion_server_http_req & req) {
    return req.fusion_server_get_param("name");
}

std::string pull_registry_resolve(const fusion_server_http_req & req, const fusion_common_params & params) {
    const std::string name = pull_registry_name(req);
    if (name.empty())
        return "";
    // registry name selects among local files; resolve like pull_find_local_model
    return pull_find_local_model(name, params);
}

fusion_server_http_res_ptr pull_handle_registry_root(const fusion_server_http_req &, const fusion_common_params &) {
    return pull_json_response(200, fusion_server_json::object());
}

fusion_server_http_res_ptr pull_handle_manifest(const fusion_server_http_req & req,
                                                const fusion_common_params & params) {
    const std::string local = pull_registry_resolve(req, params);
    if (local.empty())
        return pull_error(404, "no local model file for registry name '" + pull_registry_name(req) + "'",
                          FUSION_SERVER_ERROR_TYPE_NOT_FOUND);

    const uint64_t size = pull_file_size(local);
    const std::string digest = "sha256:" + pull_file_sha256(local);
    const std::string name = pull_registry_name(req);
    const std::string tag = req.fusion_server_get_param("tag").empty() ? "latest" : req.fusion_server_get_param("tag");

    // Minimal honest manifest for a local file: one model layer + an empty
    // JSON config blob served by pull_handle_blob. Layout follows OCI image
    // manifests + Ollama's artifact type; `schemaVersion=2`.
    const std::string config_digest = "sha256:" + sha256_hex_buf("{}", 2);

    fusion_server_json manifest = {
        { "schemaVersion", 2 },
        { "mediaType", "application/vnd.oci.image.manifest.v1+json" },
        { "artifactType", "application/vnd.ollama.image.model" },
        { "name", name },
        { "tag", tag },
        { "config",
          {
              { "mediaType", "application/vnd.ollama.image.config" },
              { "digest", config_digest },
              { "size", 2 },
          } },
        { "layers", fusion_server_json::array({
                        {
                            { "mediaType", "application/vnd.ollama.image.model" },
                            { "digest", digest },
                            { "size", size },
                            { "name", name },
                        },
                    }) },
        { "annotations", { { "org.opencontainers.image.title", name + ":" + tag } } },
    };

    auto res = std::make_unique<fusion_server_http_res>();
    res->status = 200;
    res->content_type = "application/vnd.oci.image.manifest.v1+json; charset=utf-8";
    res->data = fusion_server_safe_json_to_str(manifest);
    res->headers["Content-Type"] = "application/vnd.oci.image.manifest.v1+json";
    res->headers["Docker-Content-Digest"] = digest;
    return res;
}

fusion_server_http_res_ptr pull_handle_blob(const fusion_server_http_req & req, const fusion_common_params & params) {
    std::string digest_param = req.fusion_server_get_param("digest");
    if (digest_param.empty())
        return pull_error(400, "missing digest", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);

    // synthesized empty-config blob referenced by pull_handle_manifest
    if (digest_param == "sha256:")
        return pull_error(404, "blob not found", FUSION_SERVER_ERROR_TYPE_NOT_FOUND);
    if (digest_param == "sha256:" + sha256_hex_buf("{}", 2)) {
        auto res = std::make_unique<fusion_server_http_res>();
        res->status = 200;
        res->content_type = "application/json; charset=utf-8";
        res->data = "{}";
        return res;
    }

    const std::string want_hex = digest_param.rfind("sha256:", 0) == 0 ? digest_param.substr(7) : digest_param;

    // which local file backs this registry name?
    const std::string named = pull_registry_resolve(req, params);
    if (!named.empty() && pull_file_sha256(named) == want_hex) {
        std::string bytes;
        if (!pull_read_file(named, bytes))
            return pull_error(500, "failed reading local file", FUSION_SERVER_ERROR_TYPE_SERVER);
        auto res = std::make_unique<fusion_server_http_res>();
        res->status = 200;
        res->content_type = "application/octet-stream";
        res->data = std::move(bytes);
        return res;
    }

    // scan models_dir + current model for any local model file whose digest
    // matches; digest-addressed pulls don't need the registry name.
    std::vector<std::string> candidates;
    if (!params.model.path.empty())
        candidates.push_back(params.model.path);
    if (!params.models_dir.empty()) {
        std::error_code ec;
        for (const auto & entry : std::filesystem::directory_iterator(std::filesystem::path(params.models_dir), ec)) {
            if (ec)
                break;
            if (!entry.is_regular_file(ec))
                continue;
            const std::string p = entry.path().string();
            if (pull_extension_allowed(p))
                candidates.push_back(p);
        }
    }
    for (const auto & c : candidates) {
        if (pull_file_sha256(c) == want_hex) {
            std::string bytes;
            if (!pull_read_file(c, bytes))
                return pull_error(500, "failed reading local file", FUSION_SERVER_ERROR_TYPE_SERVER);
            auto res = std::make_unique<fusion_server_http_res>();
            res->status = 200;
            res->content_type = "application/octet-stream";
            res->data = std::move(bytes);
            return res;
        }
    }

    return pull_error(404, "blob not found for digest " + digest_param, FUSION_SERVER_ERROR_TYPE_NOT_FOUND);
}

}  // namespace

// the API of every server; a router points the handlers in routes at its proxies before calling this
static void fusion_server_register_routes(fusion_server_http_context & ctx_http, fusion_server_routes & routes) {
    ctx_http.get("/health", fusion_server_ex_wrapper(routes.get_health));     // public endpoint (no API key check)
    ctx_http.get("/v1/health", fusion_server_ex_wrapper(routes.get_health));  // public endpoint (no API key check)
    ctx_http.get("/metrics", fusion_server_ex_wrapper(routes.get_metrics));
    ctx_http.get("/props", fusion_server_ex_wrapper(routes.get_props));
    ctx_http.post("/props", fusion_server_ex_wrapper(routes.post_props));
    ctx_http.get("/models", fusion_server_ex_wrapper(routes.get_models));
    ctx_http.get("/v1/models", fusion_server_ex_wrapper(routes.get_models));
    ctx_http.post("/completion", fusion_server_ex_wrapper(routes.post_completions));  // legacy
    ctx_http.post("/completions", fusion_server_ex_wrapper(routes.post_completions));
    ctx_http.post("/v1/completions", fusion_server_ex_wrapper(routes.post_completions_oai));
    ctx_http.post("/chat/completions", fusion_server_ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions", fusion_server_ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions/control", fusion_server_ex_wrapper(routes.post_control));
    ctx_http.post("/v1/responses", fusion_server_ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/responses", fusion_server_ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/audio/transcriptions", fusion_server_ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/audio/transcriptions", fusion_server_ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/tts", fusion_server_ex_wrapper(routes.post_tts));
    ctx_http.post("/v1/audio/speech", fusion_server_ex_wrapper(routes.post_speech_oai));
    ctx_http.post("/audio/speech", fusion_server_ex_wrapper(routes.post_speech_oai));
    ctx_http.ws("/v1/realtime", routes.ws_realtime);
    ctx_http.post("/v1/messages", fusion_server_ex_wrapper(routes.post_anthropic_messages));  // anthropic messages API
    ctx_http.post("/infill", fusion_server_ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding", fusion_server_ex_wrapper(routes.post_embeddings));  // legacy
    ctx_http.post("/embeddings", fusion_server_ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings", fusion_server_ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank", fusion_server_ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking", fusion_server_ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank", fusion_server_ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking", fusion_server_ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/systemone", fusion_server_ex_wrapper(routes.post_systemone));
    ctx_http.post("/tokenize", fusion_server_ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize", fusion_server_ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template", fusion_server_ex_wrapper(routes.post_apply_template));
    // token counting
    ctx_http.post("/chat/completions/input_tokens", fusion_server_ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/v1/chat/completions/input_tokens", fusion_server_ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/responses/input_tokens", fusion_server_ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/responses/input_tokens", fusion_server_ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/messages/count_tokens",
                  fusion_server_ex_wrapper(routes.post_anthropic_count_tokens));  // anthropic token counting
    // LoRA adapters hotswap
    ctx_http.get("/lora-adapters", fusion_server_ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters", fusion_server_ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get("/slots", fusion_server_ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot", fusion_server_ex_wrapper(routes.post_slots));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.fusion_server_register_gcp_compat();

    // Ollama-style pull verb + registry-compatible manifest/blob serving for
    // local files (see scope notes above pull_handle_api_pull).
    ctx_http.post("/api/pull", fusion_server_ex_wrapper([&routes](const fusion_server_http_req & req) {
                      return pull_handle_api_pull(req, routes.fusion_server_get_params());
                  }));
    ctx_http.post("/pull", fusion_server_ex_wrapper([&routes](const fusion_server_http_req & req) {
                      return pull_handle_api_pull(req, routes.fusion_server_get_params());
                  }));
    ctx_http.get("/v2", fusion_server_ex_wrapper([&routes](const fusion_server_http_req & req) {
                     return pull_handle_registry_root(req, routes.fusion_server_get_params());
                 }));
    ctx_http.get("/v2/:name/manifests/:tag", fusion_server_ex_wrapper([&routes](const fusion_server_http_req & req) {
                     return pull_handle_manifest(req, routes.fusion_server_get_params());
                 }));
    ctx_http.get("/v2/:name/blobs/:digest", fusion_server_ex_wrapper([&routes](const fusion_server_http_req & req) {
                     return pull_handle_blob(req, routes.fusion_server_get_params());
                 }));

    // Quantize: POST /quantize re-quantizes a server-local .quant file into a
    // target format (model_quantize.cpp); GET /quantize/formats lists the
    // live format ladder for pickers. Registered for every role so the UI
    // page works against both a single-model instance and a router.
    ctx_http.post("/quantize", fusion_server_ex_wrapper(fusion_server_handle_quantize));
    ctx_http.get("/quantize/formats", fusion_server_ex_wrapper(fusion_server_handle_quantize_formats));
}

// resumable streaming, see server-stream.h: an instance binds the local session factories,
// a router binds proxies that resolve the owning child
static void
fusion_server_register_stream_routes(fusion_server_http_context & ctx_http,
                                     const fusion_server_http_context::fusion_server_handler_t & stream_get,
                                     const fusion_server_http_context::fusion_server_handler_t & streams_lookup,
                                     const fusion_server_http_context::fusion_server_handler_t & stream_delete) {
    ctx_http.get("/v1/stream", fusion_server_ex_wrapper(stream_get));
    ctx_http.post("/v1/streams/lookup", fusion_server_ex_wrapper(streams_lookup));
    ctx_http.del("/v1/stream", fusion_server_ex_wrapper(stream_delete));
}

// the features behind a flag, and the warning about the ones that must not face untrusted clients
// returns false when one of them fails to start
static bool fusion_server_setup_features(fusion_server_http_context & ctx_http,
                                         const fusion_common_params & params,
                                         fusion_server_mcp & mcp_mgr,
                                         fusion_server_tools & tools,
                                         fusion_server_role_type role_type) {
    // return 403 for disabled features
    fusion_server_http_context::fusion_server_handler_t res_403 = [](const fusion_server_http_req &) {
        auto res = std::make_unique<fusion_server_http_res>();
        res->status = 403;
        res->data = fusion_server_safe_json_to_str({ { "error",
                                                       {
                                                           { "message", "this feature is disabled" },
                                                           { "type", "feature_disabled" },
                                                       } } });
        return res;
    };

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        FUSION_SRV_WRN("%s",
                       "security: no API key is set and CORS allows all origins (see the pinned upstream reference)\n");
    }

    // tools can run shell commands: do not expose them to the network without auth
    const bool tools_enabled = !params.fusion_server_tools.empty() || !params.mcp_servers_config.empty() ||
                               !params.mcp_servers_json.empty() || params.fusion_mcp_proxy;
    const bool loopback_only = std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & h) {
        return fusion_common_string_ends_with(h, ".sock") || h == "localhost" || h == "::1" || h == "[::1]" ||
               fusion_common_string_starts_with(h, "127.");
    });
    if (tools_enabled && !loopback_only && params.api_keys.empty() && !params.fusion_server_tools_allow_unauth) {
        FUSION_SRV_ERR("%s",
                       "security: server tools, MCP servers or MCP proxy are enabled on a non-loopback address without "
                       "an API key\n");
        FUSION_SRV_ERR(
            "%s", "set --api-key, bind to 127.0.0.1, or pass --allow-unauthenticated-tools on a trusted network\n");
        return false;
    }

    std::vector<std::string> warn_names;
    if (role_type == FUSION_SERVER_ROLE_ROUTER) {
        warn_names.push_back("router mode");
    }

    if (params.fusion_server_connect) {
        warn_names.push_back("peer-to-peer tunnel (fusion-connect, experimental)");
    }

    // CORS proxy (EXPERIMENTAL, only used by Fusion Chat for MCP)
    if (params.fusion_mcp_proxy) {
        ctx_http.get("/cors-proxy", fusion_server_ex_wrapper(fusion_server_proxy_make_handler(
                                        "GET", params.fusion_mcp_proxy_allow_private_urls)));
        ctx_http.post("/cors-proxy", fusion_server_ex_wrapper(fusion_server_proxy_make_handler(
                                         "POST", params.fusion_mcp_proxy_allow_private_urls)));
        warn_names.push_back(params.fusion_mcp_proxy_allow_private_urls ?
                                 "MCP proxy (experimental, local and private addresses allowed)" :
                                 "MCP proxy (experimental)");
    } else {
        ctx_http.get("/cors-proxy", fusion_server_ex_wrapper(res_403));
        ctx_http.post("/cors-proxy", fusion_server_ex_wrapper(res_403));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        FUSION_SRV_ERR("MCP starting failed: %s\n", e.what());
        return false;
    }

    if (!params.fusion_server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.fusion_server_setup(params.fusion_server_tools, mcp_mgr, params.fusion_server_tools_runtime);
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("tools setup failed: %s\n", e.what());
            return false;
        }
        ctx_http.get("/tools", fusion_server_ex_wrapper(tools.handle_get));
        ctx_http.post("/tools", fusion_server_ex_wrapper(tools.handle_post));
        ctx_http.get("/tools/tasks/events", fusion_server_ex_wrapper(tools.handle_tasks_events));
        ctx_http.get("/tools/tasks/output", fusion_server_ex_wrapper(tools.handle_tasks_output));
        ctx_http.post("/tools/tasks", fusion_server_ex_wrapper(tools.handle_tasks_create));
        ctx_http.del("/tools/tasks", fusion_server_ex_wrapper(tools.handle_tasks_stop));
        if (!params.fusion_server_tools.empty()) {
            warn_names.push_back("server tools (experimental)");
        }
        if (!params.fusion_server_tools_runtime.empty()) {
            warn_names.push_back("tools runtime (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get("/tools", fusion_server_ex_wrapper(res_403));
        ctx_http.post("/tools", fusion_server_ex_wrapper(res_403));
        ctx_http.get("/tools/tasks/events", fusion_server_ex_wrapper(res_403));
        ctx_http.get("/tools/tasks/output", fusion_server_ex_wrapper(res_403));
        ctx_http.post("/tools/tasks", fusion_server_ex_wrapper(res_403));
        ctx_http.del("/tools/tasks", fusion_server_ex_wrapper(res_403));
    }

    if (!warn_names.empty()) {
        std::string features;
        for (const auto & name : warn_names) {
            if (!features.empty())
                features += ", ";
            features += name;
        }
        FUSION_SRV_WRN("security: %s enabled - do not expose to untrusted environments\n", features.c_str());
    }

    return true;
}

// must be declared after the variables used by shutdown_handler, so the thread is joined before they are destroyed
struct fusion_server_signal_handlers {
    std::thread th;
    std::atomic<bool> stopping{ false };

    void install() {
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
        if (signal_waiter == nullptr) {
            signal_waiter = new fusion_server_fd_waiter();
        }
        th = std::thread([this]() {
            std::vector<bool> ready;
            while (!stopping.load()) {
                signal_waiter->wait({}, ready, -1);
                const int signal = signal_received.exchange(0);
                if (signal != 0) {
                    shutdown_handler(signal);
                }
            }
        });
        struct sigaction sigint_action;
        sigint_action.sa_handler = fusion_server_signal_handler;
        sigemptyset(&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
        sigaction(SIGTERM, &sigint_action, NULL);
#elif defined(_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ?
                       (fusion_server_signal_handler(SIGINT), true) :
                       false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

    ~fusion_server_signal_handlers() {
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
        if (th.joinable()) {
            stopping.store(true);
            signal_waiter->wake();
            th.join();
        }
#endif
    }
};

// once the HTTP server listens: log the addresses and spawn fusion model-connect if asked, so the port is
// bound and the child startup health check reaches us. the destructor of connect_proc stops it
static bool fusion_server_on_listening(fusion_server_http_context & ctx_http,
                                       const fusion_common_params & params,
                                       fusion_server_connect & connect_proc) {
    for (const auto & address : ctx_http.listening_addresses) {
        FUSION_SRV_INF("listening on %s\n", address.c_str());
    }

    if (params.fusion_server_connect && !connect_proc.start(params, ctx_http.port)) {
        FUSION_SRV_ERR("%s", "exiting due to fusion-connect error\n");
        return false;
    }
    return true;
}

// throttled download progress, shared by the download worker and the model instances
struct fusion_server_download_progress : public fusion_common_download_callback {
    // called under the lock, the files are downloaded in parallel threads
    std::function<void(const fusion_common_download_progress &)> on_progress;
    std::function<bool()> fusion_server_should_stop;
    // throttle each file on its own, a shared timer lets a small, fast file (e.g. a draft) starve the updates of the others
    std::mutex mutex;
    std::unordered_map<std::string, int64_t> last_progress_time;

    void notify(const fusion_common_download_progress & p) {
        std::lock_guard<std::mutex> lk(mutex);
        on_progress(p);
    }
    void on_start(const fusion_common_download_progress & p) override { notify(p); }
    void on_update(const fusion_common_download_progress & p) override {
        int64_t now = fusion_tensor_time_ms();
        // the first update of a file always passes, it carries the file's total size
        std::lock_guard<std::mutex> lk(mutex);
        auto it = last_progress_time.find(p.url);
        if (it != last_progress_time.end() && now - it->second < 100) {
            return;
        }
        last_progress_time[p.url] = now;
        on_progress(p);
    }
    void on_done(const fusion_common_download_progress & p, bool) override { notify(p); }
    bool is_cancelled() const override { return fusion_server_should_stop ? fusion_server_should_stop() : false; }
};

// download messages a child sends to the router, see fusion_server_models::fusion_server_handle_child_state()
static void fusion_server_notify_download_progress(fusion_server_role & role,
                                                   const fusion_common_download_progress & p) {
    role.fusion_server_notify_to_router(fusion_server_state_to_str(FUSION_SERVER_STATE_DOWNLOADING),
                                        {
                                            { "url", p.url },
                                            { "downloaded", p.downloaded },
                                            { "total", p.total },
                                        });
}

// ends the download phase; the router acts on the role of the child that sent it
static void fusion_server_notify_download_result(fusion_server_role & role, bool ok) {
    role.fusion_server_notify_to_router(fusion_server_state_to_str(FUSION_SERVER_STATE_DOWNLOADING),
                                        {
                                            { "result", ok ? "download_finished" : "download_failed" },
                                        });
}

//
// download worker: a child of the router that pulls a model into the cache and reports the progress
//

static int fusion_server_run_download(fusion_common_params & params, fusion_server_role & role) {
    auto cancelled = std::make_shared<std::atomic<bool>>(false);

    // monitor stdin for cancellation command from the router
    std::thread signal_thread =
        role.fusion_server_setup([cancelled](int) { cancelled->store(true, std::memory_order_relaxed); });

    fusion_server_download_progress dl;
    dl.on_progress = [&role](const fusion_common_download_progress & p) {
        fusion_server_notify_download_progress(role, p);
    };
    dl.fusion_server_should_stop = [cancelled]() { return cancelled->load(std::memory_order_relaxed); };

    bool ok = true;
    try {
        fusion_common_models_handler handler = fusion_common_models_handler_init(params, FUSION_MODEL_EXAMPLE_SERVER);
        fusion_common_models_handler_apply(handler, params, &dl);
    } catch (const std::exception & e) {
        auto model_name = params.model.get_name();
        FUSION_SRV_ERR("download failed for model name=%s: %s\n", model_name.c_str(), e.what());
        ok = false;
    }

    fusion_server_notify_download_result(role, ok);

    // router should send CMD_ROUTER_TO_CHILD_EXIT after receiving the result
    if (signal_thread.joinable()) {
        signal_thread.join();
    }

    FUSION_SRV_INF("download completed %s\n", ok ? "successfully" : "with errors");
    return 0;
}

//
// measure worker: a child of the router, reports the memory a model needs without loading it
//

static int fusion_server_run_measure(fusion_common_params & params,
                                     fusion_server_role & role,
                                     fusion_common_models_handler & models_handler) {
    // the router sets --offline: only resolve the local path, never download
    try {
        fusion_common_models_handler_apply(models_handler, params);
    } catch (const std::exception & e) {
        FUSION_SRV_ERR("failed to resolve model: %s\n", e.what());
        return 1;
    }

    const std::string model_name = params.model.get_name();

    // NOT-IMPLEMENTED-TRACKED[E-112]: mmproj memory is missing from the
    // breakdown (multimodal models underestimated); blocked on a real
    // fusion_common_measure_memory implementation - the shim in
    // model_shim_misc.cpp still throws "not implemented".
    fusion_server_json payload;
    try {
        fusion_common_memory_reports m = fusion_common_measure_memory(params);
        payload = {
            { "result", "measured" },
            { "n_ctx_train", m.n_ctx_train },
            { "min", fusion_server_model_memory(m.n_ctx_min, m.info_min).fusion_server_to_json() },
            { "max", fusion_server_model_memory(m.n_ctx_max, m.info_max).fusion_server_to_json() },
        };
        FUSION_SRV_INF("memory measured for model name=%s at n_ctx=%u (min) and n_ctx=%u (max)\n", model_name.c_str(),
                       m.n_ctx_min, m.n_ctx_max);
    } catch (const std::exception & e) {
        FUSION_SRV_ERR("failed to measure memory for model name=%s: %s\n", model_name.c_str(), e.what());
        payload = {
            { "result", "failed" },
            { "error", e.what() },
        };
    }

    role.fusion_server_notify_to_router(fusion_server_state_to_str(FUSION_SERVER_STATE_MEASURING), payload);
    return 0;
}

//
// router
//

static int
fusion_server_run_router(fusion_common_params & params, int argc, char ** argv, const fusion_server_run_opts & opts) {
    FUSION_SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");

    // note: this is guaranteed to out-live ctx_http and tools
    fusion_server_mcp mcp_mgr;

    // the router loads no model, its context stays empty; the routes it does not proxy still need one
    fusion_server_context ctx_server;
    fusion_server_routes routes(params, ctx_server);
    fusion_server_tools tools;

    fusion_server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        FUSION_SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // setup server instances manager
    std::optional<fusion_server_models_routes> models_routes;
    try {
        models_routes.emplace(params, argc, argv);
    } catch (const std::exception & e) {
        FUSION_SRV_ERR("failed to initialize router models: %s\n", e.what());
        return 1;
    }

    // proxy handlers
    // note: routes.get_health stays the same
    routes.get_metrics = models_routes->proxy_get;
    routes.post_props = models_routes->proxy_post;
    routes.post_completions = models_routes->proxy_post;
    routes.post_completions_oai = models_routes->proxy_post;
    routes.post_chat_completions = models_routes->proxy_post;
    routes.post_control = models_routes->proxy_post;
    routes.post_responses_oai = models_routes->proxy_post;
    routes.post_transcriptions_oai = models_routes->proxy_post;
    routes.post_tts = models_routes->proxy_post;
    routes.post_speech_oai = models_routes->proxy_post;
    routes.ws_realtime = models_routes->fusion_server_proxy_ws;
    routes.post_anthropic_messages = models_routes->proxy_post;
    routes.post_anthropic_count_tokens = models_routes->proxy_post;
    routes.post_infill = models_routes->proxy_post;
    routes.post_embeddings = models_routes->proxy_post;
    routes.post_embeddings_oai = models_routes->proxy_post;
    routes.post_rerank = models_routes->proxy_post;
    routes.post_systemone = models_routes->proxy_post;
    routes.post_tokenize = models_routes->proxy_post;
    routes.post_detokenize = models_routes->proxy_post;
    routes.post_apply_template = models_routes->proxy_post;
    routes.post_chat_completions_tok = models_routes->proxy_post;
    routes.post_responses_tok_oai = models_routes->proxy_post;
    routes.get_lora_adapters = models_routes->proxy_get;
    routes.post_lora_adapters = models_routes->proxy_post;
    routes.get_slots = models_routes->proxy_get;
    routes.post_slots = models_routes->proxy_post;

    // custom routes for router
    routes.get_props = models_routes->get_router_props;
    routes.get_models = models_routes->get_router_models;

    ctx_http.post("/models", fusion_server_ex_wrapper(models_routes->post_router_models));
    ctx_http.post("/models/load", fusion_server_ex_wrapper(models_routes->post_router_models_load));
    ctx_http.post("/models/unload", fusion_server_ex_wrapper(models_routes->post_router_models_unload));
    ctx_http.get("/models/sse", fusion_server_ex_wrapper(models_routes->get_router_models_sse));
    ctx_http.del("/models", fusion_server_ex_wrapper(models_routes->del_router_models));

    fusion_server_register_routes(ctx_http, routes);
    fusion_server_register_stream_routes(ctx_http, models_routes->router_stream_get,
                                         models_routes->router_streams_lookup, models_routes->router_stream_delete);

    if (!fusion_server_setup_features(ctx_http, params, mcp_mgr, tools, FUSION_SERVER_ROLE_ROUTER)) {
        return 1;
    }

    auto clean_up = [&models_routes, &mcp_mgr]() {
        FUSION_SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        fusion_server_stream_session_manager_stop();
        if (models_routes.has_value()) {
            models_routes->stopping.store(true);  // maybe redundant, but just to be safe
            models_routes->models.fusion_server_unload_all();
        }
        mcp_mgr.shutdown();
        fusion_model_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        FUSION_SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }
    ctx_http.fusion_server_is_ready.store(true);

    shutdown_handler = [&](int) {
        if (models_routes.has_value()) {
            // important to disconnect any SSE clients
            models_routes->stopping.store(true);
        }
        mcp_mgr.shutdown();
        ctx_http.stop();
    };

    try {
        models_routes->models.fusion_server_load_startup_models();
    } catch (const std::exception & e) {
        FUSION_SRV_ERR("failed to load models on startup: %s\n", e.what());
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    fusion_server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    fusion_server_connect connect_proc;
    if (!fusion_server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (!params.models_preset_hf.empty()) {
        FUSION_SRV_WRN("NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
        FUSION_SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
    }

    ctx_http.join();  // keep the main thread alive

    // when the HTTP server stops, clean up and exit
    clean_up();

    return 0;
}

//
// instance
//

static int fusion_server_run_instance(fusion_common_params & params,
                                      fusion_server_role & role,
                                      fusion_common_models_handler & models_handler,
                                      const fusion_server_run_opts & opts) {
    // a router child reports its state to the router, a single-model server to its own /models/sse clients
    const bool managed = role.fusion_server_is_managed_by_router();
    const std::string model_name = fusion_server_get_model_name(params);
    fusion_server_models_sse sse(/* replay_last */ true);
    std::atomic<bool> sse_stopping = false;

    auto notify = [&](const std::string & event, const fusion_server_json & data = nullptr) {
        if (!managed) {
            sse.notify(event, model_name, data);
        }
    };
    auto notify_status = [&](fusion_server_model_status status,
                             fusion_server_json data = fusion_server_json::object()) {
        data["status"] = fusion_server_model_status_to_string(status);
        notify("status_change", data);
    };

    // note: this is guaranteed to out-live ctx_http and tools
    fusion_server_mcp mcp_mgr;

    // struct that contains fusion model context and inference
    fusion_server_context ctx_server;
    fusion_server_routes routes(params, ctx_server);
    fusion_server_tools tools;

    fusion_server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        FUSION_SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    fusion_server_register_routes(ctx_http, routes);
    fusion_server_register_stream_routes(ctx_http, fusion_server_stream_make_get_handler(),
                                         fusion_server_stream_make_lookup_handler(),
                                         fusion_server_stream_make_delete_handler());
    if (!managed) {
        ctx_http.get("/models/sse", fusion_server_ex_wrapper(sse.fusion_server_make_handler(
                                        [&sse_stopping]() { return sse_stopping.load(std::memory_order_relaxed); })));
    }

    // Single-model instance: the one model is already loaded by this process,
    // so load/unload are acknowledgement-only. The UI's ModelsService.load /
    // unload POST {model} and reads {success}; a mismatched name is a 400,
    // never a silent success. Router mode keeps the real handlers
    // (post_router_models_load/unload); router children never see browsers.
    if (!managed) {
        auto instance_model_ack = [&params,
                                   &model_name](const fusion_server_http_req & req) -> fusion_server_http_res_ptr {
            auto res = std::make_unique<fusion_server_http_res>();
            fusion_server_json body = fusion_server_json::parse(req.body);
            const std::string name = fusion_server_json_value(body, "model", std::string());
            if (name.empty()) {
                res->status = 400;
                res->data = fusion_server_safe_json_to_str(fusion_server_format_error_response(
                    "\"model\" is required", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if (name != model_name && name != params.model.path && name != fusion_server_get_model_name(params)) {
                res->status = 400;
                res->data = fusion_server_safe_json_to_str(fusion_server_format_error_response(
                    "model '" + name +
                        "' is not the loaded model of this single-model server (use a router to load other models)",
                    FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            res->status = 200;
            res->data = fusion_server_safe_json_to_str({ { "success", true }, { "model", model_name } });
            return res;
        };
        ctx_http.post("/models/load", fusion_server_ex_wrapper(instance_model_ack));
        ctx_http.post("/models/unload", fusion_server_ex_wrapper(instance_model_ack));
    }

    if (!fusion_server_setup_features(ctx_http, params, mcp_mgr, tools, FUSION_SERVER_ROLE_INSTANCE)) {
        return 1;
    }

    // setup clean up function, to be called before exit
    auto clean_up = [&ctx_http, &ctx_server, &mcp_mgr, &sse_stopping]() {
        FUSION_SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        fusion_server_stream_session_manager_stop();
        sse_stopping.store(true);  // disconnect the SSE clients
        ctx_http.stop();
        ctx_server.terminate();
        mcp_mgr.shutdown();
        fusion_model_backend_free();
    };

    shutdown_handler = [&](int) {
        sse_stopping.store(true);
        mcp_mgr.shutdown();
        // this will unblock start_loop()
        ctx_server.terminate();
    };

    // start the HTTP server before downloading and loading the model to be able to serve /health and /models/sse requests
    if (!ctx_http.start()) {
        clean_up();
        FUSION_SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    // -hf / docker: download if needed and resolve the local path; a router child relays the transfer to the router, a single-model server to its own SSE clients
    if (opts.resolve_model) {
        fusion_server_json progress =
            fusion_server_json::object();  // url -> {done, total}, the same shape as the router sends
        fusion_server_download_progress dl;
        dl.on_progress = [&](const fusion_common_download_progress & p) {
            if (p.total == 0) {
                return;  // not started yet, or found in the cache
            }
            progress[p.url] = {
                { "done", p.downloaded },
                { "total", p.total },
            };
            if (managed) {
                fusion_server_notify_download_progress(role, p);
            } else {
                notify("download_progress", { { "progress", progress } });
            }
        };
        try {
            fusion_common_models_handler_apply(models_handler, params, &dl);
            if (!progress.empty()) {
                if (managed) {
                    // the router ends the download feed, the instance keeps loading the model
                    fusion_server_notify_download_result(role, true);
                } else {
                    notify("download_finished");
                }
            }
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("failed to download model: %s\n", e.what());
            if (managed) {
                // unconditional: the router client must see the result even when no file was downloaded yet
                fusion_server_notify_download_result(role, false);
            }
            notify("download_failed");
            notify_status(FUSION_SERVER_MODEL_STATUS_UNLOADED, { { "exit_code", 1 } });
            clean_up();
            ctx_http.join();
            return 1;
        }
    }

    // setup communication child --> router, or to the SSE clients
    ctx_server.fusion_server_set_state_callback([&](fusion_server_state state, fusion_server_json payload) {
        if (managed) {
            role.fusion_server_notify_to_router(fusion_server_state_to_str(state), payload);
            return;
        }
        switch (state) {
            case FUSION_SERVER_STATE_LOADING:
                notify_status(FUSION_SERVER_MODEL_STATUS_LOADING, { { "progress", payload } });
                break;
            case FUSION_SERVER_STATE_READY:
                notify_status(FUSION_SERVER_MODEL_STATUS_LOADED);
                break;  // wakeup from sleeping
            case FUSION_SERVER_STATE_SLEEPING:
                notify_status(FUSION_SERVER_MODEL_STATUS_SLEEPING);
                break;
            default:
                break;
        }
    });

    notify_status(FUSION_SERVER_MODEL_STATUS_LOADING);

    if (!ctx_server.fusion_server_load_model(params)) {
        notify_status(FUSION_SERVER_MODEL_STATUS_UNLOADED, { { "exit_code", 1 } });
        clean_up();
        ctx_http.join();
        FUSION_SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }

    routes.fusion_server_update_meta(ctx_server);
    ctx_http.fusion_server_is_ready.store(true);

    FUSION_SRV_INF("%s", "model loaded\n");

    fusion_server_json info = routes.fusion_server_get_model_info();
    fusion_server_json memory;
    if (const auto * ll_ctx = ctx_server.fusion_server_get_model_context()) {
        memory = fusion_server_model_memory(fusion_model_n_ctx(ll_ctx), fusion_common_memory_breakdown_rows(ll_ctx))
                     .fusion_server_to_json();
    }

    {
        fusion_server_json data = { { "info", info } };
        if (!memory.is_null()) {
            data["memory"] = memory;
        }
        notify_status(FUSION_SERVER_MODEL_STATUS_LOADED, data);
    }

    fusion_server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    fusion_server_connect connect_proc;
    if (!fusion_server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    // optionally, notify router server that this instance is ready
    std::thread monitor_thread;
    if (managed) {
        monitor_thread = role.fusion_server_setup(shutdown_handler);
        // the router tracks device memory from these reports
        if (!memory.is_null()) {
            info["memory"] = memory;
        }
        role.fusion_server_notify_to_router(fusion_server_state_to_str(FUSION_SERVER_STATE_READY), info);
    }

    // this call blocks the main thread until queue_tasks.terminate() is called
    ctx_server.fusion_server_start_loop();

    clean_up();
    ctx_http.join();
    if (monitor_thread.joinable()) {
        monitor_thread.join();
    }

    auto * ll_ctx = ctx_server.fusion_server_get_model_context();
    if (ll_ctx != nullptr) {
        fusion_common_memory_breakdown_print(ll_ctx);
    }

    return 0;
}

//
// entry points
//

static int fusion_server_run(fusion_common_params & params,
                             int argc,
                             char ** argv,
                             fusion_server_role & role,
                             const fusion_server_run_opts & opts) {
    fusion_common_models_handler models_handler;

    // -hf may name a preset repo, which makes this a router: settle that before deciding the role
    if (opts.resolve_model && !params.model.hf_repo.empty()) {
        try {
            models_handler = fusion_common_models_handler_init(params, FUSION_MODEL_EXAMPLE_SERVER);
            if (fusion_common_models_handler_is_preset_repo(models_handler)) {
                // apply the preset and start the server in router mode
                fusion_common_models_handler_apply(models_handler, params);
            }
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("failed to fetch model metadata: %s\n", e.what());
            return 1;
        }
    }

    const fusion_server_role_type role_type = fusion_server_role_detect(params, role);

    // only an instance loads a model; the others must not touch the GPU, so skip the
    // device enumeration for them and the CUDA primary context stays uncreated
    fusion_common_params_print_info(params, role_type == FUSION_SERVER_ROLE_INSTANCE);

    if (!fusion_server_prepare_params(params, role_type)) {
        return 1;
    }

    switch (role_type) {
        case FUSION_SERVER_ROLE_DOWNLOAD:
            return fusion_server_run_download(params, role);
        case FUSION_SERVER_ROLE_MEASURE:
            return fusion_server_run_measure(params, role, models_handler);
        case FUSION_SERVER_ROLE_ROUTER:
            return fusion_server_run_router(params, argc, argv, opts);
        case FUSION_SERVER_ROLE_INSTANCE:
            return fusion_server_run_instance(params, role, models_handler, opts);
    }

    FUSION_TENSOR_ABORT("invalid server role");
}

int fusion_server_main(int argc, char ** argv) {
    fusion_server_role role;

    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if a child (MCP server, tools runtime) exits while we are writing to its stdin
    signal(SIGPIPE, SIG_IGN);
#endif

    // own arguments required by this example
    fusion_common_params params;

    fusion_common_init();

    // start the stream session manager GC right after common init, before any HTTP route can
    // touch it. lifecycle is symmetric, stop_gc() runs in clean_up() before backend free
    fusion_server_stream_session_manager_start();

    if (!fusion_common_params_parse(argc, argv, params, FUSION_MODEL_EXAMPLE_SERVER)) {
        return 1;
    }

    FUSION_SRV_INF("%s", "initializing ...\n");

    fusion_model_backend_init();
    fusion_model_numa_init(params.numa);

    const int result = fusion_server_run(params, argc, argv, role, fusion_server_run_opts{});
    fusion_common_log_flush(fusion_common_log_main());
    return result;
}

int fusion_server_main(fusion_common_params & params, int argc, char ** argv) {
    // embedded in fusion model-cli: it handles the signals, and the model is resolved already
    fusion_server_run_opts opts;
    opts.install_signal_handlers = false;
    opts.resolve_model = false;

    fusion_server_role role;
    return fusion_server_run(params, argc, argv, role, opts);
}
