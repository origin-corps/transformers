// Adapted from the pinned upstream model-server sources (tools/server/server-http.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_shim_common.h"
#include "model_shim_misc.h"
#include "model_http.h"
#include "model_common.h"
#include "model_ui_stub.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <mutex>

//
// HTTP implementation using cpp-httplib
//

class fusion_server_http_context::fusion_server_Impl {
public:
    std::vector<std::unique_ptr<httplib::Server>> servers;
    std::vector<std::string> hosts;
    std::vector<std::thread> threads; // one thread per listener
    std::unique_ptr<httplib::ThreadPool> pool; // single pool shared among all listeners
    int n_threads_http = 0;
};

class fusion_server_http_task_queue : public httplib::TaskQueue {
    httplib::ThreadPool & pool;
public:
    explicit fusion_server_http_task_queue(httplib::ThreadPool & pool) : pool(pool) {}
    bool enqueue(std::function<void()> fn) override { return pool.enqueue(std::move(fn)); }
    // note: must call join() to drain the pool
    void shutdown() override { /* no-op */ }
};

fusion_server_http_context::fusion_server_http_context()
    : pimpl(std::make_unique<fusion_server_Impl>())
{}

fusion_server_http_context::~fusion_server_http_context() {
    // just in case any exit paths that forget to call join()
    try {
        stop();
        join();
    } catch (const std::exception & e) {
        FUSION_SRV_ERR("failed to stop HTTP server: %s\n", e.what());
    } catch (...) {
        FUSION_SRV_ERR("%s", "failed to stop HTTP server\n");
    }
}

static void fusion_server_log_server_request(const httplib::Request & req, const httplib::Response & res) {
    // skip logging requests that are regularly sent, to avoid log spam
    if (req.path == "/health"
        || req.path == "/v1/health"
        || req.path == "/models"
        || req.path == "/v1/models"
        || req.path == "/props"
        || req.path == "/metrics"
    ) {
        return;
    }

    // reminder: this function is not covered by httplib's exception handler; if someone does more complicated stuff, think about wrapping it in try-catch

    FUSION_SRV_TRC("done request: %s %s %s %d\n", req.method.c_str(), req.path.c_str(), req.remote_addr.c_str(), res.status);

    FUSION_SRV_DBG("request:  %s\n", req.body.c_str());
    FUSION_SRV_DBG("response: %s\n", res.body.c_str());
}

static std::string fusion_server_ascii_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// true if the text is a dotted IPv4 address in 127.0.0.0/8
static bool fusion_server_ipv4_is_loopback(const std::string & s) {
    unsigned a, b, c, d;
    char tail;
    return std::sscanf(s.c_str(), "%u.%u.%u.%u%c", &a, &b, &c, &d, &tail) == 4 && a == 127 && b < 256 && c < 256 && d < 256;
}

// true if the address is loopback: 127.0.0.0/8, ::1 or an IPv4 mapped 127.0.0.0/8
static bool fusion_server_addr_is_loopback(const std::string & addr) {
    static const std::string mapped = "::ffff:";
    if (addr.compare(0, mapped.size(), mapped) == 0) {
        return fusion_server_ipv4_is_loopback(addr.substr(mapped.size()));
    }
    return addr == "::1" || fusion_server_ipv4_is_loopback(addr);
}

// the name of a Host header value, lowercase, without port and IPv6 brackets
static std::string fusion_server_host_name(const std::string & host) {
    if (!host.empty() && host[0] == '[') {
        const size_t end = host.find(']');
        return end == std::string::npos ? "" : fusion_server_ascii_lower(host.substr(1, end - 1));
    }
    return fusion_server_ascii_lower(host.substr(0, host.find(':')));
}

// DNS rebinding guard: a page whose own name resolves to 127.0.0.1 reaches a loopback
// connection with that name in Host, so Host names loopback or the host of an allowed origin
static bool fusion_server_request_host_is_allowed(const std::string & cors_origins, const httplib::Request & req) {
    if (!fusion_server_addr_is_loopback(req.local_addr)) {
        return true;
    }
    const std::string host = req.get_header_value("Host");
    const std::string name = fusion_server_host_name(host);
    // the unspecified addresses only reach this machine, e.g. curl http://0.0.0.0:8080
    if (name == "localhost" || name == "0.0.0.0" || name == "::" || fusion_server_addr_is_loopback(name)) {
        return true;
    }
    if (cors_origins == "localhost") {
        return false;
    }
    for (const auto & entry : fusion_common_string_split<std::string>(cors_origins, ',')) {
        const std::string allowed = fusion_common_string_strip(entry);
        const size_t sep = allowed.find("://");
        if (sep != std::string::npos && fusion_server_ascii_lower(allowed.substr(sep + 3)) == fusion_server_ascii_lower(host)) {
            return true;
        }
    }
    return false;
}

// CSRF guard when CORS is not "*"
// no ACAO header only hides the response, browsers still send simple requests (text/plain POST, no-cors GET), so reject them here
static bool fusion_server_request_origin_is_allowed(const std::string & cors_origins, const httplib::Request & req, bool is_frontend_path) {
    if (cors_origins == "*") {
        return true;
    }

    if (!fusion_server_request_host_is_allowed(cors_origins, req)) {
        return false;
    }

    const std::string origin = req.get_header_value("Origin");
    if (!origin.empty()) {
        // same-origin, e.g. UI opened via LAN address
        const std::string host = req.get_header_value("Host");
        const size_t sep = origin.find("://");
        if (!host.empty() && sep != std::string::npos && fusion_server_ascii_lower(origin.substr(sep + 3)) == fusion_server_ascii_lower(host)) {
            return true;
        }
        if (cors_origins == "localhost") {
            return false; // same-origin only, other localhost ports can be untrusted apps
        }
        for (const auto & allowed : fusion_common_string_split<std::string>(cors_origins, ',')) {
            if (fusion_common_string_strip(allowed) == origin) {
                return true;
            }
        }
        return false;
    }

    // no Origin: non-browser client or browser no-cors GET; if cross-site, only allow navigation to the UI
    const std::string site = req.get_header_value("Sec-Fetch-Site");
    if (site == "cross-site" || site == "same-site") {
        return req.method == "GET" && req.get_header_value("Sec-Fetch-Mode") == "navigate" && is_frontend_path;
    }
    return true;
}

// For Google Cloud Platform deployment compatibility
struct gcp_params {
    bool enabled;
    std::string path_health;
    std::string path_predict;
    int port;

    // Ref: https://docs.cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements#aip-variables
    gcp_params() {
        enabled = getenv("AIP_MODE", "") == "PREDICTION";
        path_health = getenv("AIP_HEALTH_ROUTE", "", true); // default: using the route defined in server.cpp
        path_predict = getenv("AIP_PREDICT_ROUTE", "/predict", true);
        port = std::stoi(getenv("AIP_HTTP_PORT", "8080"));
    }

    static std::string getenv(const char * name, const std::string & default_value, bool ensure_leading_slash = false) {
        const auto * value = std::getenv(name);
        if (value == nullptr || value[0] == '\0') {
            return default_value;
        }
        std::string val = value;
        if (ensure_leading_slash && !val.empty() && val[0] != '/') {
            val.insert(val.begin(), '/');
        }
        return val;
    }
};

bool fusion_server_http_context::init(const fusion_common_params & params) {
    const gcp_params gcp;

    path_prefix = params.api_prefix;
    port = params.port;

    if (gcp.enabled) {
        FUSION_SRV_TRC("Google Cloud Platform compat: health route = %s, predict route = %s, port = %d\n", gcp.path_health.c_str(), gcp.path_predict.c_str(), gcp.port);

        if (port != gcp.port) {
            FUSION_SRV_WRN("Google Cloud Platform compat: overriding server port %d with AIP_HTTP_PORT %d\n", port, gcp.port);
        }

        port = gcp.port;
    }

    pimpl->hosts = params.hostnames;
    size_t n_tcp_hosts = 0;
    for (const auto & host : pimpl->hosts) {
        if (!fusion_common_string_ends_with(host, ".sock")) {
            n_tcp_hosts++;
        }
    }
    if (port == 0 && n_tcp_hosts > 1) {
        FUSION_SRV_ERR("%s", "--port 0 is not supported with multiple TCP addresses\n");
        return false;
    }
    for (size_t i = 0; i < pimpl->hosts.size(); ++i) {
        pimpl->servers.emplace_back();
        if (!fusion_server_init_listener(params)) {
            return false;
        }
        // with multiple TCP addresses, [::] must not also claim 0.0.0.0
        if (n_tcp_hosts > 1) {
            pimpl->servers.back()->set_ipv6_v6only(true);
        }
    }

    pimpl->n_threads_http = params.n_threads_http;
    if (pimpl->n_threads_http < 1) {
        // +4 threads for monitoring, health and MCP.
        pimpl->n_threads_http = std::max(params.n_parallel + 4, static_cast<int32_t>(std::thread::hardware_concurrency() - 1));
    }
    FUSION_SRV_TRC("using %d threads for HTTP server\n", pimpl->n_threads_http);
    return true;
}

bool fusion_server_http_context::fusion_server_init_listener(const fusion_common_params & params) {
    auto & srv = pimpl->servers.back();

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    if (!params.ssl_file_key.empty() && !params.ssl_file_cert.empty()) {
        FUSION_SRV_TRC("running with SSL: key = %s, cert = %s\n", params.ssl_file_key.c_str(), params.ssl_file_cert.c_str());
        srv = std::make_unique<httplib::SSLServer>(
            params.ssl_file_cert.c_str(), params.ssl_file_key.c_str()
        );
        is_ssl = true;
    } else {
        FUSION_SRV_TRC("%s", "running without SSL\n");
        srv = std::make_unique<httplib::Server>();
    }
#else
    if (params.ssl_file_key != "" && params.ssl_file_cert != "") {
        FUSION_SRV_ERR("%s", "the server is built without SSL support\n");
        return false;
    }
    srv.reset(new httplib::Server());
#endif

    srv->set_default_headers({{"Server", "llama.cpp"}});
    // srv->set_logger(log_server_request); // TODO @ngxson : this is too spamy, no very useful; improve it in the future
    srv->set_exception_handler([](const httplib::Request &, httplib::Response & res, const std::exception_ptr & ep) {
        // this is fail-safe; exceptions should already handled by `ex_wrapper`

        std::string message;
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception & e) {
            message = e.what();
        } catch (...) {
            message = "Unknown Exception";
        }

        res.status = 500;
        res.set_content(message, "text/plain");
        FUSION_SRV_ERR("got exception: %s\n", message.c_str());
    });

    srv->set_error_handler([](const httplib::Request &, httplib::Response & res) {
        // ADAPT-L3-UI404: keep a handler-provided 404 body (UI-severed GET /);
        // empty-body 404s still get the File Not Found JSON below.
        if (res.status == 404 && res.body.empty()) {
            res.set_content(
                fusion_server_safe_json_to_str(fusion_server_json {
                    {"error", {
                        {"message", "File Not Found"},
                        {"type", "not_found_error"},
                        {"code", 404}
                    }}
                }),
                "application/json; charset=utf-8"
            );
        }
        // for other error codes, we skip processing here because it's already done by res->error()
    });

    // set timeouts and change hostname and port
    srv->set_read_timeout (params.timeout_read);
    srv->set_write_timeout(params.timeout_write);
    srv->set_socket_options([reuse_port = params.reuse_port](const socket_t sock) {
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
        if (reuse_port) {
#ifdef SO_REUSEPORT
            httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEPORT, 1);
#else
            FUSION_SRV_WRN("%s", "SO_REUSEPORT is not supported\n");
#endif
        }
    });

    if (params.api_keys.size() == 1) {
        const auto key = params.api_keys[0];
        const std::string substr = key.substr(std::max(static_cast<int>(key.length() - 4), 0));
        FUSION_SRV_TRC("api_keys: ****%s\n", substr.c_str());
    } else if (params.api_keys.size() > 1) {
        FUSION_SRV_TRC("api_keys: %zu keys loaded\n", params.api_keys.size());
    }

    //
    // Middlewares
    //

    // Frontend paths. UI-SEVERANCE (Fusion): no frontend assets are bundled in this
    // build, so "/" is the only frontend path (see model_ui_stub.h).
    static const std::unordered_set<std::string> frontend_paths = { "/" };

    // Public endpoints - API routes plus all embedded UI assets
    static const std::unordered_set<std::string> get_public_endpoints = []() {
        std::unordered_set<std::string> endpoints {
            "/health",
            "/v1/health",
        };
        endpoints.insert(frontend_paths.begin(), frontend_paths.end());
        return endpoints;
    }();

    auto middleware_validate_api_key = [api_keys = params.api_keys](const httplib::Request & req, httplib::Response & res) {
        // If API key is not set, skip validation
        if (api_keys.empty()) {
            return true;
        }

        // If path is public or a UI asset, skip validation
        if (get_public_endpoints.count(req.path)) {
            return true;
        }

        // Check for API key in the Authorization header
        std::string req_api_key = req.get_header_value("Authorization");
        if (req_api_key.empty()) {
            // retry with anthropic header
            req_api_key = req.get_header_value("X-Api-Key");
        }

        // remove the "Bearer " prefix if needed
        static std::string prefix = "Bearer ";
        if (req_api_key.substr(0, prefix.size()) == prefix) {
            req_api_key = req_api_key.substr(prefix.size());
        }

        // validate the API key
        if (std::find(api_keys.begin(), api_keys.end(), req_api_key) != api_keys.end()) {
            return true; // API key is valid
        }

        // API key is invalid or not provided
        res.status = 401;
        res.set_content(
            fusion_server_safe_json_to_str(fusion_server_json {
                {"error", {
                    {"message", "Invalid API Key"},
                    {"type", "authentication_error"},
                    {"code", 401}
                }}
            }),
            "application/json; charset=utf-8"
        );

        FUSION_SRV_WRN("%s", "unauthorized: Invalid API Key\n");

        return false;
    };

    auto middleware_server_state = [this](const httplib::Request & req, httplib::Response & res) {
        if (!fusion_server_is_ready.load()) {
            if (frontend_paths.count(req.path)) {
                return true; // frontend asset, allow it to load and show "loading"
            }
            if (req.path == "/models/sse") {
                return true; // reports the download and loading progress
            }
            // no endpoints are allowed to be accessed when the server is not ready
            // this is to prevent any data races or inconsistent states
            res.status = 503;
            res.set_content(
                fusion_server_safe_json_to_str(fusion_server_json {
                    {"error", {
                        {"message", "Loading model"},
                        {"type", "unavailable_error"},
                        {"code", 503}
                    }}
                }),
                "application/json; charset=utf-8"
            );
            return false;
        }
        return true;
    };

    // a router child has no API key; the router strips the browser headers, so only a browser sends them here
    const bool managed_by_router = std::getenv(FUSION_SERVER_ENV_ROUTER_PORT) != nullptr;

    // register server middlewares
    srv->set_pre_routing_handler([&params, managed_by_router, middleware_validate_api_key, middleware_server_state](const httplib::Request & req, httplib::Response & res) {
        if (managed_by_router && (req.has_header("Origin") || req.has_header("Sec-Fetch-Site") || req.has_header("Sec-Fetch-Mode"))) {
            FUSION_SRV_WRN("rejected browser request on router child: %s %s\n", req.method.c_str(), req.path.c_str());
            res.status = 403;
            res.set_content(
                fusion_server_safe_json_to_str(fusion_server_json {
                    {"error", {
                        {"message", "Browser requests must go through the router"},
                        {"type", "permission_error"},
                        {"code", 403}
                    }}
                }),
                "application/json; charset=utf-8"
            );
            return httplib::Server::HandlerResponse::Handled;
        }
        if (params.cors_origins == "*") {
            // any origin: with credentials the header can't be "*", so the request's own origin is echoed back
            res.set_header("Access-Control-Allow-Origin", params.cors_credentials ? req.get_header_value("Origin") : "*");
        } else if (params.cors_origins == "localhost") {
            // special case: same-origin only, no CORS header needed
        } else {
            // a list of origins: the header takes one origin, never the list, so the request's
            // own origin is echoed back when it is one of them, and left out otherwise
            const std::string origin = req.get_header_value("Origin");
            for (const auto & allowed : fusion_common_string_split<std::string>(params.cors_origins, ',')) {
                if (!origin.empty() && fusion_common_string_strip(allowed) == origin) {
                    res.set_header("Access-Control-Allow-Origin", origin);
                    res.set_header("Vary", "Origin");
                    break;
                }
            }
        }
        // If this is OPTIONS request, skip validation because browsers don't include Authorization header
        if (req.method == "OPTIONS") {
            res.set_header("Access-Control-Allow-Credentials", params.cors_credentials ? "true" : "false");
            res.set_header("Access-Control-Allow-Methods",     params.cors_methods);
            res.set_header("Access-Control-Allow-Headers",     params.cors_headers);
            res.set_content("", "text/html"); // blank response, no data
            return httplib::Server::HandlerResponse::Handled; // skip further processing
        }
        if (!fusion_server_request_origin_is_allowed(params.cors_origins, req, frontend_paths.count(req.path) > 0)) {
            FUSION_SRV_WRN("(CORS) rejected cross-origin request: %s %s, host = '%s', origin = '%s', sec-fetch-site = '%s'\n",
                    req.method.c_str(), req.path.c_str(), req.get_header_value("Host").c_str(),
                    req.get_header_value("Origin").c_str(), req.get_header_value("Sec-Fetch-Site").c_str());
            res.status = 403;
            res.set_content(
                fusion_server_safe_json_to_str(fusion_server_json {
                    {"error", {
                        {"message", "Cross-origin request not allowed (see --cors-origins)"},
                        {"type", "permission_error"},
                        {"code", 403}
                    }}
                }),
                "application/json; charset=utf-8"
            );
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!middleware_server_state(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!middleware_validate_api_key(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    srv->new_task_queue = [this] {
        return new fusion_server_http_task_queue(*pimpl->pool);
    };

    //
    // Fusion Chat setup
    //

    // Use new `params.ui` field (backed by old `params.webui` for compat)
    if (!params.ui) {
        FUSION_SRV_INF("%s", "The UI is disabled\n");
        FUSION_SRV_INF("%s", "Use --ui/--no-ui (or deprecated --webui/--no-webui) to enable/disable\n");
    } else {
        // register static assets routes
        if (!params.public_path.empty()) {
            // Set the base directory for serving static files
            if (const auto is_found = srv->set_mount_point(params.api_prefix + "/", params.public_path); !is_found) {
                FUSION_SRV_ERR("static assets path not found: %s\n", params.public_path.c_str());
                return false;
            }
        } else {
#if defined(FUSION_SERVER_UI_HAS_ASSETS)
            static auto handle_gzip_header = [](const httplib::Request & req, httplib::Response & res) {
                if (!fusion_server_ui_use_gzip()) {
                    // no gzip build, skip
                    return true;
                }
                if (req.get_header_value("Accept-Encoding").find("gzip") == std::string::npos) {
                    res.status = 415; // unsupported media type
                    res.set_content("Error: gzip is not supported by this browser", "text/plain");
                    return false;
                } else {
                    res.set_header("Content-Encoding", "gzip");
                }
                return true;
            };

            // Hashed assets never change under a given name, so they can be cached forever.
            // `index.html` is the exception: its name is stable while its contents change on
            // every build, and it is what names the hashed asset versions the UI loads.
            static constexpr auto cache_immutable  = "public, max-age=31536000, immutable";
            static constexpr auto cache_revalidate = "no-cache";

            // Serves an asset with ETag/304 handling, under the given caching policy.
            auto serve_asset_cached = [](const std::string & name, bool isolation, const char * cache_control) {
                return [name, isolation, cache_control](const httplib::Request & req, httplib::Response & res) {
                    if (!handle_gzip_header(req, res)) {
                        return true; // returns error message
                    }
                    const fusion_server_ui_asset * a = fusion_server_ui_find_asset(name);
                    if (!a) { res.status = 404; return false; }
                    res.set_header("ETag", a->etag);
                    if (const std::string & inm = req.get_header_value("If-None-Match");
                        !inm.empty() && (inm == a->etag || inm == std::string("W/") + a->etag)) {
                        res.status = 304;
                        return false;
                    }
                    if (isolation) {
                        // credentialless, not require-corp: remote images such as MCP server icons
                        // load straight from their host, without credentials
                        res.set_header("Cross-Origin-Embedder-Policy", "credentialless");
                        res.set_header("Cross-Origin-Opener-Policy",   "same-origin");
                    }
                    res.set_header("Cache-Control", cache_control);
                    res.set_content(reinterpret_cast<const char*>(a->data), a->size, a->type.c_str());
                    return false;
                };
            };

            auto serve_asset_nocache = [](const std::string & name) {
                return [name](const httplib::Request & req, httplib::Response & res) {
                    if (!handle_gzip_header(req, res)) {
                        return true; // returns error message
                    }
                    const fusion_server_ui_asset * a = fusion_server_ui_find_asset(name);
                    if (!a) {
                        res.status = 404;
                        return false;
                    }
                    res.set_header("Cache-Control", "no-cache");
                    res.set_content(reinterpret_cast<const char*>(a->data), a->size, a->type.c_str());
                    return false;
                };
            };

            // main index file -- revalidated, so a new build is picked up on the next load
            srv->Get(params.api_prefix + "/",           serve_asset_cached("index.html", true, cache_revalidate));
            srv->Get(params.api_prefix + "/index.html", serve_asset_cached("index.html", true, cache_revalidate));

            // All remaining assets registered directly from the embedded asset table.
            // PWA revalidation files (service workers, manifest, version.json) use no-cache;
            // everything else is immutable.
            static const std::unordered_set<std::string> no_cache_names = {
                "service-worker.js",
                "sw.js",
                "manifest.webmanifest",
                "_app/version.json",
                "build.json"
            };

            for (const auto & a : fusion_server_ui_get_assets()) {
                if (a.name == "index.html") continue;  // served at "/" and "/index.html" above
                if (no_cache_names.count(a.name)) {
                    FUSION_SRV_DBG("serve nocache for %s\n", a.name.c_str());
                    srv->Get(params.api_prefix + "/" + a.name, serve_asset_nocache(a.name));
                } else {
                    srv->Get(params.api_prefix + "/" + a.name, serve_asset_cached(a.name, false, cache_immutable));
                }
            }

#endif
        }
    }

    // UI-SEVERANCE (Fusion): with no bundled frontend and no user-supplied mount point,
    // GET / answers with a JSON error instead of serving an asset.
    if (params.public_path.empty()) {
        srv->Get(params.api_prefix + "/", [](const httplib::Request &, httplib::Response & res) {
            res.status = 404;
            res.set_content(
                fusion_server_safe_json_to_str(json {
                    {"error", {
                        {"message", "No frontend is bundled with this server build"},
                        {"type", "not_found_error"},
                        {"code", 404}
                    }}
                }),
                "application/json; charset=utf-8"
            );
        });
    }

    // a browser that used the built-in UI keeps its service worker, so it shows the old UI even after the UI is replaced or disabled
    // answer the worker's update check with a worker that removes itself; a worker file in public_path is served first
    // sw.js is the worker path of older UI builds, service-worker.js the current one
    if (!params.ui || !params.public_path.empty()) {
        const auto serve_sw_remove = [](const httplib::Request &, httplib::Response & res) {
            static constexpr const char * sw_remove_js = R"(
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil((async () => {
    await self.registration.unregister();
    for (const key of await caches.keys()) await caches.delete(key);
    for (const c of await self.clients.matchAll({ type: 'window' })) c.navigate(c.url);
})()));
)";
            res.set_header("Cache-Control", "no-cache");
            res.set_content(sw_remove_js, "application/javascript");
        };
        srv->Get(params.api_prefix + "/sw.js", serve_sw_remove);
        srv->Get(params.api_prefix + "/service-worker.js", serve_sw_remove);
    }
    return true;
}

bool fusion_server_http_context::start() {
    // Bind and listen

    listening_addresses.clear();
    for (size_t i = 0; i < pimpl->servers.size(); ++i) {
        const auto & srv = pimpl->servers[i];
        const auto & host = pimpl->hosts[i];
        const bool is_sock = fusion_common_string_ends_with(host, ".sock");
        bool was_bound;
        if (is_sock) {
            FUSION_SRV_TRC("%s", "setting address family to AF_UNIX\n");
            srv->set_address_family(AF_UNIX);
            // AF_UNIX ignores the port, but bind_to_port requires a nonzero value.
            was_bound = srv->bind_to_port(host, 8080);
        } else if (port == 0) {
            const auto bound_port = srv->bind_to_any_port(host);
            was_bound = bound_port >= 0;
            if (was_bound) {
                port = bound_port;
            }
        } else {
            was_bound = srv->bind_to_port(host, port);
        }
        if (!was_bound) {
            FUSION_SRV_ERR("couldn't bind HTTP server socket, hostname: %s, port: %d\n", host.c_str(), port);
            stop();
            listening_addresses.clear();
            return false;
        }
        listening_addresses.push_back(is_sock ? fusion_common_string_format("unix://%s", host.c_str())
                                              : fusion_common_string_format("%s://%s:%d", is_ssl ? "https" : "http", fusion_common_http_format_host(host).c_str(), port));
    }

    // n_threads_http fixed threads (always alive), plus up to 1024 dynamic threads destroyed after each request
    // ref: https://github.com/yhirose/cpp-httplib/pull/2368
    pimpl->pool = std::make_unique<httplib::ThreadPool>(pimpl->n_threads_http, pimpl->n_threads_http + 1024);
    for (size_t i = 0; i < pimpl->servers.size(); ++i) {
        const auto & srv = pimpl->servers[i];
        pimpl->threads.emplace_back([srv = srv.get(), addr = listening_addresses[i]] {
            if (!srv->listen_after_bind()) {
                FUSION_SRV_ERR("listener on %s stopped unexpectedly\n", addr.c_str());
            }
        });
        srv->wait_until_ready();
        if (!srv->is_running()) {
            FUSION_SRV_ERR("couldn't start HTTP listener on %s\n", listening_addresses[i].c_str());
            stop();
            join();
            listening_addresses.clear();
            return false;
        }
    }
    return true;
}

void fusion_server_http_context::stop() const {
    for (const auto & srv : pimpl->servers) {
        if (srv) {
            srv->stop();
        }
    }
}

void fusion_server_http_context::join() {
    for (auto & thread : pimpl->threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    // Queued requests still refer to their servers until the workers finish.
    if (pimpl->pool) {
        pimpl->pool->shutdown();
        pimpl->pool.reset();
    }
}

static void fusion_server_set_headers(httplib::Response & res, const std::map<std::string, std::string> & headers) {
    for (const auto & [key, value] : headers) {
        res.set_header(key, value);
    }
}

// percent-decode a path component (%XX). path params arrive raw from httplib, unlike query
// params, so a conv id like "conv::model" sent as "conv%3A%3Amodel" must be decoded here to
// match the value the client put in the X-Conversation-Id header
static std::string fusion_server_decode_path_component(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); i++) {
        if (in[i] == '%' && i + 2 < in.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int hi = hex(in[i + 1]);
            int lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(char((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

static std::map<std::string, std::string> fusion_server_get_params(const httplib::Request & req) {
    std::map<std::string, std::string> params;
    for (const auto & [key, value] : req.params) {
        params[key] = value;
    }
    for (const auto & [key, value] : req.path_params) {
        params[key] = fusion_server_decode_path_component(value);
    }
    return params;
}

static std::map<std::string, std::string> fusion_server_get_headers(const httplib::Request & req) {
    std::map<std::string, std::string> headers;
    for (const auto & [key, value] : req.headers) {
        headers[key] = value;
    }
    return headers;
}

static std::string fusion_server_build_query_string(const httplib::Request & req) {
    std::string qs;
    for (const auto & [key, value] : req.params) {
        if (!qs.empty()) {
            qs += '&';
        }
        qs += httplib::encode_query_component(key) + "=" + httplib::encode_query_component(value);
    }
    return qs;
}

// using unique_ptr for request to allow safe capturing in lambdas
using fusion_server_http_req_ptr = std::unique_ptr<fusion_server_http_req>;

static void fusion_server_process_handler_response(fusion_server_http_req_ptr && request, fusion_server_http_res_ptr & response, httplib::Response & res) {
    if (response->fusion_server_is_stream()) {
        res.status = response->status;
        // Tell Nginx to not buffer any streamed response
        response->headers["X-Accel-Buffering"] = "no";
        fusion_server_set_headers(res, response->headers);
        const std::string content_type = response->content_type;
        // convert to shared_ptr as both chunked_content_provider() and on_complete() need to use it
        std::shared_ptr<fusion_server_http_req> q_ptr = std::move(request);
        std::shared_ptr<fusion_server_http_res> r_ptr = std::move(response);

        const auto chunked_content_provider = [response = r_ptr](size_t, httplib::DataSink & sink) -> bool {
            std::string chunk;
            const bool fusion_server_has_next = response->fusion_server_next(chunk);
            if (!chunk.empty()) {
                if (!sink.write(chunk.data(), chunk.size())) {
                    return false;
                }
                FUSION_SRV_DBG("http: streamed chunk: %s\n", chunk.c_str());
            }
            if (!fusion_server_has_next) {
                sink.done();
                FUSION_SRV_DBG("%s", "http: stream ended\n");
            }
            return true;
        };
        const auto fusion_server_on_complete = [request = q_ptr, response = r_ptr](bool) mutable {
            response->fusion_server_on_complete();
            response.reset();
            request.reset();
        };
        res.set_chunked_content_provider(content_type, chunked_content_provider, fusion_server_on_complete);
    } else {
        res.status = response->status;
        fusion_server_set_headers(res, response->headers);
        res.set_content(response->data, response->content_type);
        response->fusion_server_on_complete();
    }
}

void fusion_server_http_context::get(const std::string & path, const fusion_server_http_context::fusion_server_handler_t & handler) const {
    handlers.emplace(path, handler);
    auto callback = [handler](const httplib::Request & req, httplib::Response & res) {
        fusion_server_http_req_ptr request = std::make_unique<fusion_server_http_req>(fusion_server_http_req{
            fusion_server_get_params(req),
            fusion_server_get_headers(req),
            req.path,
            fusion_server_build_query_string(req),
            req.body,
            {},
            req.is_connection_closed
        });
        fusion_server_http_res_ptr response = handler(*request);
        fusion_server_process_handler_response(std::move(request), response, res);
    };
    const std::string full_path = path_prefix + path;
    for (const auto & srv : pimpl->servers) {
        srv->Get(full_path, callback);
    }
}

void fusion_server_http_context::post(const std::string & path, const fusion_server_http_context::fusion_server_handler_t & handler) const {
    handlers.emplace(path, handler);
    auto callback = [handler](const httplib::Request & req, httplib::Response & res) {
        std::string body = req.body;
        std::map<std::string, fusion_server_uploaded_file> files;

        if (req.is_multipart_form_data()) {
            // translate text fields to a JSON object and use it as the body
            fusion_server_json form_json = fusion_server_json::object();
            for (const auto & [key, fusion_server_field] : req.form.fields) {
                if (form_json.contains(key)) {
                    // if the key already exists, convert it to an array
                    if (!form_json[key].is_array()) {
                        fusion_server_json existing_value = form_json[key];
                        form_json[key] = fusion_server_json::array({existing_value});
                    }
                    form_json[key].push_back(fusion_server_field.content);
                } else {
                    form_json[key] = fusion_server_field.content;
                }
            }
            body = form_json.dump();

            // populate files from multipart form
            for (const auto & [key, file] : req.form.files) {
                files[key] = fusion_server_uploaded_file{
                    fusion_server_raw_buffer(file.content.begin(), file.content.end()),
                    file.filename,
                    file.content_type,
                };
            }
        }

        fusion_server_http_req_ptr request = std::make_unique<fusion_server_http_req>(fusion_server_http_req{
            fusion_server_get_params(req),
            fusion_server_get_headers(req),
            req.path,
            fusion_server_build_query_string(req),
            body,
            std::move(files),
            req.is_connection_closed
        });
        fusion_server_http_res_ptr response = handler(*request);
        fusion_server_process_handler_response(std::move(request), response, res);
    };
    const std::string full_path = path_prefix + path;
    for (const auto & srv : pimpl->servers) {
        srv->Post(full_path, callback);
    }
}

void fusion_server_http_context::ws(const std::string & path, const fusion_server_http_context::fusion_server_ws_handler_t & handler) const {
    const std::string full_path = path_prefix + path;

    auto callback = [handler](const httplib::Request & req, httplib::ws::WebSocket & sock) {
        struct conn_impl : fusion_server_http_context::fusion_server_ws_conn {
            httplib::ws::WebSocket & sock;
            std::mutex mutex_send;
            conn_impl(httplib::ws::WebSocket & sock) : sock(sock) {}
            int read(std::string & msg) override {
                switch (sock.read(msg)) {
                    case httplib::ws::Text:   return 1;
                    case httplib::ws::Binary: return 2;
                    default:                  return 0;
                }
            }
            bool send(const std::string & msg) override {
                std::lock_guard<std::mutex> lock(mutex_send);
                return sock.send(msg);
            }
            bool send_binary(const std::string & msg) override {
                std::lock_guard<std::mutex> lock(mutex_send);
                return sock.send(msg.data(), msg.size());
            }
            bool is_open() const override {
                return sock.is_open();
            }
            void close() override {
                sock.close();
            }
        };
        conn_impl conn(sock);
        const std::function<bool()> fusion_server_should_stop = [&sock]() {
            return !sock.is_open();
        };
        fusion_server_http_req request{
            fusion_server_get_params(req),
            fusion_server_get_headers(req),
            req.path,
            fusion_server_build_query_string(req),
            req.body,
            {},
            fusion_server_should_stop
        };
        handler(request, conn);
    };
    for (const auto & srv : pimpl->servers) {
        srv->WebSocket(full_path, callback);
    }
}

void fusion_server_http_context::del(const std::string & path, const fusion_server_http_context::fusion_server_handler_t & handler) const {
    handlers.emplace(path, handler);
    auto callback = [handler](const httplib::Request & req, httplib::Response & res) {
        fusion_server_http_req_ptr request = std::make_unique<fusion_server_http_req>(fusion_server_http_req{
            fusion_server_get_params(req),
            fusion_server_get_headers(req),
            req.path,
            fusion_server_build_query_string(req),
            req.body,
            {},
            req.is_connection_closed
        });
        fusion_server_http_res_ptr response = handler(*request);
        fusion_server_process_handler_response(std::move(request), response, res);
    };
    const std::string full_path = path_prefix + path;
    for (const auto & srv : pimpl->servers) {
        srv->Delete(full_path, callback);
    }
}

//
// Vertex AI Prediction protocol (AIP_PREDICT_ROUTE)
// https://cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements
//

// Derives the camelCase @requestFormat alias for a registered path.
// e.g. "/v1/chat/completions" -> "chatCompletions", "/apply-template" -> "applyTemplate"
static std::string fusion_server_path_to_gcp_format(const std::string & path) {
    std::string s = path;
    if (s.size() > 3 && s[0] == '/' && s[1] == 'v' && s[2] == '1') {
        s = s.substr(3);
    }
    if (!s.empty() && s[0] == '/') {
        s = s.substr(1);
    }
    std::string result;
    bool cap = false;
    for (unsigned char c : s) {
        if (c == ':') break; // stop before path parameters
        if (c == '/' || c == '-' || c == '_') {
            cap = true;
        } else {
            result += static_cast<char>(cap ? std::toupper(c) : c);
            cap = false;
        }
    }
    return result;
}

static fusion_server_json fusion_server_parse_gcp_predict_response(const fusion_server_http_res_ptr & res) {
    if (res == nullptr) {
        throw std::runtime_error("empty response from internal handler");
    }
    if (res->fusion_server_is_stream()) {
        throw std::invalid_argument("predict route does not support streaming responses");
    }
    if (res->data.empty()) {
        return nullptr;
    }
    try {
        return fusion_server_json::parse(res->data);
    } catch (...) {
        return res->data;
    }
}

void fusion_server_http_context::fusion_server_register_gcp_compat() const {
    const gcp_params gcp;

    if (!gcp.enabled) {
        // do nothing
        return;
    }

    if (handlers.count(gcp.path_predict)) {
        FUSION_SRV_ERR("AIP_PREDICT_ROUTE=%s conflicts with an existing fusion-model-server route\n", gcp.path_predict.c_str());
        exit(1);
    }

    // camelCase alias -> canonical path (first registration wins on collision)
    // e.g. "chatCompletions" -> "/v1/chat/completions"
    std::unordered_map<std::string, std::string> alias_to_path;
    for (const auto & [path, _] : handlers) {
        alias_to_path.emplace(fusion_server_path_to_gcp_format(path), path);
    }

    if (!gcp.path_health.empty()) {
        const auto health_handler = handlers.find("/health");
        FUSION_TENSOR_ASSERT(health_handler != handlers.end());
        get(gcp.path_health, health_handler->second);
    }

    post(gcp.path_predict, [this, alias_to_path = std::move(alias_to_path)](const fusion_server_http_req & req) -> fusion_server_http_res_ptr {
        static const auto build_error = [](const std::string & message, fusion_server_error_type type) -> fusion_server_json {
            return fusion_server_json {{"error", fusion_server_format_error_response(message, type)}};
        };

        fusion_server_json data;
        try {
            data = fusion_server_json::parse(req.body);
        } catch (const std::exception & e) {
            auto res = std::make_unique<fusion_server_http_res>();
            res->status = 400;
            res->data = fusion_server_safe_json_to_str({{"error", fusion_server_format_error_response(e.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST)}});
            return res;
        }
        if (!data.is_object()) {
            auto res = std::make_unique<fusion_server_http_res>();
            res->status = 400;
            res->data = fusion_server_safe_json_to_str({{"error", fusion_server_format_error_response("request body must be a JSON object", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST)}});
            return res;
        }
        if (!data.contains("instances") || !data.at("instances").is_array()) {
            auto res = std::make_unique<fusion_server_http_res>();
            res->status = 400;
            res->data = fusion_server_safe_json_to_str({{"error", fusion_server_format_error_response("request body must include an array field named instances", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST)}});
            return res;
        }

        const fusion_server_json & instances = data.at("instances");
        static const size_t MAX_INSTANCES = 128;
        if (instances.size() > MAX_INSTANCES) {
            auto res = std::make_unique<fusion_server_http_res>();
            res->status = 400;
            res->data = fusion_server_safe_json_to_str({{"error", fusion_server_format_error_response("instances array exceeds maximum size of " + std::to_string(MAX_INSTANCES), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST)}});
            return res;
        }

        std::vector<std::future<fusion_server_json>> futures;
        futures.reserve(instances.size());

        for (const auto & instance : instances) {
            futures.push_back(std::async(std::launch::async, [this, &req, &alias_to_path, instance]() -> fusion_server_json {
                if (!instance.is_object()) {
                    return build_error("each instance must be a JSON object", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                }
                if (!instance.contains("@requestFormat") || !instance.at("@requestFormat").is_string()) {
                    return build_error("each instance must include a string @requestFormat", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                }

                try {
                    fusion_server_json payload = instance;
                    const std::string format = payload.at("@requestFormat").get<std::string>();
                    payload.erase("@requestFormat");

                    if (payload.contains("stream")) {
                        FUSION_SRV_WRN("%s", "ignoring client-provided stream field in instance, streaming is not supported in predict route\n");
                        payload["stream"] = false;
                    }

                    // accept both camelCase aliases (e.g. "chatCompletions") and direct paths
                    std::string dispatch_path;
                    auto it_alias = alias_to_path.find(format);
                    if (it_alias != alias_to_path.end()) {
                        dispatch_path = it_alias->second;
                    } else if (handlers.count(format)) {
                        dispatch_path = format;
                    } else {
                        return build_error("no handler registered for @requestFormat: " + format, FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                    }

                    const fusion_server_http_req internal_req {
                        req.params,
                        req.headers,
                        path_prefix + dispatch_path,
                        req.query_string,
                        payload.dump(),
                        {},
                        req.fusion_server_should_stop,
                    };

                    fusion_server_http_res_ptr internal_res = handlers.at(dispatch_path)(internal_req);
                    return fusion_server_parse_gcp_predict_response(internal_res);
                } catch (const std::invalid_argument & e) {
                    return build_error(e.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                } catch (const std::exception & e) {
                    return build_error(e.what(), FUSION_SERVER_ERROR_TYPE_SERVER);
                } catch (...) {
                    return build_error("unknown error", FUSION_SERVER_ERROR_TYPE_SERVER);
                }
            }));
        }

        fusion_server_json predictions = fusion_server_json::array();
        for (auto & future : futures) {
            predictions.push_back(future.get());
        }

        auto res = std::make_unique<fusion_server_http_res>();
        res->data = fusion_server_safe_json_to_str({{"predictions", predictions}});
        return res;
    });
}
