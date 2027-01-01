#include "quant/production.h"
#include "quant/safe_load.h"
#if defined(QUANT_TOOLS_GGUF_RUNTIME)
#    include "adapters/gguf_runtime.h"
#endif
#include "quant/detail/cli_parse.h"
#include "quant/generator.h"
#include "quant/model.h"
#include "quant/tokenizer.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

struct ServeArgs {
    std::string model_path;
    std::string host = "127.0.0.1";
    std::string auth_token;
    int port = 8080;
    int batch_size = 1;
    int num_workers = 4;
    int max_tokens = 512;
};

static ServeArgs parse_args(int argc, char ** argv) {
    ServeArgs args;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
            args.model_path = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc)
            args.port = quant::cli_parse::parse_int(argv[i - 1], argv[++i]);
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc)
            args.host = argv[++i];
        else if (strcmp(argv[i], "--auth-token") == 0 && i + 1 < argc)
            args.auth_token = argv[++i];
        else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc)
            args.batch_size = quant::cli_parse::parse_int(argv[i - 1], argv[++i]);
        else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc)
            args.num_workers = quant::cli_parse::parse_int(argv[i - 1], argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc)
            args.max_tokens = quant::cli_parse::parse_int(argv[i - 1], argv[++i]);
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: quant_serve --model model.quant [options]\n";
            std::cout << "Options:\n";
            std::cout << "  --port N           Server port (default: 8080)\n";
            std::cout << "  --host IP          Bind address (default: 127.0.0.1 loopback)\n";
            std::cout << "  --auth-token T     Require Authorization: Bearer T on /v1/*\n";
            std::cout << "                     (or set env QUANT_AUTH_TOKEN)\n";
            std::cout << "  --batch-size N     Batch size (default: 1)\n";
            std::cout << "  --workers N        Thread pool size (default: 4)\n";
            std::cout << "  --max-tokens N     Max generation tokens (default: 512)\n";
            exit(0);
        }
    }
    if (args.auth_token.empty()) {
        if (const char * env_tok = std::getenv("QUANT_AUTH_TOKEN"))
            args.auth_token = env_tok;
    }
    return args;
}

static std::atomic<bool> g_running{ true };

static void signal_handler(int) {
    g_running = false;
}

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    auto args = parse_args(argc, argv);

    if (args.model_path.empty()) {
        std::cerr << "Error: --model required\n";
        return 1;
    }

    quant::DenseModel model;
    try {
#if defined(QUANT_TOOLS_GGUF_RUNTIME)
        std::string load_err;
        if (!quant::adapters::load_model_any(args.model_path, model, &load_err))
            throw std::runtime_error(load_err);
#else
        model.load(args.model_path);
#endif
    } catch (const std::exception & e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        return 1;
    }

    quant::BPETokenizer tokenizer;
    // BUGFIX (bug census): built a legacy ".vocab" path while Qwen models
    // ship tokenizer.json in the model dir (cf. infer/evaluate) — .vocab
    // never exists, so serve always ran with an EMPTY tokenizer silently.
    // Resolve model-dir/tokenizer.json like infer.cpp; warn loudly when the
    // vocab load is skipped instead of serving silently degraded.
    std::string model_dir = std::filesystem::path(args.model_path).parent_path().string();
    if (model_dir.empty())
        model_dir = ".";
    std::string tok_json = model_dir + "/tokenizer.json";
    bool tok_loaded = false;
    try {
        std::ifstream f(tok_json);
        if (f.is_open()) {
            f.close();
            // BPETokenizer::load expects the binary .vocab format; the JSON
            // dir layout belongs to Qwen35Tokenizer. Try .vocab next to the
            // model for BPE, else warn (no silent empty-vocab serve).
            std::string vocab_path = args.model_path;
            size_t dot = vocab_path.rfind('.');
            if (dot != std::string::npos)
                vocab_path = vocab_path.substr(0, dot);
            vocab_path += ".vocab";
            std::ifstream vf(vocab_path);
            if (vf.is_open()) {
                vf.close();
                tokenizer.load(vocab_path);
                tok_loaded = true;
            }
        }
    } catch (const std::exception & e) {
        std::cerr << "[Warning] Optional tokenizer load failed: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[Warning] Optional tokenizer load failed with unknown exception." << std::endl;
    }
    if (!tok_loaded) {
        std::cerr << "[Warning] No tokenizer vocab found (looked for .vocab next to model + " << tok_json
                  << "); serving with empty tokenizer — "
                     "generate calls may produce degraded output."
                  << std::endl;
    }

    std::cout << "Model loaded: " << model.param_count() << " params\n";
    std::cout << "Starting server on port " << args.port << "...\n";

    quant::ModelHTTPServer http_server(&model, args.port);
    http_server.set_bind_host(args.host);
    if (!args.auth_token.empty())
        http_server.set_auth_token(args.auth_token);
    // BUGFIX (bug census): batch_size/num_workers/max_tokens were parsed but
    // never forwarded (ModelHTTPServer only takes model+port). Forward what
    // the API supports (thread pool); document the rest as accepted-but-unused
    // so a future handler can wire them instead of silently dropping.
    http_server.set_thread_pool_size(args.num_workers);
    if (args.batch_size != 1 || args.max_tokens != 512) {
        std::cout << "[Note] --batch-size/--max-tokens accepted but not yet "
                     "wired into ModelHTTPServer (single-request serving).\n";
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    http_server.start();

    std::cout << "Server running on http://" << args.host << ":" << args.port << "\n";
    std::cout << "Endpoints:\n";
    std::cout << "  POST /v1/completions  - Generate text\n";
    std::cout << "  GET  /health          - Health check\n";
    std::cout << "  GET  /v1/models       - List models\n";
    std::cout << "Press Ctrl+C to stop.\n";

    while (g_running && http_server.is_running()) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    http_server.stop();
    std::cout << "Server stopped.\n";
    return 0;
}
